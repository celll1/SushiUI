"""Deterministic sample scheduling and shared phase-aware head diagnostics."""
import hashlib
import json
from pathlib import Path
import random


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def checksum(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def state_fingerprint(module, *, exclude=()):
    import torch
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if name in exclude:
            continue
        digest.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        # Byte reinterpretation needs a non-scalar final axis.
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def schedule(count, updates, seed=817263):
    if count < 1 or updates < 1:
        raise ValueError('Positive image/update counts required')
    rng = random.Random(seed)
    rows = []
    for epoch in range((updates + count - 1) // count):
        order = list(range(count))
        rng.shuffle(order)
        for index in order:
            rows.append(dict(image=index, sigma=((epoch + index) % 8 + rng.random()) / 8))
    return rows[:updates]


def validate_selection(selection):
    rows = selection['train'] + selection['unseen']
    if len(selection['train']) != 8 or len(selection['unseen']) != 4:
        raise ValueError('The protocol requires eight train and four unseen images')
    if any(row['rating'] != 'general' or not row['caption'].strip() for row in rows):
        raise ValueError('General rating and nonempty conditioning required')
    if len({r['source_sha256'] for r in rows}) != len(rows):
        raise ValueError('Duplicate image content across the fixed selection')
    if {r['group'] for r in selection['train']} & {r['group'] for r in selection['unseen']}:
        raise ValueError('Unseen source folders must be disjoint')
    for row in rows:
        for box in row['rois'].values():
            if len(box) != 4 or not (0 <= box[0] < box[2] <= 1024 and 0 <= box[1] < box[3] <= 1024):
                raise ValueError('ROI outside the fixed image canvas')


def phase_rows(hidden, target, phase, sigma, *, timed=True):
    import torch
    if hidden.ndim != 5 or target.ndim != 5 or hidden.shape[1] != 1:
        raise ValueError('Independent image tensors required')
    if hidden.shape[2:4] != target.shape[-2:] or not 0 <= phase < 4:
        raise ValueError('Hidden/target grids or phase disagree')
    y, x = divmod(phase, 2)
    features = hidden[:, :, y::2, x::2].reshape(-1, hidden.shape[-1])
    targets = target[:, :, :, y::2, x::2].movedim(1, -1).reshape(-1, target.shape[1])
    return (torch.cat((features, float(sigma) * features), -1) if timed else features), targets


def apply_coefficients(model, coefficients, *, timed=True):
    import torch
    width = model.model_channels
    if len(coefficients) != 4 or any(c.shape != (64, width * (2 if timed else 1)) for c in coefficients):
        raise ValueError('Four phase heads with64 native channels required')
    with torch.no_grad():
        for phase, coefficient in enumerate(coefficients):
            rows = slice(64 * phase, 64 * (phase + 1))
            model.final_layer.linear.weight[rows].copy_(coefficient[:, :width])
            if timed:
                model.vae_latent_bridge.output_time[rows].copy_(coefficient[:, width:])


def error_metrics(value, target):
    import torch
    error = value.float() - target.float()
    high = torch.cat(((error[..., 1:, :] - error[..., :-1, :]).flatten(),
                      (error[..., :, 1:] - error[..., :, :-1]).flatten()))
    return dict(clean_mse=float(error.square().mean()), high_frequency_mse=float(high.square().mean()))
