"""Bounded, private native forward examples; no teacher tensors enter inference."""
from contextlib import contextmanager
from dataclasses import fields, is_dataclass

import torch


def move(value, device, *, detach=False, float32=False):
    if isinstance(value, torch.Tensor):
        value=value.detach() if detach else value
        dtype=torch.float32 if float32 and value.is_floating_point() else value.dtype
        value=value.to(device=device,dtype=dtype)
        return value.clone() if detach else value
    if isinstance(value,(set,frozenset)):
        if any(not isinstance(item,(str,int,float,bool)) for item in value):raise ValueError('Native calibration sets require primitive values')
        return value.copy()
    if isinstance(value, dict):
        return {k: move(v, device, detach=detach,float32=float32) for k, v in value.items()}
    if isinstance(value, tuple):
        items = [move(v, device, detach=detach,float32=float32) for v in value]
        return type(value)(*items) if hasattr(value, '_fields') else tuple(items)
    if isinstance(value, list):
        return [move(v, device, detach=detach,float32=float32) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return type(value)(**{f.name: move(getattr(value, f.name), device, detach=detach,float32=float32) for f in fields(value)})
    if value is None or isinstance(value, (str, int, float, bool, slice, torch.dtype, torch.device)):
        return value
    raise ValueError(f'Native calibration cannot safely copy {type(value).__name__}')


def prediction(output):
    if hasattr(output, 'sample'):
        output = output.sample
    if isinstance(output, torch.Tensor):
        if not output.is_floating_point() or not torch.isfinite(output).all():
            raise ValueError('Depth fitting requires finite floating predictions')
        return output
    if isinstance(output, tuple) and len(output) == 2:
        auxiliary = output[1]
        if auxiliary is None or isinstance(auxiliary, dict) and not auxiliary:
            return prediction(output[0])
    if isinstance(output, (list, tuple)) and output:
        return torch.cat([prediction(v).reshape(-1) for v in output])
    raise ValueError('Depth port requires a tensor, sample output, or tensor sequence')


def byte_size(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(byte_size(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(byte_size(v) for v in value)
    if is_dataclass(value) and not isinstance(value, type):
        return sum(byte_size(getattr(value, f.name)) for f in fields(value))
    return 0


@contextmanager
def capture(model, *, limit, max_bytes, seed, cancelled=lambda: False):
    """Reservoir keeps the first and latest evaluations plus bounded interior states."""
    import random
    from core.rewiring.fitting import InitializationCancelled
    rows, rng, seen = [], random.Random(seed), 0

    def record(module, args, kwargs, output):
        nonlocal seen
        if cancelled():
            raise InitializationCancelled('Depth calibration cancelled')
        seen += 1
        if limit < 3:
            raise ValueError('Depth capture requires at least three examples')
        slot = len(rows) if len(rows) < limit else rng.randrange(1, seen)
        if slot >= limit:
            slot = limit - 1
        row = dict(args=move(args, 'cpu', detach=True), kwargs=move(kwargs, 'cpu', detach=True),
                   target=prediction(output).detach().cpu().clone(), ordinal=seen)
        candidate = rows + [row] if slot == len(rows) else [row if i == slot else v for i, v in enumerate(rows)]
        if byte_size(candidate) > max_bytes:
            raise ValueError('Depth calibration exceeds its bounded CPU tensor budget')
        if slot == len(rows):
            rows.append(row)
        else:
            rows[slot] = row

    handle = model.register_forward_hook(record, with_kwargs=True)
    try:
        yield rows
    finally:
        handle.remove()
        for row in rows:
            row['fraction'] = (row['ordinal'] - 1) / max(1, seen - 1)


def evaluate(model, rows, call):
    device = next(model.parameters()).device
    sums = {}
    with torch.no_grad():
        for row in rows:
            actual = prediction(call(model, move(row['args'], device), move(row['kwargs'], device)))
            target = row['target'].to(actual.device)
            if actual.shape != target.shape:
                raise ValueError('Depth prediction layout changed')
            band = 'early' if row.get('fraction', .5) < 1/3 else 'late' if row.get('fraction', .5) >= 2/3 else 'middle'
            for key in ('all', f"prompt_{row.get('prompt', 0)}", band):
                entry = sums.setdefault(key, [0., 0., 0])
                entry[0] += float((actual.float() - target.float()).square().sum())
                entry[1] += float(target.float().square().sum())
                entry[2] += target.numel()
    return {key: dict(mse=sse / n, relative_rms=(sse / max(energy, 1e-12))**.5, elements=n)
            for key, (sse, energy, n) in sums.items()}
