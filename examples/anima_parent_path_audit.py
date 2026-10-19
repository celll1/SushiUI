"""Inspect saved parent-lift/hybrid weights and optimizer moments on CPU only."""
import argparse
import gc
import json
from pathlib import Path

import torch
from safetensors import safe_open


PREFIXES = ('token_lift_io.', 'rewiring_modules.')


def summary(value):
    value = value.detach().float()
    return dict(shape=list(value.shape), rms=float(value.square().mean().sqrt()),
                norm=float(value.norm()), max_abs=float(value.abs().max()),
                nonzero=int(torch.count_nonzero(value)), elements=value.numel(),
                finite=bool(torch.isfinite(value).all()))


def read_selected(path):
    with safe_open(str(path), framework='pt', device='cpu') as stream:
        metadata = stream.metadata()
        selected = {name.removeprefix('net.'): stream.get_tensor(name).clone()
                    for name in stream.keys()
                    if name.removeprefix('net.').startswith(PREFIXES)}
    if not selected:
        raise ValueError('Checkpoint has no parent/hybrid parameters')
    return metadata, selected


def moments(entry):
    result = {}
    for index, key in ((1, 'exp_avg'), (2, 'exp_avg_sq')):
        if key in entry:
            result[key] = entry[key].float()
            continue
        values = entry.get(f'state{index}')
        if values is None:
            continue
        if values.dtype != torch.uint8:
            result[key] = values.float()
            continue
        codebook, maxima = entry[f'qmap{index}'], entry[f'absmax{index}']
        # bitsandbytes stores one absmax per contiguous 256-element block here.
        if maxima.numel() != (values.numel() + 255) // 256:
            raise ValueError('Unsupported optimizer block size')
        flat = values.flatten().long()
        result[key] = (codebook[flat] * maxima.repeat_interleave(256)[:flat.numel()]).reshape(values.shape)
    return result


def optimizer_report(path, selected):
    payload = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    if '_sushi_fused_group_states' in payload:
        raise ValueError('This bounded audit expects the single-optimizer run184 format')
    rows = {}
    for names, group in zip(payload['_sushi_param_names'], payload['param_groups']):
        for name, saved_id in zip(names, group['params']):
            name = name.removeprefix('transformer.')
            if name not in selected:
                continue
            entry = payload['state'].get(saved_id)
            if entry is None:
                rows[name] = dict(state_missing=True)
                continue
            step = int(entry.get('step', 0))
            beta1, beta2 = group['betas']
            decoded = moments(entry)
            row = dict(step=step, lr=group['lr'], group=group.get('name'),
                       weight_decay=group.get('weight_decay'),
                       moments={k: summary(v) for k, v in decoded.items()})
            if step and 'exp_avg_sq' in decoded:
                row['gradient_ema_rms_bias_corrected'] = float(
                    (decoded['exp_avg_sq'].mean() / (1 - beta2**step)).clamp_min(0).sqrt())
            if step and 'exp_avg' in decoded:
                row['gradient_mean_ema_rms_bias_corrected'] = float(
                    (decoded['exp_avg'] / (1 - beta1**step)).square().mean().sqrt())
            rows[name] = row
    del payload
    gc.collect()
    return rows


def capture(checkpoint, output, baseline=None, optimizer=None):
    output.mkdir(parents=True, exist_ok=True)
    metadata, selected = read_selected(checkpoint)
    step = metadata.get('step', 'unknown')
    stem = f'step_{step}'
    tensor_path = output / (stem + '_paths.pt')
    report_path = output / (stem + '_weights.json')
    if tensor_path.exists() or report_path.exists():
        raise FileExistsError('Preserve the preceding audit capture')
    initial = {} if baseline is None else read_selected(baseline)[1]
    report = dict(checkpoint=str(checkpoint), baseline=str(baseline), step=step,
                  cuda_initialized=torch.cuda.is_initialized(), tensors={})
    for name, value in selected.items():
        row = summary(value)
        if initial:
            if name not in initial or initial[name].shape != value.shape:
                raise ValueError(f'Baseline layout mismatch: {name}')
            delta = value - initial[name]
            row['change'] = summary(delta)
            row['baseline_zero'] = bool(torch.count_nonzero(initial[name]) == 0)
            row['relative_change'] = None if row['baseline_zero'] else float(delta.norm() / initial[name].norm())
        report['tensors'][name] = row
    if optimizer:
        report['optimizer'] = optimizer_report(optimizer, selected)
        if set(report['optimizer']) != set(selected):
            raise ValueError('Added parameters are missing from saved optimizer groups')
    phase = selected['token_lift_io.phase']
    report['phase_pairwise_rms'] = [
        dict(pair=[i, j], rms=float((phase[i] - phase[j]).square().mean().sqrt()))
        for i in range(4) for j in range(i + 1, 4)]
    report['added_tensors'] = len(selected)
    report['added_parameters'] = sum(v.numel() for v in selected.values())
    report['changed_tensors'] = sum(v.get('change', {}).get('nonzero', 0) > 0 for v in report['tensors'].values())
    report['all_nonzero_second_moments'] = bool(optimizer) and all(
        row.get('gradient_ema_rms_bias_corrected', 0) > 0 for row in report['optimizer'].values())
    torch.save(selected, tensor_path)
    if initial:
        initial_path = output / 'initial_paths.pt'
        if not initial_path.exists():
            torch.save(initial, initial_path)
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(step=step, tensors=report['added_tensors'],
                         parameters=report['added_parameters'], changed=report['changed_tensors'],
                         all_nonzero_second_moments=report['all_nonzero_second_moments'],
                         report=str(report_path)), indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--optimizer', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    torch.set_num_threads(2)
    capture(args.checkpoint, args.output, args.baseline, args.optimizer)


if __name__ == '__main__':
    main()
