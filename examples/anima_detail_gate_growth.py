"""Measure saved boundary detail gains on CPU while production keeps training."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F
from safetensors import safe_open


def gain_delta(module, saved, coarse, factor):
    saved, coarse = saved.float(), coarse.float()
    parent = F.avg_pool2d(saved, factor)
    detail = saved - F.interpolate(parent, size=saved.shape[-2:], mode='nearest')
    energy = (F.avg_pool2d(detail.square(), factor) + 1e-12).sqrt()
    coefficients = module.coefficients.float()
    logit = coefficients[0]
    for weight, field in zip(coefficients[1:], (parent, energy, coarse)):
        normalized = field * field.square().mean(1, keepdim=True).clamp_min(1e-12).rsqrt()
        logit = logit + weight * normalized
    return logit.tanh(), detail


def gain_summary(delta, detail, factor):
    gain = 1 + delta
    energy = F.avg_pool2d(detail.square(), factor)
    total = energy.sum().clamp_min(1e-30)
    quantiles = torch.quantile(gain.flatten(), torch.tensor([.01, .05, .5, .95, .99]))
    return dict(mean=float(gain.mean()), minimum=float(gain.min()), maximum=float(gain.max()),
        quantiles={name: float(value) for name, value in zip(('p01', 'p05', 'p50', 'p95', 'p99'), quantiles)},
        attenuated_fraction=float((gain < 1).float().mean()), amplified_fraction=float((gain > 1).float().mean()),
        attenuated_detail_energy_fraction=float((energy * (gain < 1)).sum() / total),
        detail_rms_multiplier=float(((gain.square() * energy).sum() / total).sqrt()),
        correction_to_detail_rms=float(((delta.square() * energy).sum() / total).sqrt()),
        original_detail_rms=float(detail.square().mean().sqrt()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'contexts', 'inputs', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
    def forbid_cuda(*a, **k):
        raise RuntimeError('This trace cannot initialize CUDA')
    torch.cuda._lazy_init = forbid_cuda
    torch._C._cuda_init = forbid_cuda
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / 'backend')]
    import psutil
    if sys.platform == 'win32':
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    from accelerate import init_empty_weights
    from core.models.anima.anima_models import Anima
    from core.models.anima.residual_unet import restore_topology
    from core.models.components.spatial_swap import install
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with safe_open(str(args.checkpoint), framework='pt', device='cpu') as stream:
        metadata = stream.metadata()
        config, spec = json.loads(metadata['transformer_config']), json.loads(metadata['sushi.rewire.spec'])
        if spec.get('detail_skip') != 'adaptive_parent_v1' or len(spec['regions']) != 1:
            raise ValueError('This bounded trace requires one adaptive boundary')
        region = spec['regions'][0]
        boundary = next(item for item in spec['boundaries'] if item['region'] == region['id'])
        if region['up'] != 'nearest' or boundary.get('fusion', 'none') != 'none':
            raise ValueError('Trace requires nearest transport without full-width feature fusion')
        if any(item['destination_before'] in (region['start_block'], region['end_block']) for item in spec['skips']):
            raise ValueError('Boundary snapshots must precede any additional compressed-skip merge')
        with init_empty_weights():
            model = Anima(**config)
            install(model, json.loads(metadata['component.vae.alignment']))
            restore_topology(model, spec)
        known = model.state_dict()
        names = list(stream.keys())
        shared = {name.removeprefix('net.'): stream.get_tensor(name).clone() for name in names
                  if name.startswith('net.') and not name.startswith('net.blocks.') and name.removeprefix('net.') in known}
        loaded = model.load_state_dict(shared, strict=False, assign=True)
        if any(not name.startswith('blocks.') for name in loaded.missing_keys) or loaded.unexpected_keys:
            raise ValueError(f'Incomplete shared state: {loaded}')
    del known, shared
    model.eval().requires_grad_(False)
    set_attention_backend(model, 'native', AttentionMode.INFERENCE)
    contexts = torch.load(args.contexts, map_location='cpu', weights_only=True)
    prompt = next(text for text in contexts if text.startswith('general,') and 'full body' in text)
    ctx = contexts[prompt]
    adapted = {}
    with torch.no_grad():
        for dtype in (torch.float32, torch.bfloat16):
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16, cache_enabled=False):
                adapted[str(dtype)] = model._preprocess_text_embeds(ctx['prompt_embeds'].to(dtype), ctx['t5_input_ids'],
                    ctx['t5_attn_mask'], ctx['source_mask'])
    model.llm_adapter.to('meta')
    del contexts, ctx
    gc.collect()
    report = dict(checkpoint=str(args.checkpoint), checkpoint_step=metadata.get('step'), complete=False,
        method='CPU block-streamed FP32 weights, native SDPA; stop immediately before first decoder fine block',
        prompt=prompt, target_use='Clean/noise construct x_t only; forward receives x_t, sigma, fixed saved text context',
        precision_limit='CPU BF16 execution; production CUDA/Flash rounding may differ', runs=[])
    captures, active = {}, {}

    from core.rewiring.hybrid_modules import HybridExecution
    original_up = HybridExecution.up
    def capture_up(execution, selected, update):
        value = original_up(execution, selected, update)
        if execution.modules is model.rewiring_modules and selected['id'] == region['id']:
            captures['update'] = value.detach()
        return value

    def grid(value):
        if value.ndim != 5 or value.shape[1] != 1:
            raise ValueError('Expected one-frame Anima grid')
        return value[:, 0].movedim(-1, 1)

    def release_block(module, inputs, output):
        module.to('meta')

    for index, block in enumerate(model.blocks):
        def load_block(module, inputs, index=index):
            if psutil.virtual_memory().available < 3 * 2**30:
                raise RuntimeError('Stop CPU trace to preserve host-memory headroom for production')
            prefix = f'net.blocks.{index}.'
            with safe_open(str(args.checkpoint), framework='pt', device='cpu') as stream:
                weights = {name[len(prefix):]: stream.get_tensor(name).clone() for name in names if name.startswith(prefix)}
            module.load_state_dict(weights, strict=True, assign=True)
            module.requires_grad_(False)
        block.register_forward_pre_hook(load_block)
        block.register_forward_hook(release_block)

    def observe_gate(module, inputs, output):
        saved, coarse, factor = inputs
        delta, detail = gain_delta(module, saved, coarse, factor)
        expected = F.interpolate(delta, size=saved.shape[-2:], mode='nearest') * detail
        torch.testing.assert_close(expected, output, rtol=2e-6, atol=2e-7)
        update = captures.pop('update')
        captures['gated'] = (saved.float() + (update + output)).to(saved.dtype)
        captures['ungated'] = (saved.float() + update).to(saved.dtype)
        row = gain_summary(delta, detail, factor)
        row.update(active)
        row.update(saved_hidden_dtype=str(saved.dtype), decoder_hidden_dtype=str(coarse.dtype),
                   correction_dtype=str(output.dtype))
        row['gate_correction_rms'] = float(output.float().square().mean().sqrt())
        row['fp32_correction_parent_mean_max_abs'] = float(F.avg_pool2d(output.float(), factor).abs().max())
        captures['row'] = row

    model.rewiring_detail_gates.regions[region['id']].register_forward_hook(observe_gate)
    class BoundaryReached(Exception):
        pass

    def observe_merge(module, inputs):
        actual = grid(inputs[0])
        expected, ungated = captures.pop('gated'), captures.pop('ungated')
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        row = captures.pop('row')
        change = actual.float() - ungated.float()
        row['merge_reconstruction_exact'] = True
        row['merged_hidden_dtype'] = str(actual.dtype)
        row['post_cast_changed_fraction'] = float((actual != ungated).float().mean())
        row['post_cast_delta_rms'] = float(change.square().mean().sqrt())
        row['post_cast_relative_hidden_rms'] = float(change.square().mean().sqrt() / ungated.float().square().mean().sqrt())
        report['runs'].append(row)
        raise BoundaryReached

    model.blocks[region['end_block']].register_forward_pre_hook(observe_merge, prepend=True)
    plans = json.loads(args.inputs.read_text(encoding='utf-8'))
    from unittest.mock import patch
    # Observe the same forward's update; convolution replay can add rounding error.
    with patch.object(HybridExecution, 'up', capture_up):
        for plan in plans:
            debug = torch.load(plan['path'], map_location='cpu', weights_only=True)
            if not debug.get('caption', '').startswith('general,'):
                raise ValueError('This trace selects general-rated inputs')
            dtype = torch.bfloat16 if plan['dtype'] == 'bf16' else torch.float32
            active.update(input=plan['label'], shape=list(debug['latents'].shape), sigma=plan['sigma'], compute_dtype=plan['dtype'])
            state = (debug['latents'].float() + plan['sigma'] * debug['actual_velocity'].float()).unsqueeze(2)
            del debug
            with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16, cache_enabled=False):
                try:
                    model(x=state.to(dtype), timesteps=torch.tensor([plan['sigma']], dtype=dtype),
                          context=adapted[str(dtype)], padding_mask=torch.zeros((state.shape[0], 1, *state.shape[-2:]), dtype=dtype))
                except BoundaryReached:
                    pass
                else:
                    raise RuntimeError('Boundary observer did not execute')
            report['elapsed_seconds'] = time.monotonic() - start
            (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print('GAIN_MEASURED', json.dumps(report['runs'][-1]), flush=True)
    report.update(complete=True, cuda_initialized=torch.cuda.is_initialized(),
                  process_rss_gib=psutil.Process().memory_info().rss / 2**30,
                  private_memory_gib=getattr(psutil.Process().memory_info(), 'private', 0) / 2**30)
    assert not report['cuda_initialized']
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('GATE_GROWTH_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
