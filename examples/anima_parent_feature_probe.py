"""Trace saved parent-token features on CPU without loading all DiT weights at once."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import torch
from safetensors import safe_open


def child_metrics(value):
    if value.ndim != 5 or value.shape[1] != 1 or any(n % 2 for n in value.shape[2:4]):
        raise ValueError('Expected an even, single-frame fine hidden grid')
    value = value.float()
    children = torch.stack([value[:, :, y::2, x::2] for y in range(2) for x in range(2)], dim=-2)
    centered = children - children.mean(dim=-2, keepdim=True)
    rms = float(value.square().mean().sqrt())
    spatial_rms = float((value - value.mean(dim=(1, 2, 3), keepdim=True)).square().mean().sqrt())
    difference = float(centered.square().mean().sqrt())
    rounded = children.bfloat16().float()
    pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = children[..., i, :], children[..., j, :]
            pairs.append(dict(pair=[i, j], rms=float((a - b).square().mean().sqrt()),
                              cosine=float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean()),
                              unequal_after_bf16=float((rounded[..., i, :] != rounded[..., j, :]).float().mean())))
    return dict(shape=list(value.shape), hidden_rms=rms, spatial_variation_rms=spatial_rms,
                child_to_spatial_variation=difference / max(spatial_rms, 1e-30), child_deviation_rms=difference,
                child_deviation_fraction=difference / max(rms, 1e-30), pairs=pairs)


def lift_sweep(args):
    from core.models.anima.anima_models import Anima
    from core.models.anima.token_lift import ParentTokenLift
    from core.models.anima.vae_alignment import map_image
    from core.models.components.spatial_swap import install
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Preserve the preceding lift sweep')
    args.output.mkdir(parents=True, exist_ok=True)
    with safe_open(str(args.checkpoint), framework='pt', device='cpu') as stream:
        metadata = stream.metadata()
        config = json.loads(metadata['transformer_config'])
        config.update(num_blocks=0, use_llm_adapter=False)
        model = Anima(**config)
        install(model, json.loads(metadata['component.vae.alignment']))
        model.token_lift_io = ParentTokenLift(model.vae_latent_bridge.declaration['new_channels'], config['model_channels'])
        known = model.state_dict()
        weights = {name.removeprefix('net.'): stream.get_tensor(name)
                   for name in stream.keys() if name.removeprefix('net.') in known}
        model.load_state_dict(weights, strict=True)
    model.requires_grad_(False).eval()
    del weights, known
    results = []
    for path in [args.debug_state, *args.extra_debug_state]:
        debug = torch.load(path, map_location='cpu', weights_only=True)
        if not debug.get('caption', '').startswith('general,'):
            raise ValueError('This probe selects general-rated debug examples')
        clean, velocity = debug['latents'].float().unsqueeze(2), debug['actual_velocity'].float().unsqueeze(2)
        for sigma in (0., .03, .1, .25, .5, .8, 1.):
            noisy = clean + sigma * velocity
            clock = torch.tensor([sigma])
            with torch.no_grad():
                mapped = map_image(model, noisy, sigma=clock)
                hidden, rotary, _ = model.prepare_embedded_sequence(mapped,
                    padding_mask=torch.zeros((noisy.shape[0], 1, *noisy.shape[-2:])))
                fine, _ = model.token_lift_io(hidden, rotary, noisy, model.pos_embedder)
                parent = hidden.repeat_interleave(2, 2).repeat_interleave(2, 3)
                row = child_metrics(fine)
                row.update(input=str(path), sigma=sigma,
                    parent_rms=float(parent.square().mean().sqrt()),
                    added_rms=float((fine - parent).square().mean().sqrt()))
                results.append(row)
    report = dict(checkpoint=str(args.checkpoint), method='CPU FP32, actual native bridge/patch/lift; seven clocks per training image',
                  target_use='Saved clean and velocity construct x_t only; forward receives x_t and sigma only',
                  runs=results, cuda_initialized=torch.cuda.is_initialized())
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert not report['cuda_initialized']
    print('SWEEP_COMPLETE', len(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'initial-paths', 'debug-state', 'contexts', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--lift-only', action='store_true')
    parser.add_argument('--extra-debug-state', type=Path, action='append', default=[])
    parser.add_argument('--sigma', type=float)
    parser.add_argument('--compute-dtype', choices=('fp32', 'bf16'), default='fp32')
    parser.add_argument('--run-labels', nargs='+', choices=('learned', 'added_reset', 'lift_reset', 'hybrid_reset'),
                        default=['learned', 'added_reset'])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    torch.set_num_threads(args.threads)
    if args.run_labels[0] != 'learned' or (args.sigma is not None and not 0 <= args.sigma <= 1):
        raise ValueError('Start with learned, and use a flow clock in [0,1]')
    if os.name == 'nt':
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    # Attention imports query CUDA capability; prohibit actual context creation.
    torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
    def forbid_cuda(*a, **k):
        raise RuntimeError('This probe must remain CPU-only')
    torch.cuda._lazy_init = forbid_cuda
    torch._C._cuda_init = forbid_cuda
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / 'backend')]
    if args.lift_only:
        lift_sweep(args)
        return
    from accelerate import init_empty_weights
    from core.models.anima.anima_models import Anima
    from core.models.anima.residual_unet import restore_topology
    from core.models.components.spatial_swap import install
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    import psutil
    if psutil.virtual_memory().available < 1024**3:
        raise RuntimeError('Require at least 1 GiB free host memory before the CPU trace')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Preserve the preceding feature probe')
    args.output.mkdir(parents=True, exist_ok=True)
    mixed = args.compute_dtype == 'bf16'
    compute_dtype = torch.bfloat16 if mixed else torch.float32
    report = dict(checkpoint=str(args.checkpoint), input=str(args.debug_state),
                  method=f'CPU {args.compute_dtype}/SDPA, saved native forward, block-streamed FP32 weights, no VAE decode',
                  context='Fixed previously saved general full-body prompt, not the source image caption',
                  precision_limit=('Actual CPU mixed-BF16 execution; GPU arithmetic may differ' if mixed else
                                   'BF16 unequal fraction only rounds FP32 activations; no BF16 execution'),
                  runs={}, complete=False)
    started = time.monotonic()
    with safe_open(str(args.checkpoint), framework='pt', device='cpu') as stream:
        metadata = stream.metadata()
        config = json.loads(metadata['transformer_config'])
        spec = json.loads(metadata['sushi.rewire.spec'])
        alignment = json.loads(metadata['component.vae.alignment'])
        with init_empty_weights():
            model = Anima(**config)
            install(model, alignment)
            restore_topology(model, spec)
        known = model.state_dict()
        shared = {name.removeprefix('net.'): stream.get_tensor(name).clone()
                  for name in stream.keys()
                  if name.startswith('net.') and not name.startswith('net.blocks.')
                  and name.removeprefix('net.') in known}
        result = model.load_state_dict(shared, strict=False, assign=True)
        if any(not name.startswith('blocks.') for name in result.missing_keys) or result.unexpected_keys:
            raise ValueError(f'Incomplete non-block load: {result}')
        del shared, known
        model.requires_grad_(False).eval()
        set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
        contexts = torch.load(args.contexts, map_location='cpu', weights_only=True)
        prompt = next(text for text in contexts if 'full body' in text and text.startswith('general'))
        ctx = contexts[prompt]
        with torch.no_grad(), torch.autocast('cpu', dtype=compute_dtype, enabled=mixed, cache_enabled=False):
            adapted = model._preprocess_text_embeds(ctx['prompt_embeds'].to(compute_dtype), ctx['t5_input_ids'],
                                                   ctx['t5_attn_mask'], ctx['source_mask'])
        report['prompt'] = prompt
        model.llm_adapter.to('meta')
        del contexts, ctx
        gc.collect()
        debug = torch.load(args.debug_state, map_location='cpu', weights_only=True)
        noisy = debug['noisy_latents'].float().unsqueeze(2)
        sigma = torch.tensor([float(debug['timestep'])])
        if args.sigma is not None:
            noisy = (debug['latents'].float() + args.sigma * debug['actual_velocity'].float()).unsqueeze(2)
            sigma = torch.tensor([args.sigma])
        report['sigma'] = float(sigma[0])
        report['native_shape'] = list(noisy.shape)
        report['input_training_step'] = args.debug_state.parent.name
        del debug
        initial = torch.load(args.initial_paths, map_location='cpu', weights_only=True)
        learned = {name: value.detach().clone() for name, value in model.named_parameters() if name in initial}
        rows, residuals, handles = {}, {}, []

        for index, block in enumerate(model.blocks):
            def before(module, inputs, index=index):
                prefix = f'net.blocks.{index}.'
                with safe_open(str(args.checkpoint), framework='pt', device='cpu') as block_stream:
                    weights = {name[len(prefix):]: block_stream.get_tensor(name).clone()
                               for name in block_stream.keys() if name.startswith(prefix)}
                module.load_state_dict(weights, strict=True, assign=True)
                module.requires_grad_(False)
            def after(module, inputs, output, index=index):
                if index in (0, 5, 22, 27):
                    rows[f'after_block_{index}'] = child_metrics(output)
                module.to('meta')
                print('BLOCK', index, round(time.monotonic() - started, 2), flush=True)
            handles.extend([block.register_forward_pre_hook(before), block.register_forward_hook(after)])
        handles.append(model.token_lift_io.register_forward_hook(
            lambda module, inputs, output: rows.update(after_lift=child_metrics(output[0]))))

        def residual_hook(name):
            def hook(module, inputs, output):
                reference = inputs[0].float().square().mean().sqrt()
                rms = output.float().square().mean().sqrt()
                residuals[name] = dict(output_rms=float(rms), input_rms=float(reference),
                    reference_space='compressed skip input' if name.endswith('.restore') else 'module input hidden',
                    fraction=float(rms / reference.clamp_min(1e-30)))
            return hook
        for name, module in model.rewiring_modules.named_modules():
            if module.__class__.__name__ == 'LocalCorrection':
                handles.append(module.register_forward_hook(residual_hook(name)))
            elif module.__class__.__name__ == 'CompressedSkip':
                handles.append(module.restore.register_forward_hook(residual_hook(name + '.restore')))

        predictions = {}
        for label in args.run_labels:
            rows, residuals = {}, {}
            if label != 'learned':
                with torch.no_grad():
                    params = dict(model.named_parameters())
                    for name, value in initial.items():
                        reset = label == 'added_reset' or (label == 'lift_reset' and name.startswith('token_lift_io.'))
                        reset = reset or (label == 'hybrid_reset' and name.startswith('rewiring_modules.'))
                        params[name].copy_(value if reset else learned[name])
            with torch.no_grad(), torch.autocast('cpu', dtype=compute_dtype, enabled=mixed, cache_enabled=False):
                value = model(x=noisy.to(compute_dtype), timesteps=sigma.to(compute_dtype), context=adapted,
                              padding_mask=torch.zeros((noisy.shape[0], 1, *noisy.shape[-2:]), dtype=compute_dtype))
            value = value.float()
            if not torch.isfinite(value).all():
                raise ValueError('Non-finite CPU prediction')
            predictions[label] = value
            report['runs'][label] = dict(stages=rows, residuals=residuals,
                                         prediction_rms=float(value.square().mean().sqrt()))
            report['elapsed_seconds'] = time.monotonic() - started
            (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print('RUN_COMPLETE', label, round(report['elapsed_seconds'], 2), flush=True)
        report['ablations'] = {}
        for label, value in predictions.items():
            if label == 'learned':
                continue
            difference = predictions['learned'] - value
            report['ablations'][label] = dict(mse=float(difference.square().mean()),
                relative_rms=float(difference.square().mean().sqrt() / predictions['learned'].square().mean().sqrt()))
        for handle in handles:
            handle.remove()
        report['cuda_initialized'] = torch.cuda.is_initialized()
        report['process_rss_gib'] = psutil.Process().memory_info().rss / 2**30
        report['private_memory_gib'] = getattr(psutil.Process().memory_info(), 'private', 0) / 2**30
        report['complete'] = True
        (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        assert not report['cuda_initialized']
        print('COMPLETE', json.dumps(report['ablations']), flush=True)


if __name__ == '__main__':
    main()
