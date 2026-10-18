"""Opt-in frozen Anima normalized-head capacity witness, without a training run."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time


def save(output, report):
    (output/'head_capacity.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')


def pack(value):
    b, c, h, w = value.shape
    return value.reshape(b, c, h//2, 2, w//2, 2).permute(0, 2, 4, 3, 5, 1).reshape(b, h//2, w//2, 4*c)


def unpack(value, channels):
    b, h, w, _ = value.shape
    return value.reshape(b, h, w, 2, 2, channels).permute(0, 5, 1, 3, 2, 4).reshape(b, channels, 2*h, 2*w)


def head_modules(checkpoint):
    import torch
    from safetensors import safe_open
    previous = torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init
    try:
        torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
        torch.cuda._lazy_init = lambda *a, **k: None
        torch._C._cuda_init = lambda *a, **k: None
        from core.models.anima.anima_models import Timesteps, TimestepEmbedding, FinalLayer, RMSNorm
    finally:
        torch.cuda.get_device_capability, torch.cuda._lazy_init, torch._C._cuda_init = previous
    with safe_open(checkpoint, framework='pt', device='cpu') as artifact:
        state = {key.removeprefix('net.'): artifact.get_tensor(key).float() for key in artifact.keys()
                 if key.startswith(('net.t_embedder.', 'net.t_embedding_norm.', 'net.final_layer.'))}
    weight = state['final_layer.linear.weight']
    width, channels = weight.shape[1], weight.shape[0]//4
    lora = state['t_embedder.1.linear_2.weight'].shape[0] == 3*width
    rank = state['final_layer.adaln_modulation.1.weight'].shape[0]
    embedding = torch.nn.Sequential(Timesteps(width), TimestepEmbedding(width, width, lora))
    norm = RMSNorm(width, eps=1e-6)
    final = FinalLayer(width, 2, 1, channels, lora, rank)
    for prefix, module in [('t_embedder', embedding), ('t_embedding_norm', norm), ('final_layer', final)]:
        module.load_state_dict({key.removeprefix(prefix+'.'): value for key, value in state.items()
                                if key.startswith(prefix+'.')}, strict=True)
        module.eval().requires_grad_(False)
    return embedding, norm, final


def head_geometry(modules, sigma):
    import torch
    embedding, norm, final = modules
    with torch.no_grad():
        emb, extra = embedding(torch.tensor([[sigma]], dtype=torch.float32))
        emb = norm(emb)
        modulation = final.adaln_modulation(emb)
        if extra is not None:
            modulation = modulation+extra[..., :2*final.hidden_size]
        shift, scale = modulation.chunk(2, -1)
        weight = final.linear.weight.double()
        effective = weight*(1+scale.double().flatten())[None]
        centered = effective-effective.mean(-1, keepdim=True)
        left, singular, right = torch.linalg.svd(centered, full_matrices=False)
        active = singular > singular[0]*1e-10
        left, singular, right = left[:, active], singular[active], right[active]
        basis = right.T.contiguous()
        coefficients = left*singular[None]
        offset = weight@shift.double().flatten()
        null = torch.randn(final.hidden_size, dtype=torch.float64,
                           generator=torch.Generator().manual_seed(901))
        null -= null.mean()
        null -= basis@(basis.T@null)
        null -= null.mean()
        null /= null.norm()
    return dict(coefficients=coefficients, basis=basis, offset=offset, null=null,
                singular=singular, emb=emb, extra=extra, left=left,
                hidden_width=final.hidden_size, radius=math.sqrt(final.hidden_size/(1+final.layer_norm.eps)))


def project_ball(value, radius):
    return value*(radius/value.norm(dim=-1, keepdim=True).clamp_min(radius))


def constrained_fit(forward, adjoint, initial, desired, radius, *, iterations, trace_every=100):
    import torch
    value = project_ball(initial.clone(), radius)
    initial_error = float((forward(value)-desired).double().square().mean())
    if initial_error < 1e-9:
        return value, [dict(iteration=0, velocity_mse=initial_error, mode='feasible inverse witness')]
    accelerated = value.clone()
    momentum, lipschitz = 1., None
    probe = torch.randn_like(value)
    probe /= probe.norm()
    for _ in range(50):
        mapped = adjoint(forward(probe))
        probe = mapped/mapped.norm().clamp_min(1e-30)
    lipschitz = float((probe*adjoint(forward(probe))).sum())*1.02
    trace, best, best_error = [], value.clone(), float('inf')
    with torch.no_grad():
        for step in range(iterations):
            residual = forward(accelerated)-desired
            gradient = adjoint(residual)
            while True:
                candidate = project_ball(accelerated-gradient/lipschitz, radius)
                delta = candidate-accelerated
                mapped_delta = forward(delta)
                if float(mapped_delta.double().square().sum()) <= lipschitz*float(delta.double().square().sum())*(1+1e-6)+1e-14:
                    break
                lipschitz *= 2
            next_momentum = (1+math.sqrt(1+4*momentum*momentum))/2
            accelerated = candidate+(momentum-1)/next_momentum*(candidate-value)
            value, momentum = candidate, next_momentum
            if step == 0 or (step+1) % trace_every == 0 or step+1 == iterations:
                error = float((forward(value)-desired).double().square().mean())
                if error < best_error:
                    best, best_error = value.clone(), error
                row = dict(iteration=step+1, velocity_mse=error, lipschitz=lipschitz)
                trace.append(row)
                print('CONSTRAINED', json.dumps(row), flush=True)
                if error < 1e-11:
                    break
    return best, trace


def convex_bounds(value, desired, weight, coefficients, channels, radius):
    import torch
    from torch.nn import functional as F
    value, desired, weight, coefficients = [item.double().cpu() for item in (value, desired, weight, coefficients)]
    residual = F.conv2d(unpack(value@coefficients.T, channels), weight, padding=1)-desired
    gradient = pack(F.conv_transpose2d(residual, weight, padding=1))@coefficients
    primal = .5*residual.square().sum()
    gap = (value*gradient).sum()+radius*gradient.norm(dim=-1).sum()
    return dict(upper_velocity_mse=float(2*primal/residual.numel()),
                lower_velocity_mse=max(0., float(2*(primal-gap)/residual.numel())),
                duality_gap_mse=float(2*gap/residual.numel()))


def prepare(args, source, report):
    import torch
    modules = head_modules(source['checkpoint'])
    report['geometry'] = {}
    for sigma in args.sigmas:
        geometry = head_geometry(modules, sigma)
        torch.save(geometry, args.output/f'geometry_{sigma:g}.pt')
        report['geometry'][str(sigma)] = dict(rank=len(geometry['singular']),
            min_singular=float(geometry['singular'][-1]), max_singular=float(geometry['singular'][0]),
            hidden_width=geometry['hidden_width'], normalized_radius=geometry['radius'])
    assert not torch.cuda.is_initialized()
    save(args.output, report)
    print('PREPARED', json.dumps(report['geometry']), flush=True)


def fit(args, source, report):
    import torch
    from torch.nn import functional as F
    from anima_artifact_attribution_probe import load_pair, load_tensor, latent_error, conjugate_gradient
    device = args.device
    pair = load_pair(source['checkpoint']).to(device)
    modules = tuple(module.to(device) for module in head_modules(source['checkpoint']))
    embedding, norm, final = modules
    channels, width = pair.output.source_channels, final.hidden_size
    weight = pair.output.projection.weight
    noise = load_tensor(args.previous, 'diffusion_noise').to(device)
    for sigma in args.sigmas:
        geometry = torch.load(args.output/f'geometry_{sigma:g}.pt', weights_only=True)
        c = geometry['coefficients'].float().to(device)
        basis = geometry['basis'].float().to(device)
        offset = geometry['offset'].float().to(device)
        radius = geometry['radius']
        forward = lambda value: F.conv2d(unpack(value@c.T, channels), weight, padding=1)
        adjoint = lambda value: pack(F.conv_transpose2d(value, weight, padding=1))@c
        emb, extra = geometry['emb'].to(device), geometry['extra'].to(device)
        for case in source['selection']['cases']:
            name, arm = case['label'], f"{case['label']}_s{sigma:g}"
            clean = load_tensor(args.previous, name+'_target_sample').to(device)
            state = (1-sigma)*clean+sigma*noise
            effective = state.to(torch.bfloat16).float()
            level = torch.tensor([sigma], device=device)
            target = noise-clean
            with torch.no_grad():
                zero = torch.zeros((1, channels, *clean.shape[-2:]), device=device)
                constant = pair.flow_velocity(zero, convention='eps_minus_x0', x_t=effective, sigma=level)
                rhs = target-constant
                dual, cg = conjugate_gradient(lambda v: F.conv2d(F.conv_transpose2d(v, weight, padding=1), weight, padding=1),
                                               rhs, iterations=500, tolerance=1e-7)
                free = F.conv_transpose2d(dual, weight, padding=1)
                free_prediction = pair.flow_velocity(free, convention='eps_minus_x0', x_t=effective, sigma=level)
                torch.save((state-sigma*free_prediction).cpu(), args.output/(arm+'_free_bridge.pt'))
                initial = ((pack(free)-offset)@geometry['left'].float().to(device))/geometry['singular'].float().to(device)
                needed = initial.norm(dim=-1)/math.sqrt(width)
                initial_stats = dict(min_rms=float(needed.min()), median_rms=float(needed.median()),
                    max_rms=float(needed.max()), feasible_fraction=float((needed <= radius/math.sqrt(width)).float().mean()))
                desired = target-constant-F.conv2d(unpack(offset.expand(1, 32, 32, -1), channels), weight, padding=1)
                initial_error = float((forward(project_ball(initial, radius))-desired).square().mean())
                print('CASE', arm, json.dumps(initial_stats), 'initial_mse', initial_error, flush=True)
            started = time.monotonic()
            value, trace = constrained_fit(forward, adjoint, initial, desired, radius, iterations=args.iterations)
            with torch.no_grad():
                null = geometry['null'].float().to(device)
                normalized = value@basis.T+(radius*radius-value.square().sum(-1, keepdim=True)).clamp_min(0).sqrt()*null
                hidden = normalized*math.sqrt(1+final.layer_norm.eps)
                actual = unpack(final(hidden[:, None], emb, adaln_lora_B_T_3D=extra, use_fp32=True).squeeze(1), channels)
                prediction = pair.flow_velocity(actual, convention='eps_minus_x0', x_t=effective, sigma=level)
                reduced = forward(value)+target-desired
                torch.save((state-sigma*prediction).cpu(), args.output/(arm+'_normalized_fp32.pt'))
                torch.save(hidden.cpu(), args.output/(arm+'_pre_layernorm_hidden.pt'))
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    bf_emb, bf_extra = embedding(torch.tensor([[sigma]], device=device, dtype=torch.bfloat16))
                    bf_emb = norm(bf_emb)
                    bf_actual = unpack(final(hidden[:, None].to(torch.bfloat16), bf_emb,
                        adaln_lora_B_T_3D=bf_extra, use_fp32=False).squeeze(1), channels)
                    bf_prediction = pair.flow_velocity(bf_actual, convention='eps_minus_x0',
                        x_t=effective.to(torch.bfloat16), sigma=level.to(torch.bfloat16)).float()
                torch.save((state-sigma*bf_prediction).cpu(), args.output/(arm+'_normalized_bf16.pt'))
                bound = convex_bounds(value, desired, weight, c, channels, math.sqrt(width))
                result = dict(sigma=sigma, target='eps_minus_x0', free_bridge=latent_error(free_prediction, target),
                    free_bridge_cg=cg, free_bridge_witness_required_normalized=initial_stats,
                    projected_initial_velocity_mse=initial_error, trace=trace, convex_bounds=bound,
                    normalized_fp32_velocity=latent_error(prediction, target),
                    normalized_fp32_clean=latent_error(state-sigma*prediction, clean),
                    actual_head_vs_reduced=latent_error(prediction, reduced),
                    normalized_bf16_velocity=latent_error(bf_prediction, target),
                    normalized_bf16_clean=latent_error(state-sigma*bf_prediction, clean),
                    seconds=time.monotonic()-started)
                assert result['actual_head_vs_reduced']['mse'] < 1e-8
                assert torch.isfinite(hidden).all() and torch.isfinite(prediction).all()
                report.setdefault('cases', {})[arm] = result
                save(args.output, report)
                print('RESULT', arm, json.dumps({key: result[key] for key in
                    ('normalized_fp32_velocity', 'normalized_bf16_velocity', 'actual_head_vs_reduced')}), flush=True)
    for module in (*modules, pair):
        module.cpu()
    gc.collect()
    if device == 'cuda':
        report['fit_peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
        torch.cuda.empty_cache()
    save(args.output, report)


def decode_outputs(args, source, report):
    import torch
    from PIL.PngImagePlugin import PngInfo
    from anima_artifact_attribution_probe import target_codec, load_tensor
    from core.models.anima.anima_pipeline_ops import vae_decode_latents
    codec = target_codec(source['checkpoint']).to(args.device)
    for arm in report['cases']:
        for kind in ('free_bridge', 'normalized_fp32', 'normalized_bf16'):
            stem = arm+'_'+kind
            if (args.output/(stem+'.png')).is_file():
                continue
            if args.device == 'cuda':
                free, _ = torch.cuda.mem_get_info()
                if free < 16*2**30:
                    raise RuntimeError('Decode needs 16 GiB free; use CPU decode or retry without stopping training')
            with torch.no_grad():
                image = vae_decode_latents(codec, load_tensor(args.output, stem).to(args.device))[0].convert('RGB')
            info = PngInfo()
            info.add_text('audit', json.dumps(dict(arm=stem, checkpoint_sha256=source['checkpoint_sha256'],
                scope='Teacher-target optimized free hidden; NOT text-to-image generation')))
            image.save(args.output/(stem+'.png'), pnginfo=info)
            print('DECODED', stem, flush=True)
            if args.device == 'cuda':
                torch.cuda.empty_cache()
    report['completed'] = True
    if args.device == 'cuda':
        report['decode_peak_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30
    save(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=['prepare', 'fit', 'decode'], required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--iterations', type=int, default=3000)
    parser.add_argument('--sigmas', nargs='+', type=float, default=[.25, 1.])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.iterations < 1 or any(not 0 < sigma <= 1 for sigma in args.sigmas):
        raise ValueError('Use positive iteration counts and sigmas in (0, 1]')
    if args.stage == 'prepare' and args.device != 'cpu':
        raise ValueError('Geometry preparation is CPU-only')
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(2201)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = json.loads((args.previous/'attribution.json').read_text(encoding='utf-8'))
    if source['alignment']['new_channels'] != 64 or source['alignment'].get('passthrough') != 'full':
        raise ValueError('This witness expects the audited 64ch target / 80ch full-passthrough checkpoint')
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'head_capacity.json'
    report = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(
        checkpoint=source['checkpoint'], checkpoint_step=source['checkpoint_step'],
        checkpoint_sha256=source['checkpoint_sha256'], seed=source['seed'], sigmas=args.sigmas,
        scope='Frozen weights; only free pre-LayerNorm hidden optimized using equivalent normalized-head ball coordinates.',
        limits='Teacher-target oracle, no text conditioning or DiT trunk; bounds apply to FP32 coefficients and LayerNorm-domain closure, not sampled generation.',
        architecture=source['architecture'], selection=source['selection'], completed=False)
    if (report['checkpoint_sha256'] != source['checkpoint_sha256'] or report['sigmas'] != args.sigmas
            or report['selection'] != source['selection']):
        raise ValueError('Use a fresh output directory for different inputs')
    if args.stage == 'fit':
        if list(args.output.glob('*_normalized_fp32.png')):
            raise ValueError('Use a fresh output directory when refitting already decoded witnesses')
        report['completed'] = False
    if args.stage == 'prepare':
        with open(source['checkpoint'], 'rb') as artifact:
            assert hashlib.file_digest(artifact, 'sha256').hexdigest() == source['checkpoint_sha256']
    if args.device == 'cuda':
        free, total = torch.cuda.mem_get_info()
        cap = 16. if args.stage == 'decode' else 2.
        if free < (cap+2)*2**30:
            raise RuntimeError('Insufficient GPU headroom; leave training running and use CPU')
        torch.cuda.set_per_process_memory_fraction(cap*2**30/total)
    {'prepare': prepare, 'fit': fit, 'decode': decode_outputs}[args.stage](args, source, report)


if __name__ == '__main__':
    main()
