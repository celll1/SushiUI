"""Opt-in codec, bridge-capacity and frozen-denoiser attribution for Anima."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys


SIGMAS = (.0625, .25, .5)


def save_report(output, report):
    (output / 'attribution.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')


def validate_sources(report, previous, selection):
    if report['selection'] != selection:
        raise ValueError('Use a fresh output directory for a different teacher selection')
    for key in ('checkpoint', 'checkpoint_step', 'checkpoint_sha256'):
        if report[key] != previous[key]:
            raise ValueError('Cached attribution and previous generation use different checkpoints')
    with open(report['checkpoint'], 'rb') as artifact:
        checksum = hashlib.file_digest(artifact, 'sha256').hexdigest()
    if checksum != report['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint checksum changed')


def conjugate_gradient(operator, rhs, *, iterations=160, tolerance=1e-7):
    import torch
    value = torch.zeros_like(rhs)
    residual = rhs.clone()
    direction = residual.clone()
    squared = (residual.double() ** 2).sum()
    initial = squared.sqrt()
    if initial == 0:
        return value, dict(iterations=0, relative_residual=0.)
    for index in range(iterations):
        mapped = operator(direction)
        denominator = (direction.double() * mapped.double()).sum()
        if denominator <= 0:
            raise ValueError('Bridge normal operator is not positive definite')
        step = (squared / denominator).to(rhs.dtype)
        value = value + step * direction
        residual = residual - step * mapped
        new_squared = (residual.double() ** 2).sum()
        if new_squared.sqrt() <= tolerance * initial:
            break
        direction = residual + (new_squared / squared).to(rhs.dtype) * direction
        squared = new_squared
    return value, dict(iterations=index+1, relative_residual=float(new_squared.sqrt()/initial))


def latent_error(value, target):
    delta = value.double() - target.double()
    return dict(mse=float(delta.square().mean()), max_abs=float(delta.abs().max()),
                relative_rmse=float(delta.square().mean().sqrt()/target.double().square().mean().sqrt().clamp_min(1e-12)))


def bridge_bound(weight):
    import torch
    center = torch.linalg.svdvals(weight[:, :, 1, 1].double())
    neighbors = sum(float(torch.linalg.matrix_norm(weight[:, :, y, x].double(), ord=2))
                    for y in range(3) for x in range(3) if (y, x) != (1, 1))
    return dict(center_min_singular=float(center[-1]), center_max_singular=float(center[0]),
                neighbor_norm_sum=neighbors, finite_grid_lower_bound=float(center[-1])-neighbors)


def load_pair(checkpoint):
    from safetensors import safe_open
    from core.models.components.latent_adapter import SpatialAlignmentPair
    with safe_open(checkpoint, framework='pt', device='cpu') as artifact:
        declaration = json.loads(artifact.metadata()['component.vae.alignment'])
        state = {key.split('.vae_latent_bridge.', 1)[1]: artifact.get_tensor(key)
                 for key in artifact.keys() if '.vae_latent_bridge.' in key}
    pair = SpatialAlignmentPair(declaration).float().eval().requires_grad_(False)
    pair.load_state_dict(state, strict=True)
    assert pair.ready
    return pair


def load_tensor(output, stem):
    import torch
    return torch.load(output / (stem+'.pt'), weights_only=True, map_location='cpu').float()


def pixels(path):
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(path) as image:
        assert image.size == (1024, 1024)
        return torch.from_numpy(np.array(image.convert('RGB')).copy()).permute(2, 0, 1)[None].float()/127.5-1


def decode(codec, latent, output, stem, report):
    import torch
    from PIL.PngImagePlugin import PngInfo
    from core.models.anima.anima_pipeline_ops import vae_decode_latents
    with torch.no_grad():
        image = vae_decode_latents(codec, latent.cuda())[0].convert('RGB')
    metadata = PngInfo()
    metadata.add_text('audit', json.dumps(dict(checkpoint_step=report['checkpoint_step'],
        checkpoint_sha256=report['checkpoint_sha256'], seed=report['seed'], arm=stem)))
    image.save(output / (stem+'.png'), pnginfo=metadata)
    report.setdefault('decoded', []).append(stem)
    report['peak_allocated_gib'] = max(report.get('peak_allocated_gib', 0.), torch.cuda.max_memory_allocated()/2**30)
    save_report(output, report)
    torch.cuda.empty_cache()
    print('DECODED', stem, flush=True)


def target_codec(checkpoint):
    import torch
    from core.models.common.vae_source import load_declared_latent_io
    from core.models.components.spatial_swap import restored_image_codec
    pair = load_pair(checkpoint)
    declared = load_declared_latent_io(checkpoint, arch='anima', download=False)
    codec, _ = restored_image_codec(declared.load_module(torch_dtype=torch.float32), declared, pair.declaration)
    codec.eval().requires_grad_(False)
    codec.disable_tiling()
    return codec


def codecs(args, selection, previous, report):
    import torch
    from core.models.anima.anima_loader import discover_anima_components, load_qwen_image_vae
    from core.models.common.module_identity import module_fingerprint
    from core.models.components.vae_registry import normalize
    discovered = discover_anima_components(args.companion)
    report['source_vae_path'] = discovered['vae']
    print('SOURCE_VAE', discovered['vae'], flush=True)
    source = load_qwen_image_vae(discovered['vae'], dtype=torch.float32).eval().requires_grad_(False)
    fingerprint = module_fingerprint(source)
    assert fingerprint == report['alignment']['source_identity'], 'Original VAE differs from bridge calibration source'
    report['source_vae_fingerprint'] = fingerprint
    source.cuda().disable_tiling()
    for case in selection['cases']:
        name = case['label']
        with torch.no_grad():
            latent = normalize(source.encode(pixels(case['teacher_png']).cuda().unsqueeze(2)).latent_dist.mode(), source)
        assert latent.shape == (1, 16, 1, 128, 128)
        torch.save(latent.cpu(), args.output / (name+'_original_mode.pt'))
        decode(source, latent, args.output, name+'_original_mode', report)
    source.cpu()
    del source
    gc.collect()
    torch.cuda.empty_cache()
    target = target_codec(report['checkpoint']).cuda()
    for case in selection['cases']:
        name = case['label']
        with torch.no_grad():
            posterior = target.encode(pixels(case['teacher_png']).cuda()).latent_dist
            mode = posterior.mode()
            sample = posterior.sample(generator=torch.Generator(device='cuda').manual_seed(report['posterior_seed']))
        assert mode.shape == sample.shape == (1, 64, 64, 64)
        report.setdefault('posterior_difference', {})[name] = latent_error(sample, mode)
        for kind, value in [('target_mode', mode), ('target_sample', sample)]:
            torch.save(value.cpu(), args.output / (name+'_'+kind+'.pt'))
            decode(target, value, args.output, name+'_'+kind, report)
    for case in previous['cases']:
        name = case['label']
        original = args.previous / (name+'_euler40.png')
        with torch.no_grad():
            latent = target.encode(pixels(original).cuda()).latent_dist.mode()
        torch.save(latent.cpu(), args.output / (name+'_generated_reencoded.pt'))
        decode(target, latent, args.output, name+'_generated_reencoded', report)
    target.cpu()
    del target
    gc.collect()
    torch.cuda.empty_cache()


def denoiser(args, selection, report):
    import torch
    from core.attention import AttentionMode
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_pipeline_ops import encode_prompt
    components = load_anima_components(report['checkpoint'], companion_path=args.companion,
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model, encoder = components['transformer'], components['text_encoder']
    model.eval().requires_grad_(False)
    assert not getattr(model, '_residual_unet_spec', None)
    assert getattr(model, 'latent_detail_refiner', None) is None
    assert model.model_channels == 2048 and len(model.blocks) == 28
    encoder.cuda().eval().requires_grad_(False)
    contexts = {}
    for text in [report['negative'], *[case['caption'] for case in selection['cases']]]:
        contexts[text] = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
                                      text, device='cuda', dtype=torch.bfloat16)
    encoder.cpu()
    torch.cuda.empty_cache()
    model.cuda()
    set_attention_backend(model, 'flash', AttentionMode.INFERENCE)
    noise = torch.randn((1, 64, 64, 64), device='cuda', dtype=torch.float32,
                        generator=torch.Generator(device='cuda').manual_seed(report['seed']))
    torch.save(noise.cpu(), args.output / 'diffusion_noise.pt')
    report['noise_sha256'] = hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest()
    captured = []
    capture = False
    def head_hook(_, inputs, value):
        if capture:
            captured.append(model.unpatchify(value).squeeze(2).detach().float().cpu())
    handle = model.final_layer.register_forward_hook(head_hook)
    padding = torch.zeros(1, 1, 64, 64, device='cuda', dtype=torch.bfloat16)
    def forward(state, sigma, text):
        context = contexts[text]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            return model(x=state.unsqueeze(2).to(torch.bfloat16),
                timesteps=torch.tensor([sigma], device='cuda', dtype=torch.bfloat16),
                context=context['prompt_embeds'], padding_mask=padding,
                target_input_ids=context['t5_input_ids'], target_attention_mask=context['t5_attn_mask'],
                source_attention_mask=context['source_mask']).squeeze(2).float()
    try:
        for case in selection['cases']:
            name, text = case['label'], case['caption']
            clean = load_tensor(args.output, name+'_target_sample').cuda()
            target = noise-clean
            for sigma in SIGMAS:
                arm = name+f'_single_{sigma:g}'
                state = (1-sigma)*clean+sigma*noise
                capture = True
                prediction = forward(state, sigma, text)
                capture = False
                assert len(captured) == 1
                torch.save(captured.pop(), args.output / (arm+'_internal.pt'))
                result = state-sigma*prediction
                torch.save(result.cpu(), args.output / (arm+'.pt'))
                report.setdefault('denoising', {})[arm] = dict(sigma=sigma, cfg=1., evaluations=1,
                    velocity=latent_error(prediction, target), clean_latent=latent_error(result, clean))
                print('PREDICTED', arm, flush=True)
            start = .25
            times = torch.linspace(start, 0., 33, device='cuda', dtype=torch.float32)
            for cfg in (1., 3.5):
                state = (1-start)*clean+start*noise
                for i in range(32):
                    conditional = forward(state, float(times[i]), text)
                    velocity = conditional
                    if cfg != 1:
                        null = forward(state, float(times[i]), report['negative'])
                        velocity = null+cfg*(conditional-null)
                    state = state+(times[i+1]-times[i])*velocity
                arm = name+f'_tail_cfg{cfg:g}'
                assert torch.isfinite(state).all()
                torch.save(state.cpu(), args.output / (arm+'.pt'))
                report['denoising'][arm] = dict(start_sigma=start, cfg=cfg, evaluations=32,
                    sigmas=times.cpu().tolist(), clean_latent=latent_error(state, clean))
                print('INTEGRATED', arm, flush=True)
            save_report(args.output, report)
    finally:
        handle.remove()
    model.cpu()
    del components, model, encoder, noise, contexts
    gc.collect()
    torch.cuda.empty_cache()


def bridges_and_readout(args, selection, report):
    import torch
    from torch.nn import functional as F
    pair = load_pair(report['checkpoint'])
    a, b = pair.input.projection, pair.output.projection
    assert tuple(a.weight.shape) == (80, 64, 3, 3) and tuple(b.weight.shape) == (64, 80, 3, 3)
    old = pair.declaration['old_channels']
    report['bridge_capacity'] = dict(input_raw=bridge_bound(a.weight[old:]),
                                     output_raw=bridge_bound(b.weight[:, old:]))
    forward_a = lambda value: F.conv2d(value, a.weight, padding=1)
    adjoint_a = lambda value: F.conv_transpose2d(value, a.weight, padding=1)
    forward_b = lambda value: F.conv2d(value, b.weight, padding=1)
    adjoint_b = lambda value: F.conv_transpose2d(value, b.weight, padding=1)
    stats = {}
    noise = load_tensor(args.output, 'diffusion_noise')
    with torch.no_grad():
        for case in selection['cases']:
            name = case['label']
            mode = load_tensor(args.output, name+'_target_mode')
            mapped = pair.input(mode)-a.bias[None, :, None, None]
            recovered, residual = conjugate_gradient(lambda value: adjoint_a(forward_a(value)), adjoint_a(mapped))
            torch.save(recovered, args.output / (name+'_input_oracle.pt'))
            dual, out_residual = conjugate_gradient(lambda value: forward_b(adjoint_b(value)), mode-b.bias[None, :, None, None])
            represented = pair.output(adjoint_b(dual))
            torch.save(represented, args.output / (name+'_output_oracle.pt'))
            report.setdefault('oracle', {})[name] = dict(input_inverse=dict(**residual, **latent_error(recovered, mode)),
                output_right_inverse=dict(**out_residual, **latent_error(represented, mode)))
            clean = load_tensor(args.output, name+'_target_sample')
            noisy = .75*clean+.25*noise
            torch.save(noisy, args.output / (name+'_noisy_025.pt'))
            report.setdefault('noisy_baseline', {})[name] = latent_error(noisy, clean)
            xx = torch.zeros(720, 720, dtype=torch.float64)
            xy = torch.zeros(720, 64, dtype=torch.float64)
            xs, ys = torch.zeros(720, dtype=torch.float64), torch.zeros(64, dtype=torch.float64)
            count = 0
            for sigma in SIGMAS:
                arm = name+f'_single_{sigma:g}'
                hidden = load_tensor(args.output, arm+'_internal')
                state = (1-sigma)*clean+sigma*noise
                effective = state.to(torch.bfloat16).float()
                baseline = pair.flow_velocity(hidden, convention='eps_minus_x0',
                    x_t=effective, sigma=torch.tensor([sigma]))
                target = noise-clean
                features = F.unfold(hidden, 3, padding=1)[0].T.double()
                error = (target-baseline).flatten(2)[0].T.double()
                xs += features.sum(0)
                ys += error.sum(0)
                xx += features.T@features
                xy += features.T@error
                count += features.shape[0]
                if sigma == .25:
                    torch.save(state-sigma*baseline, args.output / (name+'_bridge_fp32_025.pt'))
            stats[name] = dict(xx=xx, xy=xy, xs=xs, ys=ys, count=count)
        for case in selection['cases']:
            name = case['label']
            training = [value for key, value in stats.items() if key != name]
            count = sum(value['count'] for value in training)
            xm = sum(value['xs'] for value in training)/count
            ym = sum(value['ys'] for value in training)/count
            gram = sum(value['xx'] for value in training)/count-torch.outer(xm, xm)
            cross = sum(value['xy'] for value in training)/count-torch.outer(xm, ym)
            penalty = .01*gram.diag().mean().clamp_min(1e-12)
            delta = torch.linalg.solve(gram+penalty*torch.eye(720, dtype=torch.float64), cross)
            bias = (ym-xm@delta).float()
            delta = delta.T.reshape(64, 80, 3, 3).float()
            clean = load_tensor(args.output, name+'_target_sample')
            values = {}
            for sigma in SIGMAS:
                state = (1-sigma)*clean+sigma*noise
                hidden = load_tensor(args.output, name+f'_single_{sigma:g}_internal')
                baseline = pair.flow_velocity(hidden, convention='eps_minus_x0',
                    x_t=state.to(torch.bfloat16).float(), sigma=torch.tensor([sigma]))
                fitted = baseline+F.conv2d(hidden, delta, bias, padding=1)
                values[str(sigma)] = dict(current=latent_error(baseline, noise-clean),
                    refit=latent_error(fitted, noise-clean))
                if sigma == .25:
                    torch.save(state-sigma*fitted, args.output / (name+'_crossfit_025.pt'))
            report.setdefault('readout_crossfit', {})[name] = dict(training_cases=[v['label'] for v in selection['cases'] if v['label'] != name],
                ridge=.01, train_rows=count, evaluated=values,
                scope='Leave-one-image-out residual output-bridge refit; same frozen input bridge, DiT and noise residual; both readouts FP32. No fit on held-out teacher.')
            print('BRIDGE_ORACLES_AND_CROSSFIT', name, flush=True)
            save_report(args.output, report)
    residual_diagnostics(args, selection, report)


def residual_diagnostics(args, selection, report):
    import torch
    pair = load_pair(report['checkpoint'])
    full_bounds = {side: bridge_bound(getattr(pair, side).projection.weight) for side in ('input', 'output')}
    report['full_projection_norm_upper_bound'] = {
        side: value['center_max_singular']+value['neighbor_norm_sum'] for side, value in full_bounds.items()}
    noise = load_tensor(args.output, 'diffusion_noise')
    rows, summaries = {}, {}
    with torch.no_grad():
        for case in selection['cases']:
            name = case['label']
            clean = load_tensor(args.output, name+'_target_sample')
            rows[name], summaries[name] = {}, {}
            for sigma in SIGMAS:
                state = (1-sigma)*clean+sigma*noise
                hidden = load_tensor(args.output, name+f'_single_{sigma:g}_internal')
                effective = state.to(torch.bfloat16).float()
                level = torch.tensor([sigma])
                residual = pair.noise_alignment.residual(pair.noise_prior.estimate(effective, level))
                prediction = pair.flow_velocity(hidden, convention='eps_minus_x0', x_t=effective, sigma=level)
                target = noise-clean
                actual = (state-load_tensor(args.output, name+f'_single_{sigma:g}'))/sigma
                rows[name][sigma] = prediction, residual, state, clean, target
                summaries[name][str(sigma)] = dict(current_mse=latent_error(prediction, target)['mse'],
                    no_output_residual_mse=latent_error(prediction-residual, target)['mse'],
                    residual_rms=float(residual.square().mean().sqrt()),
                    fp32_readout_difference=latent_error(prediction, actual),
                    actual_velocity_error=latent_error(actual, target))
        for name, own in rows.items():
            training = [row for other, items in rows.items() if other != name for row in items.values()]
            numerator = sum(float(((row[4]-row[0]).double()*row[1].double()).sum()) for row in training)
            denominator = sum(float(row[1].double().square().sum()) for row in training)
            gain = 1+numerator/denominator
            for sigma, (prediction, residual, state, clean, target) in own.items():
                fitted = prediction+(gain-1)*residual
                summaries[name][str(sigma)].update(heldout_gain=gain,
                    heldout_gain_mse=latent_error(fitted, target)['mse'])
                if sigma == .25:
                    torch.save(state-sigma*(prediction-residual), args.output/(name+'_residual_off_025.pt'))
                    torch.save(state-sigma*fitted, args.output/(name+'_residual_gain_025.pt'))
    report['residual_ablation'] = summaries
    (args.output/'residual_ablation.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
    save_report(args.output, report)


def decode_predictions(args, selection, report):
    codec = target_codec(report['checkpoint']).cuda()
    for case in selection['cases']:
        name = case['label']
        arms = ['input_oracle', 'output_oracle', 'noisy_025', *[f'single_{s:g}' for s in SIGMAS],
                'tail_cfg1', 'tail_cfg3.5', 'bridge_fp32_025', 'crossfit_025']
        for arm in arms:
            if name+'_'+arm in report.get('decoded', []) and (args.output/(name+'_'+arm+'.png')).is_file():
                continue
            decode(codec, load_tensor(args.output, name+'_'+arm), args.output, name+'_'+arm, report)
    codec.cpu()
    report['completed'] = True
    save_report(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--companion', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=['all', 'codecs', 'model', 'analysis', 'decode'], default='all')
    parser.add_argument('--memory-cap-gib', type=float, default=26.)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    previous = json.loads((args.previous/'report.json').read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output/'attribution.json'
    report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else dict(
        checkpoint=previous['checkpoint'], checkpoint_step=previous['checkpoint_step'],
        checkpoint_sha256=previous['checkpoint_sha256'], alignment=previous['alignment'],
        seed=previous['seed'], posterior_seed=previous['seed']+1, negative=previous['cases'][0]['negative'],
        selection=selection, precision='FP32 codec/weights/state/integration; BF16 DiT autocast; TF32 disabled',
        architecture=previous['architecture'], vae=previous['vae'], single_sigmas=SIGMAS,
        tail='Teacher posterior-sampled latent noised at sigma .25; 32 linear Euler intervals to zero; not txt2img',
        oracle_scope='Input inverse and output right inverse use teacher latents for diagnosis only; not inference paths',
        generated_cycle='Previous same-checkpoint Euler40 PNG -> target encoder mode -> target decoder', decoded=[])
    validate_sources(report, previous, selection)
    if isinstance(report.get('oracle'), str):
        report['oracle_scope'] = report.pop('oracle')
    report['completed'] = False
    if args.stage != 'analysis':
        free, total = torch.cuda.mem_get_info()
        if free < (args.memory_cap_gib+2)*2**30:
            raise RuntimeError(f'Insufficient free memory for isolated validation: {free/2**30:.2f} GiB')
        torch.cuda.set_per_process_memory_fraction(args.memory_cap_gib*2**30/total)
    stages = [('codecs', codecs), ('model', denoiser), ('analysis', bridges_and_readout), ('decode', decode_predictions)]
    for name, operation in stages:
        if args.stage not in ('all', name):
            continue
        print('STAGE', name, flush=True)
        if name == 'codecs':
            operation(args, selection, previous, report)
        else:
            operation(args, selection, report)
        save_report(args.output, report)
    print('FINISHED', args.stage, flush=True)


if __name__ == '__main__':
    main()
