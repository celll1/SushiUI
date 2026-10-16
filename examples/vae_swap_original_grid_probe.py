"""Opt-in Anima original-grid initialization audit; never edits or starts a run."""
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))

import numpy as np
from PIL import Image, ImageOps
import torch

from core.experiments.vae_alignment import approved_image_paths, fit_affine, fit_orthogonal, metrics, pack, rows
from core.experiments.vae_token_initialization import (
    CanonicalAnimaProbe, OrthogonalTokenCoordinates, SimilarityTokenCoordinates,
    RidgeHeadCalibration, TokenGeometry, fit_similarity, fold_anima_io,
)


def encode(args, paths, *, target):
    from core.models.components.vae_registry import normalize
    from core.models.common.vae_source import resolve_vae_source
    from core.models.anima.anima_loader import discover_anima_components, load_qwen_image_vae
    if target:
        resolved = resolve_vae_source(args.target_source, download=False)
        vae = resolved.load_module(torch_dtype=torch.float32)
        identity = resolved.latent_hash
        pixel_channels = int(resolved.config.get('in_channels', resolved.config.get('input_channels', 3)))
    else:
        discovered = discover_anima_components(args.native_model)
        vae = load_qwen_image_vae(discovered['vae'], dtype=torch.float32)
        identity = str(discovered['vae'])
        pixel_channels = 3
    vae.to(args.device).eval().requires_grad_(False)
    latents = []
    start = time.perf_counter()
    with torch.no_grad():
        for i, path in enumerate(paths):
            with Image.open(path) as image:
                image = ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'),
                                     (args.side, args.side), method=Image.Resampling.LANCZOS)
                pixels = torch.from_numpy(np.array(image).copy()).permute(2, 0, 1).float()/127.5-1
            value = pixels[None, :, None].to(args.device)
            if pixel_channels == 4:
                value = torch.cat((value, torch.ones_like(value[:, :1])), dim=1)
            elif pixel_channels != 3:
                raise ValueError('This image probe supports RGB or opaque RGBA encoders')
            latent = normalize(vae.encode(value).latent_dist.mode(), vae)
            latents.append(latent.squeeze(2).float().cpu())
            if i % 4 == 0:
                print(f"{'target' if target else 'source'} encode {i+1}/{len(paths)}", flush=True)
    seconds = time.perf_counter()-start
    del vae
    gc.collect()
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    return torch.cat(latents), dict(identity=identity, seconds=seconds)


def diagnostics(source, target, split):
    width = source.shape[1]
    identity = fit_orthogonal(source[:split], source[:split])
    identity.weight = torch.eye(width, dtype=torch.float64)
    identity.bias.zero_()
    maps = dict(identity=identity, ridge=fit_affine(target[:split], source[:split]),
                orthogonal=fit_orthogonal(target[:split], source[:split]),
                similarity=fit_similarity(target[:split], source[:split]).clean_map())
    report = {}
    for name, mapping in maps.items():
        values = mapping(target)
        singular = torch.linalg.svdvals(mapping.weight)
        report[name] = dict(train=metrics(values[:split], source[:split]),
            heldout=metrics(values[split:], source[split:]), **mapping.diagnostics(),
            singular_min=float(singular.min()), singular_max=float(singular.max()))
    return maps, report


def coordinate_for(name, mapping):
    if name == 'similarity':
        gain = float(mapping.weight.square().sum().sqrt()/len(mapping.bias)**.5)
        return SimilarityTokenCoordinates(mapping.weight/gain, mapping.bias, gain)
    return OrthogonalTokenCoordinates(mapping.weight, mapping.bias)


def evaluate_flow(args, model, coordinate, geometry, target, indices, contexts, label):
    probe = CanonicalAnimaProbe(model, coordinate, geometry)
    generator = torch.Generator(device=args.device)
    result = {}
    for sigma in (0., .25, .5, .75, 1.):
        losses = []
        for index, cond in zip(indices, contexts):
            clean = target[index:index+1, :, None].to(args.device)
            generator.manual_seed(731+index)
            noise = torch.randn(clean.shape, generator=generator, device=args.device)
            xt = ((1-sigma)*clean+sigma*noise).to(torch.bfloat16)
            with torch.no_grad(), torch.autocast(args.device, dtype=torch.bfloat16):
                predicted = probe(xt, torch.tensor([sigma], device=args.device), cond['prompt_embeds'],
                    padding_mask=xt.new_zeros(1, 1, args.side//8, args.side//8),
                    target_input_ids=cond['t5_input_ids'], target_attention_mask=cond['t5_attn_mask'],
                    source_attention_mask=cond['source_mask'])
            losses.append(float((predicted-(noise-clean)).square().mean()))
        result[str(sigma)] = dict(mse=float(np.mean(losses)), per_image=losses)
        if args.validation_count:
            result[str(sigma)].update(validation_mse=float(np.mean(losses[:args.validation_count])),
                test_mse=float(np.mean(losses[args.validation_count:])))
        print(f"backbone {label} sigma={sigma}: {result[str(sigma)]['mse']:.6g}", flush=True)
    return result


def calibrate_head(args, model, coordinate, geometry, records, target, components):
    from core.models.anima.anima_pipeline_ops import encode_prompt
    head = model.final_layer.linear
    permutation = torch.arange(64).reshape(4, 16).T.flatten()
    prior = head.weight.detach().float().cpu()[permutation]
    calibration = RidgeHeadCalibration(prior, torch.zeros(64), ridge=.1)
    contexts = []
    te = components['text_encoder'].to(args.device)
    with torch.no_grad():
        for record in records[:args.fit_count]:
            contexts.append(encode_prompt(te, components['tokenizer'], components['t5_tokenizer'],
                record['caption'], device=args.device))
    te.to('cpu')
    captured = []
    hook = head.register_forward_pre_hook(lambda module, values: captured.append(values[0].detach()))
    probe = CanonicalAnimaProbe(model, coordinate, geometry)
    generator = torch.Generator(device=args.device)
    try:
        with torch.no_grad():
            for index, cond in enumerate(contexts):
                clean = target[index:index+1, :, None].to(args.device)
                for exposure, sigma in enumerate((.05, .25, .5, .75, .95, 1.)):
                    generator.manual_seed(1901+6*index+exposure)
                    noise = torch.randn(clean.shape, generator=generator, device=args.device)
                    xt = ((1-sigma)*clean+sigma*noise).to(torch.bfloat16)
                    with torch.autocast(args.device, dtype=torch.bfloat16):
                        probe(xt, torch.tensor([sigma], device=args.device), cond['prompt_embeds'],
                            padding_mask=xt.new_zeros(1, 1, args.side//8, args.side//8),
                            target_input_ids=cond['t5_input_ids'], target_attention_mask=cond['t5_attn_mask'],
                            source_attention_mask=cond['source_mask'])
                    features = captured.pop().reshape(-1, geometry.hidden_width)
                    source_target = torch.einsum('bihw,ij->bjhw',
                        noise.squeeze(2)-coordinate.gain*clean.squeeze(2), coordinate.weight.float())
                    source_target -= coordinate.bias.float()[None, :, None, None]
                    denominator = 1-sigma+coordinate.gain*sigma
                    calibration.add(features, rows(source_target), row_scale=1/denominator)
                if index % 4 == 0:
                    print(f"frozen head calibration {index+1}/{args.fit_count}", flush=True)
    finally:
        hook.remove()
    weight, bias = calibration.finish()
    inverse_permutation = torch.argsort(permutation)
    head.weight = torch.nn.Parameter(weight[inverse_permutation].to(args.device, torch.float32), requires_grad=False)
    head.bias = torch.nn.Parameter(bias[inverse_permutation].to(args.device, torch.float32), requires_grad=False)
    torch.save(dict(weight=head.weight.detach().cpu(), bias=head.bias.detach().cpu(),
        scope='Experimental source-phase head only; not a complete deployable checkpoint'), Path(args.output)/'calibrated_head.pt')
    return dict(ridge=.1, fit_images=args.fit_count, exposures=6*args.fit_count,
        sigmas=[.05, .25, .5, .75, .95, 1.],
        rows=calibration.count, delta_relative_norm=float((weight-prior).norm()/prior.norm()),
        bias_norm=float(bias.norm()), target_loss_weight='1/(1-sigma+gain*sigma)^2')


def backbone_probe(args, records, source, target, maps, geometry):
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompt
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    os.environ['HF_HUB_OFFLINE'] = '1'
    components = load_anima_components(args.native_model, dit_dtype=torch.bfloat16,
        te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model = components['transformer'].to(args.device).eval().requires_grad_(False)
    set_attention_backend(model, 'sdpa', AttentionMode.TRAINING)
    te = components['text_encoder'].to(args.device).eval().requires_grad_(False)
    contexts = []
    indices = list(range(args.fit_count, len(records)))
    with torch.no_grad():
        for index in indices:
            encoded = encode_prompt(te, components['tokenizer'], components['t5_tokenizer'], records[index]['caption'], device=args.device)
            contexts.append({name: value.to(args.device) for name, value in encoded.items()})
    te.to('cpu')
    components['vae'].to('cpu')
    torch.cuda.empty_cache()
    generator = torch.Generator(device=args.device).manual_seed(731)
    results, embedding = {}, {}
    for name in ('identity', 'orthogonal', 'similarity'):
        mapping = maps[name]
        coordinate = coordinate_for(name, mapping).to(args.device)
        results[name] = evaluate_flow(args, model, coordinate, geometry, target, indices, contexts, name)
        with torch.no_grad():
            folded = fold_anima_io(model.x_embedder.proj[1].weight, model.final_layer.linear.weight,
                                   coordinate, geometry)
            x = target[indices].double()
            masks = torch.randn(len(indices), 4, *x.shape[-2:]).double()
            alpha = torch.linspace(0, 1, len(indices)).double()
            native, _ = coordinate.flow_state(x, 1-alpha)
            native = native.cpu()
            weight = model.x_embedder.proj[1].weight.double().cpu()
            reference = torch.nn.functional.conv2d(torch.cat((native, masks), 1), weight[:, :, None, None])
            gain = getattr(coordinate, 'gain', 1.)
            denominator = (alpha+gain*(1-alpha))[:, None, None, None]
            actual = gain/denominator*torch.nn.functional.conv2d(x, folded['input_weight'][:, :, None, None])
            actual += torch.nn.functional.conv2d(masks, folded['mask_weight'][:, :, None, None])
            actual += alpha[:, None, None, None]/denominator*folded['input_clean_bias'][None, :, None, None]
            embedding[name] = dict(fold_fp64_max_abs=float((reference-actual).abs().max()),
                input_weight_shape=list(folded['input_weight'].shape), output_weight_shape=list(folded['output_weight'].shape))
            torch.save(folded, Path(args.output)/f'{name}_folded_io.pt')
    head_fit = None
    if args.head_calibration:
        coordinate = coordinate_for('similarity', maps['similarity']).to(args.device)
        head_fit = calibrate_head(args, model, coordinate, geometry, records, target, components)
        results['similarity_head_calibrated'] = evaluate_flow(args, model, coordinate, geometry,
            target, indices, contexts, 'similarity_head_calibrated')
    # Native real-weight backward through the new external coordinates.
    for parameter in model.final_layer.parameters():
        parameter.requires_grad_(True)
    cond, index = contexts[0], indices[0]
    clean = target[index:index+1, :, None].to(args.device)
    noise = torch.randn(clean.shape, generator=generator, device=args.device)
    probe = CanonicalAnimaProbe(model, coordinate_for('similarity', maps['similarity']).to(args.device), geometry)
    with torch.autocast(args.device, dtype=torch.bfloat16):
        value = probe(((clean+noise)*.5).to(torch.bfloat16), torch.tensor([.5], device=args.device),
            cond['prompt_embeds'], padding_mask=clean.new_zeros(1, 1, args.side//8, args.side//8),
            target_input_ids=cond['t5_input_ids'], target_attention_mask=cond['t5_attn_mask'],
            source_attention_mask=cond['source_mask'])
        loss = (value-(noise-clean)).square().mean()
    loss.backward()
    gradient = model.final_layer.linear.weight.grad
    assert torch.isfinite(loss) and gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    topology = None
    if args.topology_smoke:
        from core.models.anima.residual_unet import native_config, restore_topology
        from core.rewiring.spec import OPERATORS, build_spec
        regions = [dict(id='middle', stream='main', parent=None, start_block=2, end_block=26,
                        down_factor=[2, 2], **OPERATORS)]
        counts = []
        hooks = [block.register_forward_pre_hook(lambda module, args: counts.append(args[0].shape[2]*args[0].shape[3]))
                 for block in model.blocks]
        restore_topology(model, build_spec('anima', [dict(name='main', block_count=28)], regions, native_config(model)))
        try:
            with torch.no_grad(), torch.autocast(args.device, dtype=torch.bfloat16):
                student = probe(((clean+noise)*.5).to(torch.bfloat16), torch.tensor([.5], device=args.device),
                    cond['prompt_embeds'], padding_mask=clean.new_zeros(1, 1, args.side//8, args.side//8),
                    target_input_ids=cond['t5_input_ids'], target_attention_mask=cond['t5_attn_mask'],
                    source_attention_mask=cond['source_mask'])
            topology = dict(block_tokens=counts, target_mse=float((student-(noise-clean)).square().mean()),
                teacher_prediction_mse=float((student-value.detach()).square().mean()),
                note='Unfitted topology smoke; zero local corrections do not preserve the flat teacher')
        finally:
            for hook in hooks:
                hook.remove()
            restore_topology(model, None)
    return dict(heldout_flow=results, heldout_images=len(indices), validation_images=args.validation_count,
                test_images=len(indices)-args.validation_count, head_calibration=head_fit,
                folded_io=embedding, backward_loss=float(loss.detach()),
                head_gradient_norm=float(gradient.float().norm()),
                topology_smoke=topology,
                peak_allocated_bytes=torch.cuda.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-model', required=True)
    parser.add_argument('--target-source', required=True)
    parser.add_argument('--image-list', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--side', type=int, default=512)
    parser.add_argument('--fit-count', type=int, default=24)
    parser.add_argument('--validation-count', type=int, default=0)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--backbone-probe', action='store_true')
    parser.add_argument('--head-calibration', action='store_true', help='Fit a frozen-feature head delta on fit images only')
    parser.add_argument('--topology-smoke', action='store_true', help='Check existing 2/24/2 residual U-Net geometry after initialization')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), indent=2)); return
    if args.side < 128 or args.side % 16:
        raise ValueError('Image side must be a positive multiple of 16, at least 128')
    torch.set_num_threads(8)
    torch.manual_seed(731)
    records = json.loads(Path(args.image_list).read_text(encoding='utf-8-sig'))
    paths = approved_image_paths(records)
    if len(set(paths)) != len(paths) or not 1 <= args.fit_count < len(paths):
        raise ValueError('Need disjoint fit and held-out image records')
    if not 0 <= args.validation_count < len(paths)-args.fit_count:
        raise ValueError('Validation records must leave independent test images')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    geometry = TokenGeometry(16, 8, 2, 64, 16, 2048)
    cache = output/'paired_latents.pt'
    fingerprint = hashlib.sha256(json.dumps(dict(paths=paths, side=args.side,
        native=args.native_model, target=args.target_source), sort_keys=True).encode()).hexdigest()
    if cache.is_file():
        stored = torch.load(cache, map_location='cpu', weights_only=True)
        if stored['fingerprint'] != fingerprint:
            raise ValueError('Cached pair identity differs from this probe')
        source, target, encoders = stored['source'], stored['target'], stored['encoders']
    else:
        native, original_info = encode(args, paths, target=False)
        target, target_info = encode(args, paths, target=True)
        source = pack(native, 2)
        encoders = dict(source=original_info, target=target_info)
        torch.save(dict(source=source, target=target, encoders=encoders, fingerprint=fingerprint), cache)
    if source.shape != target.shape or source.shape[1] != 64:
        raise ValueError('Expected equal original-grid 64-dimensional token payloads')
    maps, scores = diagnostics(source, target, args.fit_count)
    torch.save({name:dict(weight=m.weight, bias=m.bias) for name,m in maps.items()}, output/'maps.pt')
    report = dict(scope='Experimental original-grid initialization; no production port or quality acceptance',
        geometry=asdict(geometry), original_tokens=(args.side//16)**2, target_tokens=(args.side//16)**2,
        old_swap_tokens=(args.side//32)**2, fit_images=args.fit_count, heldout_images=len(paths)-args.fit_count,
        side=args.side, encoders=encoders, latent=scores,
        similarity=dict(clean_gain=coordinate_for('similarity', maps['similarity']).gain,
            source_noise_gain_with_clockwarp=1.,
            note='Raw map covariance diagnostics exclude the explicit source-clock normalization'),
        target_pixels='RGB with opaque alpha for the RGBA target encoder')
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    if args.backbone_probe:
        report['backbone'] = backbone_probe(args, records, source, target, maps, geometry)
        (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
