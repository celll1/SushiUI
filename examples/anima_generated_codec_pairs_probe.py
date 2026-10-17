"""Opt-in calibrate codec pairs from disjoint original-Anima generations."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--base-pairs', type=Path, required=True)
    parser.add_argument('--base-images', type=Path, required=True)
    parser.add_argument('--additional-images', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if args.steps < 1:
        raise ValueError('Sampling steps must be positive')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from torch.nn import functional as F
    from core.attention import AttentionMode
    from core.experiments.vae_alignment import approved_image_paths
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompt
    from core.models.common.vae_source import resolve_vae_source
    from core.models.components.latent_adapter import NormalizedImageVAE
    from core.models.components.vae_registry import denormalize
    from examples.vae_swap_token_lift_probe import PROMPTS, generate

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    originals = json.loads(args.base_images.read_text(encoding='utf-8'))
    additions = json.loads(args.additional_images.read_text(encoding='utf-8'))
    approved_image_paths(originals+additions)
    if len(originals) != 48:
        raise ValueError('Original captions must retain the original 24/8/16 roles')
    for index, row in enumerate(originals):
        row['role'] = 'fit' if index < 24 else 'validation' if index < 32 else 'test'
    roles = ('fit', 'validation', 'test')
    records = [row for role in roles for row in originals+additions if row.get('role') == role]
    if len(records) != len(originals)+len(additions):
        raise ValueError('Each caption requires an explicit split')
    artists = [row['artist'].casefold() for row in records]
    if len(set(artists)) != len(artists):
        raise ValueError('Generated roles must use distinct artists')
    evaluation_prompts = {case['prompt'] for case in PROMPTS}
    evaluation_seeds = {case['seed'] for case in PROMPTS}
    for row in records:
        if row['caption'] in evaluation_prompts:
            raise ValueError('Evaluation prompts must not enter codec fitting')
        row['seed'] = int.from_bytes(hashlib.sha256(
            ('codec-calibration-20261017:'+row['path']).encode()).digest()[:4], 'little')
        if row['seed'] in evaluation_seeds:
            raise ValueError('Calibration seed collides with evaluation')
    base = torch.load(args.base_pairs, weights_only=True)
    provenance = base.get('provenance', {})
    identities = provenance.get('encoded_images', provenance.get('additions', []))
    identity = lambda row: (row['path'], row['artist'].casefold(), row['role'])
    if [identity(row) for row in identities] != [identity(row) for row in additions]:
        raise ValueError('Additional captions and cached artist roles must have identical ordering')
    counts = {role: sum(row['role'] == role for row in records) for role in roles}
    if base['split'] != counts or base['source'].shape != (len(records), 64, 32, 32):
        raise ValueError('Caption ordering and base cache split must agree')
    recipe = dict(original=args.original, base_fingerprint=base['fingerprint'], records=records,
                  steps=args.steps, side=512, cfg=3.5, shift=3., refiner='off', blocks='28 fine')
    fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output/'recipe.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != recipe:
        raise ValueError('Output contains another source-generation recipe')
    manifest.write_text(json.dumps(recipe, indent=2), encoding='utf-8')
    components = load_anima_components(args.original, dit_dtype=torch.float32,
        te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model = components.pop('transformer').eval().requires_grad_(False)
    if (len(model.blocks) != 28 or model.model_channels != 2048
            or getattr(model, 'vae_latent_bridge', None) is not None
            or getattr(model, 'latent_detail_refiner', None) is not None):
        raise ValueError('Only unchanged original base weights are allowed')
    encoder = components.pop('text_encoder').cuda().eval().requires_grad_(False)
    with torch.no_grad():
        contexts = [encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            row['caption'], device='cuda', dtype=torch.bfloat16) for row in records]
        uncond = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            '', device='cuda', dtype=torch.bfloat16)
    encoder.cpu()
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    model.cuda()
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    sources, timing = [], []
    start = time.perf_counter()
    for index, (row, context) in enumerate(zip(records, contexts)):
        path = args.output/f'source_{index:03d}.pt'
        if path.exists():
            item = torch.load(path, weights_only=True)
            if item['fingerprint'] != fingerprint or item['index'] != index:
                raise ValueError('Source generation belongs to another recipe')
        else:
            noise = torch.randn(1, 16, 1, 64, 64,
                                generator=torch.Generator().manual_seed(row['seed']))
            value, stats = generate(model, noise, context, uncond, args, f'source {index+1}/{len(records)}')
            if stats['block_tokens'] != [1024]*28 or value.shape != noise.shape:
                raise ValueError('Original Anima grid changed during calibration')
            item = dict(fingerprint=fingerprint, index=index, source=value, timing=stats)
            torch.save(item, path)
        sources.append(F.pixel_unshuffle(item['source'][:, :, 0], 2))
        timing.append(item['timing'])
        print('SOURCE COMPLETE', index+1, '/', len(records), 'seconds', time.perf_counter()-start, flush=True)
    model.cpu()
    del model, contexts, uncond
    gc.collect()
    torch.cuda.empty_cache()
    source_vae = components.pop('vae').cuda().eval().requires_grad_(False)
    pixels = []
    with torch.no_grad():
        for index, item in enumerate(sources):
            native = F.pixel_shuffle(item.cuda(), 2).unsqueeze(2)
            pixels.append(source_vae.decode(denormalize(native, source_vae)).sample[:, :, 0].clamp(-1, 1).cpu())
            if (index+1) % 8 == 0:
                print('SOURCE DECODE', index+1, flush=True)
    source_vae.cpu()
    del source_vae, components
    gc.collect()
    torch.cuda.empty_cache()
    declaration = base['declaration']
    resolved = resolve_vae_source(declaration['source'], arch='anima', download=False)
    codec = NormalizedImageVAE(resolved.load_module(torch_dtype=torch.float32), declaration).cuda().eval().requires_grad_(False)
    targets = []
    with torch.no_grad():
        for index, item in enumerate(pixels):
            encoded = codec.encode(item.cuda()).latent_dist.mode().cpu()
            if item.shape != (1, 3, 512, 512) or encoded.shape != sources[index].shape:
                raise ValueError('Generated codec labels must cover the same physical512px canvas')
            targets.append(encoded)
            if (index+1) % 8 == 0:
                print('TARGET ENCODE', index+1, flush=True)
    incoming = dict(source=torch.cat(sources), target=torch.cat(targets), pixels=torch.cat(pixels))
    common = dict(declaration=declaration, generated_source=base['generated_source'],
        generated_target=base['generated_target'], generated_pixels=base['generated_pixels'],
        augmented_source=incoming['source'][:0], augmented_target=incoming['target'][:0])
    provenance = dict(recipe=recipe, timing=timing, seconds=time.perf_counter()-start,
        labels='targetE(sourceD(original Anima generation)); calibration labels only',
        acceptance_prompts_excluded=True, original_weights_unchanged=True)
    generated = dict(**incoming, **common, split=counts, fingerprint=fingerprint, provenance=provenance)
    torch.save(generated, args.output/'generated_pairs.pt')
    mixed = {key: [] for key in incoming}
    offset = 0
    for role in roles:
        stop = offset+counts[role]
        for key in mixed:
            mixed[key].extend((base[key][offset:stop], incoming[key][offset:stop]))
        offset = stop
    mixed = {key: torch.cat(value) for key, value in mixed.items()}
    mixed.update(common, split={role: 2*count for role, count in counts.items()},
        fingerprint=hashlib.sha256((fingerprint+base['fingerprint']).encode()).hexdigest(), provenance=provenance)
    torch.save(mixed, args.output/'mixed_pairs.pt')
    report = dict(fingerprint=fingerprint, counts=counts, seconds=time.perf_counter()-start,
        source='Original16ch/8x packed to64ch/16x; N1024,D2048,28 fine blocks at512px',
        target='Qwen2.1 native64ch/16x, identical physical512px crop',
        scope='Disjoint initialization calibration only; no production swap/U-Net/training-sample acceptance')
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FINISHED', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
