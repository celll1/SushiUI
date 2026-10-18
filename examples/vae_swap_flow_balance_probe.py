"""Opt-in extend a disjoint codec calibration cache with approved scenery images."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--base-cache', type=Path, required=True)
    parser.add_argument('--base-images', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--side', type=int, default=512)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if args.side < 32 or args.side % 32:
        raise ValueError('Codec calibration size must be a positive multiple of 32')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import numpy as np
    import torch
    from torch.nn import functional as F
    from PIL import Image, ImageOps
    from core.experiments.vae_alignment import approved_image_paths
    from core.models.anima.anima_loader import discover_anima_components, load_qwen_image_vae
    from core.models.components.vae_registry import normalize, denormalize
    from core.models.components.latent_adapter import NormalizedImageVAE
    from core.models.common.vae_source import resolve_vae_source
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = json.loads(args.images.read_text(encoding='utf-8'))
    if any(row['role'] not in ('fit', 'validation', 'test') for row in records):
        raise ValueError('Every additional image needs an explicit split role')
    if len({row['artist'].casefold() for row in records}) != len(records):
        raise ValueError('Scenery roles must use distinct artists')
    originals = json.loads(args.base_images.read_text(encoding='utf-8'))
    original_artists = {row['artist'].casefold() for row in originals}
    if (len(originals) != 48 or len(original_artists) != 48
            or original_artists & {row['artist'].casefold() for row in records}):
        raise ValueError('New scenery must not share the original split artists')
    base = torch.load(args.base_cache, weights_only=True)
    if base['source'].shape != (48, 64, 32, 32):
        raise ValueError('Base cache must retain its original 24/8/16 split')
    copy_base = args.side == 512
    base_roles = dict(fit=slice(0, 24), validation=slice(24, 32), test=slice(32, 48))
    if not copy_base:
        for role, selection in base_roles.items():
            for row in originals[selection]:
                row['role'] = role
        records = originals+records
    paths = approved_image_paths(records)
    codec = load_qwen_image_vae(discover_anima_components(args.original)['vae'],
        dtype=torch.float32).cuda().eval().requires_grad_(False)
    sources, pixels, identities = [], [], []
    with torch.no_grad():
        for i, (record, path) in enumerate(zip(records, paths)):
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert('RGB')
                original_size = image.size
                image = ImageOps.fit(image, (args.side, args.side),
                                    method=Image.Resampling.LANCZOS)
                value = torch.from_numpy(np.array(image).copy()).permute(2, 0, 1)[None].cuda().float()/127.5-1
            native = codec.encode(value.unsqueeze(2)).latent_dist.mode()
            normalized = normalize(native, codec)
            if normalized.shape != (1, 16, 1, args.side//8, args.side//8):
                raise ValueError('Source codec does not expose the original Anima 16ch/8x grid')
            sources.append(F.pixel_unshuffle(normalized[:, :, 0], 2).cpu())
            pixels.append(codec.decode(denormalize(normalized, codec)).sample[:, :, 0].clamp(-1, 1).cpu())
            identities.append(dict(path=path, role=record['role'], artist=record['artist'],
                original_size=list(original_size), image_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()))
            if (i+1) % 8 == 0:
                print('SCENERY SOURCE', i+1, '/', len(records), flush=True)
    codec.cpu()
    del codec
    gc.collect()
    torch.cuda.empty_cache()
    declaration = base['declaration']
    resolved = resolve_vae_source(declaration['source'], arch='anima', download=False)
    codec = NormalizedImageVAE(resolved.load_module(torch_dtype=torch.float32), declaration).cuda().eval().requires_grad_(False)
    targets = []
    with torch.no_grad():
        for i, value in enumerate(pixels):
            encoded = codec.encode(value.cuda()).latent_dist.mode().cpu()
            if value.shape != (1, 3, args.side, args.side) or encoded.shape != sources[i].shape:
                raise ValueError('Both codec labels must cover the same physical canvas')
            targets.append(encoded)
            if (i+1) % 8 == 0:
                print('SCENERY TARGET', i+1, '/', len(records), flush=True)
    codec.cpu()
    incoming = dict(source=torch.cat(sources), target=torch.cat(targets), pixels=torch.cat(pixels))
    result = {key: [] for key in incoming}
    counts = {}
    for role, selection in base_roles.items():
        chosen = [i for i, record in enumerate(records) if record['role'] == role]
        if not chosen:
            raise ValueError('Scenery must add data to each split')
        counts[role] = (selection.stop-selection.start if copy_base else 0)+len(chosen)
        for key in result:
            if copy_base:
                result[key].append(base[key][selection])
            result[key].append(incoming[key][chosen])
    result = {key: torch.cat(value) for key, value in result.items()}
    geometry = '' if copy_base else f':physical_side={args.side}'
    fingerprint = hashlib.sha256((base['fingerprint']+geometry+json.dumps(identities, sort_keys=True)).encode()).hexdigest()
    result.update(split=counts, augmented_source=result['source'][:0], augmented_target=result['target'][:0],
        declaration=declaration, fingerprint=fingerprint, generated_source=base['generated_source'],
        generated_target=base['generated_target'], generated_pixels=base['generated_pixels'],
        pixel_resolution=args.side,
        provenance=dict(base_cache=str(args.base_cache), base_images=str(args.base_images),
            base_fingerprint=base['fingerprint'], encoded_images=identities, copied_base_pairs=copy_base,
            target='targetE(sourceD(sourceE(image))); teacher pixels are calibration labels only'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, args.output)
    print('FINISHED', json.dumps(dict(split=counts, fingerprint=fingerprint, output=str(args.output))), flush=True)


if __name__ == '__main__':
    main()
