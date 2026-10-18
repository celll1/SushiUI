"""CPU-only audit of run image geometry and the real pre-VAE encode boundary."""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import random
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch


class PrimitiveCacheReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Executable cache object refused: {module}.{name}")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("Persistent cache objects refused")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--headers-per-dataset', type=int, default=64)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
    import numpy as np
    from PIL import Image
    import requests
    import torch
    torch.set_num_threads(2)
    torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
    torch.cuda._lazy_init = lambda *a, **k: None
    torch._C._cuda_init = lambda *a, **k: None
    from safetensors import safe_open
    from core.training.base_trainer import BaseTrainer
    from core.training.bucketing import BucketManager
    from core.training.image_preprocessing import flatten_to_rgb
    from core.training.ops.anima_ops import vae_encode
    from core.models.components.latent_adapter import NormalizedImageVAE, _Config
    session = requests.Session()
    session.trust_env = False
    params = json.loads((args.output/'params.json').read_text(encoding='utf-8'))
    manager = BucketManager(params['base_resolutions'], divisibility=32,
                            strategy=params['bucket_strategy'],
                            multi_resolution_mode=params['multi_resolution_mode'])
    by_dataset, by_path, headers, bucket_counts = [], {}, [], Counter()
    selection = json.loads(args.selection.read_text(encoding='utf-8'))['cases']
    selected_paths = {case['path'] for case in selection}
    wh_buckets, non_upscaling = {}, {}
    available = {b for buckets in manager.bucket_lists.values() for b in buckets}
    for cache_path in sorted((args.run_dir/'.dataset_cache').glob('*.pkl')):
        with cache_path.open('rb') as stream:
            cache = PrimitiveCacheReader(stream).load()
        items = cache['items']
        ratios, targets, extremes = [], Counter(), []
        alternative_counts = Counter()
        for item in items:
            w, h = item['width'], item['height']
            if not w or not h or min(w, h) <= 0:
                raise ValueError(f"Missing source geometry: {item['image_path']}")
            if (w, h) not in wh_buckets:
                b = manager.select_bucket(w, h)
                wh_buckets[w, h] = b.width, b.height
            tw, th = wh_buckets[w, h]
            sx, sy = tw/w, th/h
            ratios.append((max(sx, sy), max(sx/sy, sy/sx)))
            if max(sx, sy) > 1.000001:
                if (w, h) not in non_upscaling:
                    non_upscaling[w, h] = [max((b.width/w)/(b.height/h),
                                               (b.height/h)/(b.width/w))
                        for b in available if b.width <= w and b.height <= h]
                fitting = non_upscaling[w, h]
                alternative_counts['upscaled_with_non_upscaling_bucket_available'] += bool(fitting)
                alternative_counts['upscaled_with_non_upscaling_bucket_within_5pct_aspect'] += any(d <= 1.05 for d in fitting)
            extremes.append({'path': item['image_path'], 'metadata_size': [w, h],
                             'bucket': [tw, th], 'max_axis_scale': max(sx, sy),
                             'aspect_stretch': max(sx/sy, sy/sx)})
            targets[f'{tw}x{th}'] += 1
            by_path.setdefault(item['image_path'], []).append({
                'dataset_id': cache['dataset_id'], 'metadata_size': [w, h], 'bucket': [tw, th]})
        values = np.asarray(ratios)
        by_dataset.append({
            'dataset_id': cache['dataset_id'], 'cache': str(cache_path),
            'cache_created_at': cache['created_at'], 'items': len(items),
            'any_axis_upscaled': int((values[:, 0] > 1.000001).sum()),
            'upscaled_over_1_25': int((values[:, 0] > 1.25).sum()),
            'upscaled_over_2': int((values[:, 0] > 2).sum()),
            'max_axis_scale_percentiles': dict(zip(['p50', 'p95', 'p99', 'max'],
                np.percentile(values[:, 0], [50, 95, 99, 100]).tolist())),
            'aspect_distortion_over_2pct': int((values[:, 1] > 1.02).sum()),
            'aspect_distortion_over_5pct': int((values[:, 1] > 1.05).sum()),
            'aspect_distortion_over_10pct': int((values[:, 1] > 1.10).sum()),
            'aspect_distortion_percent_percentiles': dict(zip(['p50', 'p95', 'p99', 'max'],
                ((np.percentile(values[:, 1], [50, 95, 99, 100])-1)*100).tolist())),
            'alternative_buckets': alternative_counts,
            'largest_upscales': sorted(extremes, key=lambda row: row['max_axis_scale'], reverse=True)[:5],
            'largest_aspect_stretches': sorted(extremes, key=lambda row: row['aspect_stretch'], reverse=True)[:5],
            'buckets': targets})
        bucket_counts.update(targets)
        sampled = random.Random(184+cache['dataset_id']).sample(items,
                      min(len(items), args.headers_per_dataset))
        sampled += [item for item in items if item['image_path'] in selected_paths]
        for item in {item['image_path']: item for item in sampled}.values():
            row = {'path': item['image_path'], 'dataset_id': cache['dataset_id'],
                   'metadata_size': [item['width'], item['height']]}
            try:
                with Image.open(item['image_path']) as source:
                    row['actual_size'] = list(source.size)
                    row['exif_orientation'] = source.getexif().get(274)
                    b = manager.select_bucket(*source.size)
                row['metadata_bucket'] = list(wh_buckets[item['width'], item['height']])
                row['actual_size_bucket'] = [b.width, b.height]
            except (OSError, ValueError) as exc:
                row['error'] = str(exc)
            headers.append(row)
        print(f"dataset {cache['dataset_id']}: {len(items)} metadata records; {len(sampled)} header probes", flush=True)
    extreme_headers = []
    for dataset in by_dataset:
        for example in dataset['largest_upscales'][:2]+dataset['largest_aspect_stretches'][:1]:
            row = dict(example, dataset_id=dataset['dataset_id'])
            try:
                with Image.open(row['path']) as source:
                    row['actual_size'] = list(source.size)
            except OSError as exc:
                row['error'] = str(exc)
            extreme_headers.append(row)
    (args.output/'extreme_header_checks.json').write_text(
        json.dumps(extreme_headers, indent=2, ensure_ascii=False), encoding='utf-8')
    log_buckets = Counter({f'{w}x{h}': int(n) for w, h, n in re.findall(
        r'^  (\d+)x(\d+): (\d+) images', args.log.read_text(encoding='utf-8'), re.M)})
    if bucket_counts != log_buckets:
        raise AssertionError(f"Snapshot does not reproduce live log buckets: {bucket_counts-log_buckets}; {log_buckets-bucket_counts}")
    with safe_open(str(args.checkpoint), framework='pt', device='cpu') as artifact:
        metadata = artifact.metadata()
    declaration = json.loads(metadata['component.vae.alignment'])
    config = json.loads(metadata['component.vae.config'])

    class CaptureCodec(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_parameter('anchor', torch.nn.Parameter(torch.zeros(())))
            self.config = _Config(config)
            self.inputs = []

        def encode(self, value):
            self.inputs.append(value.detach().clone())
            raw = torch.zeros(value.shape[0], 64, 1, value.shape[-2]//16,
                              value.shape[-1]//16)
            return SimpleNamespace(latent_dist=SimpleNamespace(
                sample=lambda **kwargs: raw, mode=lambda: raw))

        def decode(self, value, return_dict=True):
            raise AssertionError('CPU boundary probe never decodes')

    codec = CaptureCodec()
    vae = NormalizedImageVAE(codec, declaration)
    trainer = SimpleNamespace(is_qwen_image_21=False, is_ming_image_01=False,
        is_minit2i=False, is_sensenova=False, vae=vae, vae_dtype=torch.float32,
        training_dtype=torch.float32, device='cpu', _latent_encoding_mode='swap_onthefly',
        arch=SimpleNamespace(vae_encode=lambda owner, value, **kwargs: vae_encode(owner, value, **kwargs)))
    pixel_results = []
    original_resize = Image.Image.resize
    for case in selection:
        source_path = case['path']
        assignment = by_path[source_path][0]
        tw, th = assignment['bucket']
        events = []

        def traced_resize(image, size, resample=None, box=None, reducing_gap=None):
            events.append({'from': list(image.size), 'to': list(size), 'filter': int(resample)})
            return original_resize(image, size, resample, box, reducing_gap)

        with Image.open(source_path) as source:
            actual_size = list(source.size)
            reference = flatten_to_rgb(source).resize((tw, th), Image.Resampling.LANCZOS)
            expected = torch.from_numpy(np.asarray(reference).astype(np.float32)/255)
            expected = ((expected-0.5)*2).permute(2, 0, 1)[None]
            codec.inputs.clear()
            with patch.object(Image.Image, 'resize', traced_resize):
                latent = BaseTrainer.encode_image(trainer, source, target_width=tw,
                          target_height=th, bucket_strategy=params['bucket_strategy'])
        seen = codec.inputs[0]
        error = float((seen[:, :3, 0]-expected).abs().max())
        assert error == 0 and len(events) == 1 and len(codec.inputs) == 1
        assert tuple(latent.shape) == (1, 64, th//16, tw//16)
        reference.save(args.output/f"{case['label']}_training_pixels.png")
        pixel_results.append({'label': case['label'], **assignment,
            'actual_size': actual_size, 'resize_calls': events,
            'raw_vae_input_shape': list(seen.shape), 'latent_shape': list(latent.shape),
            'pixel_max_abs_error_vs_one_pass_lanczos': error,
            'alpha_max_abs_error_vs_opaque': float((seen[:, 3]-1).abs().max())})
    assert not torch.cuda.is_initialized()
    good = [row for row in headers if 'actual_size' in row]
    report = {
        'run_id': 184, 'settings': {k: params[k] for k in ('base_resolutions',
            'bucket_strategy', 'multi_resolution_mode', 'crop_augment_enable',
            'latent_encoding_mode', 'res_curriculum_enable')},
        'all_cached_items': sum(row['items'] for row in by_dataset),
        'live_log_bucket_distribution_exact_match': True,
        'datasets': by_dataset, 'header_probe': {
            'records': len(headers), 'readable': len(good),
            'metadata_mismatch': sum(row['actual_size'] != row['metadata_size'] for row in good),
            'bucket_mismatch': sum(row['actual_size_bucket'] != row['metadata_bucket'] for row in good),
            'nontrivial_exif_orientation': sum(row['exif_orientation'] not in (None, 1) for row in good),
            'rows': headers},
        'duplicate_path_bucket_conflicts': {path: assignments for path, assignments in by_path.items()
            if len({tuple(row['bucket']) for row in assignments}) > 1},
        'pixel_boundary_probes': pixel_results,
        'limitations': 'Pixel boundary and native latent shape only; fake codec, no VAE CNN or DiT evaluation; counts are per cached item, not concept-multiplied updates.',
        'cuda_initialized': torch.cuda.is_initialized()}
    (args.output/'resize_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    response = session.get('http://127.0.0.1:8000/api/v1/training/runs/184', timeout=30)
    response.raise_for_status()
    (args.output/'training_after.json').write_text(json.dumps(response.json(), indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('all_cached_items', 'live_log_bucket_distribution_exact_match',
                                          'pixel_boundary_probes', 'cuda_initialized')}, indent=2))
    print('headers:', {k: v for k, v in report['header_probe'].items() if k != 'rows'})


if __name__ == '__main__':
    main()
