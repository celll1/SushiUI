"""Matched real-weight generation timing in one explicitly reserved GPU window."""
import argparse
from collections import Counter
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import random
import statistics
import struct
import subprocess
import sys
import time
from urllib.request import urlopen
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.probe_fixed_condition_kv import owner_idle
from tools.anima_profile_spans import Spans, instrument_anima


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def header(path):
    with path.open('rb') as handle:
        return json.loads(handle.read(struct.unpack('<Q', handle.read(8))[0]))


def stats(values):
    return dict(samples=values, median=statistics.median(values), minimum=min(values),
                maximum=max(values), mean=statistics.mean(values),
                stdev=statistics.stdev(values) if len(values) > 1 else 0.)


def telemetry():
    try:
        value = subprocess.check_output(['nvidia-smi', '--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw',
                                         '--format=csv,noheader,nounits'], text=True, timeout=8).strip()
        return dict(zip(('sm_mhz', 'memory_mhz', 'temperature_c', 'power_w'), value.split(', ')))
    except (OSError, subprocess.SubprocessError) as error:
        return {'unavailable': type(error).__name__}


def generation_dependencies():
    from api.param_defaults import image_defaults_for_arch
    from core.pipeline import DiffusionPipelineManager
    from core.inference.generation_timing import generation_timer
    from core.attention.observed import begin_generation, observed_backends
    from core.rewiring.spec import validate_spec
    return image_defaults_for_arch, DiffusionPipelineManager, generation_timer, begin_generation, observed_backends, validate_spec


def companion_options(base):
    from core.models.anima.anima_loader import discover_anima_components, inspect_anima_component_candidate
    companions = discover_anima_components(str(base))
    options = {}
    for slot, argument in (('text_encoder', 'text_encoder_path'), ('vae', 'vae_path')):
        source = companions.get(slot)
        if not source or not inspect_anima_component_candidate(source, slot)['compatible']:
            raise ValueError('Validated native companion required: ' + slot)
        options[argument] = source
    return options


def run(args, torch):
    import numpy as np
    image_defaults_for_arch, DiffusionPipelineManager, generation_timer, begin_generation, observed_backends, validate_spec = generation_dependencies()

    owner = DiffusionPipelineManager()
    owner.device = 'cuda'
    companion = args.companion
    if companion is None:
        if args.model == 'run185':
            with urlopen(args.api_base.rstrip('/') + '/training/runs/185/params', timeout=30) as response:
                companion = Path(json.load(response)['base_model_path'])
        else:
            companion = args.checkpoint
    options = companion_options(companion)
    started = time.perf_counter()
    owner.load_model('safetensors', str(args.checkpoint), **options)
    load_seconds = time.perf_counter() - started
    assert owner.current_model_info['type'] == 'anima'
    model = owner.anima_components['transformer']
    source_dtypes = dict(Counter(str(p.dtype) for p in model.parameters()))
    model.to(dtype=torch.bfloat16)
    vae = owner.anima_components['vae']
    actual_spec = getattr(model, '_residual_unet_spec', None)
    saved = header(args.checkpoint).get('__metadata__', {})
    if args.model == 'run185':
        expected = json.loads(saved['sushi.rewire.spec'])
        assert actual_spec == validate_spec(expected), 'Loaded topology differs from saved source'
        assert expected['regions'][0]['start_block'] == 6 and expected['regions'][0]['end_block'] == 22
        assert expected['multiscale_regions'] == [{'region': 'middle', 'width': 256}]
        assert expected['detail_skip'] == 'adaptive_parent_v1'
        assert not any(k in expected for k in ('parent_grid', 'preserve_output'))
    else:
        assert actual_spec is None, 'Native reference must have no U-Net topology'

    base = dict(image_defaults_for_arch('anima'),
                prompt='a red fox sitting beside a blue ceramic vase, daylight, detailed illustration',
                negative_prompt='blurry, low quality', seed=713, steps=16, cfg_scale=3., sampler='euler',
                keep_models_hot=True, cross_attention_kv_cache_max_mb=512, use_torch_compile=False,
                preview_interval=0, loop_decode='full', attention_type='flash')
    receipt = dict(model=args.model, round=args.round, checkpoint=args.checkpoint.name,
                   checkpoint_header_sha256=hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest(),
                   topology=actual_spec, load_seconds=load_seconds,
                   companion_files={key:Path(value).name for key,value in options.items()},
                   source_parameter_dtypes=source_dtypes,
                   gpu=torch.cuda.get_device_name(), parameter_dtypes=dict(Counter(str(p.dtype) for p in model.parameters())),
                   torch_version=torch.__version__, records=[], diagnostics=[], experiments=[], complete=False)
    write(args.output / 'receipt.json', receipt)
    reference = {}
    sequence = 0

    def generate(size, enabled, *, steps=16, backend='flash', spans=None, profiler=False, label='timed'):
        nonlocal sequence
        owner_idle(args.api_base)
        random.seed(713)
        np.random.seed(713)
        torch.manual_seed(713)
        params = dict(base, width=size, height=size, steps=steps, attention_type=backend,
                      cross_attention_kv_cache=enabled)
        captured = []
        original_decode = vae.decode
        def decode(*a, **kw):
            captured.append(a[0].detach().clone())
            return original_decode(*a, **kw)
        begin_generation(time.time_ns())
        generation_timer.reset()
        torch.cuda.synchronize()
        patches = instrument_anima(model, spans) if spans is not None else nullcontext()
        trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                       record_shapes=True, profile_memory=True) if profiler else nullcontext(None)
        with patches, patch.object(vae, 'decode', decode), trace as profile:
            started = time.perf_counter()
            image, seed, _ = owner.generate_txt2img(params)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
        assert captured, 'No predecode latent captured'
        latent = captured[-1].float().cpu()
        assert torch.isfinite(latent).all()
        image_hash = hashlib.sha256(image.tobytes()).hexdigest()
        key = (size, steps, backend)
        before = reference.setdefault(key, (latent, image_hash))
        difference = latent - before[0]
        max_error = difference.abs().max().item()
        relative_l2 = difference.norm().item() / max(before[0].norm().item(), 1e-12)
        row = dict(label=label, size=size, steps=steps, backend_requested=backend, cache_enabled=enabled,
                   seconds=elapsed, phases=generation_timer.phases_dict(), peaks=generation_timer.peak_vram_dict(),
                   cache=params.get('cross_attention_kv_cache_actual'), observed_backends=observed_backends(),
                   latent_shape=list(latent.shape), image_sha256=image_hash, max_abs_error=max_error,
                   relative_l2=relative_l2, pixels_identical=image_hash == before[1], telemetry=telemetry())
        flash = reference.get((size, steps, 'flash'))
        if backend != 'flash' and flash is not None:
            delta = latent - flash[0]
            row['flash_reference_max_abs_error'] = delta.abs().max().item()
            row['flash_reference_relative_l2'] = delta.norm().item() / max(flash[0].norm().item(), 1e-12)
        if label != 'channels_last':
            torch.testing.assert_close(latent, before[0], atol=0, rtol=0)
            assert row['pixels_identical'], 'Instrumentation/cache changed pixels'
        if enabled:
            assert row['cache']['applied'] and row['cache']['retained_bytes'] == 0
        if backend == 'flash':
            assert 'flash' in row['observed_backends'], 'Requested FA2 was not observed'
        if label != 'warmup':
            name = f'{sequence:03d}-{label}-{size}-{backend}-kv{int(enabled)}.png'
            image.save(args.output / name)
            row['image'] = name
        if spans is not None:
            row['spans'] = spans.summary()
        if profile is not None:
            path = args.output / f'trace-{size}-kv{int(enabled)}.json'
            profile.export_chrome_trace(str(path))
            rows = []
            for event in profile.key_averages():
                rows.append(dict(name=event.key, calls=event.count,
                                 cpu_self_us=event.self_cpu_time_total,
                                 cuda_self_us=getattr(event, 'self_device_time_total', 0)))
            row['profiler_top_ops'] = sorted(rows, key=lambda x: x['cuda_self_us'], reverse=True)[:50]
            row['trace'] = path.name
        sequence += 1
        return row

    try:
        for size in (512, 1024, 1536):
            for _ in range(2):
                generate(size, False, label='warmup')
            order = (False, True, True, False, False, True)
            if args.round == 1:
                order = tuple(reversed(order))
            for enabled in order:
                print('TIMED', args.model, args.round, size, enabled, flush=True)
                receipt['records'].append(generate(size, enabled))
                write(args.output / 'receipt.json', receipt)
        if args.diagnostics:
            for size in (512, 1024, 1536):
                baseline = generate(size, True, steps=4, label='diagnostic-reference')
                spans = Spans(torch, cuda=True, annotations=size == 1024)
                diagnostic = generate(size, True, steps=4, spans=spans, profiler=size == 1024, label='diagnostic')
                diagnostic['uninstrumented_seconds'] = baseline['seconds']
                diagnostic['instrumentation_overhead_percent'] = (diagnostic['seconds'] / baseline['seconds'] - 1) * 100
                receipt['diagnostics'].append(diagnostic)
                write(args.output / 'receipt.json', receipt)
            for enabled in (False, True, True, False):
                receipt['experiments'].append(generate(1024, enabled, backend='native', label='native-sdpa'))
            if args.model == 'run185':
                cnn = model.rewiring_multiscale
                torch.nn.utils.convert_conv2d_weight_memory_format(cnn, torch.channels_last)
                for _ in range(2):
                    generate(1024, True, label='channels_last')
                for _ in range(4):
                    receipt['experiments'].append(generate(1024, True, label='channels_last'))
                torch.nn.utils.convert_conv2d_weight_memory_format(cnn, torch.contiguous_format)
                receipt['experiments'].append(generate(1024, True, label='restored-contiguous'))
        receipt['summary'] = {f'{size}-kv{int(enabled)}': stats([row['seconds'] for row in receipt['records']
                               if row['size'] == size and row['cache_enabled'] == enabled])
                               for size in (512, 1024, 1536) for enabled in (False, True)}
        receipt['complete'] = True
        write(args.output / 'receipt.json', receipt)
    finally:
        owner.release_gpu_memory('run185 matched generation profile complete')
        del owner, model, vae
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--companion', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=('native', 'run185'), required=True)
    parser.add_argument('--round', type=int, choices=(0, 1), required=True)
    parser.add_argument('--diagnostics', action='store_true')
    parser.add_argument('--allow-gpu', action='store_true')
    parser.add_argument('--api-base', default='http://127.0.0.1:8000/api/v1')
    args = parser.parse_args()
    if not args.allow_gpu or not args.checkpoint.is_file():
        parser.error('Explicit coordinated GPU permission and an existing checkpoint are required')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Fresh output directory required; preserve previous attempts')
    owner_idle(args.api_base)
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / 'backend'))
    import torch
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    run(args, torch)


if __name__ == '__main__':
    main()
