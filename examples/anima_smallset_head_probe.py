"""Opt-in private eight-image native64 head diagnosis; never changes a run."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'backend')]
from examples.anima_smallset_head_support import (
    read, save, checksum, schedule, validate_selection, phase_rows, apply_coefficients, error_metrics,
)

SOURCE_SHA = 'bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e'
INVENTORY = 'smallset-native64-head-20261021'
SEEDS = (611809507, 918273645)
SIGMAS = (0., .0625, .125, .25, .5, .75, .95)
CAL_SIGMAS = (.025, .0625, .125, .25, .5, .75, .95, 1.)


def api(path):
    with urlopen('http://127.0.0.1:8000/api/v1/' + path, timeout=30) as stream:
        return json.load(stream)


def guard():
    assert not api('training/active')['is_running']
    status = api('training/runs/184/status')
    assert status['status'] == 'stopped' and status['current_step'] == 153785
    assert api('generation/status')['status'] == 'idle'
    free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
        '--format=csv,noheader,nounits'], text=True).strip().splitlines()[0])
    assert free >= 30720, 'Defer private GPU work; another job must not be stopped'


def refresh():
    subprocess.run([sys.executable, str(ROOT / 'tools/probe_inventory.py'),
                    'refresh', '--id', INVENTORY], cwd=ROOT, check=True)


def setup():
    import torch
    assert Path(sys.prefix).resolve() == (ROOT / 'venv').resolve()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(817263)
    os.environ['HF_HUB_OFFLINE'] = '1'


def assert_native(model, arm):
    assert model.model_channels == 2048 and len(model.blocks) == 28
    assert getattr(model, 'latent_detail_refiner', None) is None
    if arm == 'swap':
        pair = model.vae_latent_bridge
        assert model.in_channels == model.out_channels == 64
        assert model.final_layer.linear.weight.shape == (256, 2048)
        assert pair.declaration['channel_io'] == 'target_channels_v1'
        assert pair.declaration['output_prediction'] == 'sample_v1'
        assert not hasattr(pair, 'output_noise') and not hasattr(pair, 'output')
        assert hasattr(model, 'token_lift_io')
        assert not model._residual_unet_spec['regions']
    else:
        assert model.in_channels == model.out_channels == 16
        assert getattr(model, 'vae_latent_bridge', None) is None


def metadata(model, arm):
    from core.models.anima.residual_unet import native_config, model_topology_metadata
    from core.models.components.spatial_swap import artifact_metadata
    return dict(transformer_config=json.dumps(native_config(model)),
        **model_topology_metadata(model), **artifact_metadata(model),
        source_sha256=SOURCE_SHA, experiment='eight-image private head diagnosis',
        model_profile=arm, frozen_conditioner='true')


def load_model(here, arm):
    import torch
    from core.models.anima.anima_loader import load_anima_dit
    config = read(here / 'params.json')
    path = config['base_model_path'] if arm == 'original' else str(here / 'swap_initial.safetensors')
    model = load_anima_dit(path, dtype=torch.float32).eval()
    assert_native(model, arm)
    return model


def load_vae(here, arm):
    import torch
    config = read(here / 'params.json')
    if arm == 'original':
        from core.models.anima.anima_loader import load_anima_components
        components = load_anima_components(config['base_model_path'], companion_path=config['base_model_path'],
            dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
        vae = components['vae']
        del components
        return vae.float().eval().requires_grad_(False)
    from core.models.common.vae_source import resolve_vae_source
    from core.models.components.spatial_swap import restored_image_codec
    resolved = resolve_vae_source(config['vae_swap_source'], arch='anima', download=False)
    vae = resolved.load_module(torch_dtype=torch.float32)
    vae, _ = restored_image_codec(vae, resolved, read(here / 'preparation.json')['alignment'])
    return vae.float().eval().requires_grad_(False)


def prepare(here):
    import torch
    from PIL import Image
    from safetensors.torch import save_file
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.common.module_identity import module_fingerprint
    from core.training.base_trainer import BaseTrainer
    from core.training.ops import anima_ops
    from examples.anima_fresh_swap_overfit_support import prepare as prepare_swap
    selection, config = read(here / 'selection.json'), read(here / 'params.json')
    validate_selection(selection)
    assert not (here / 'cache.pt').exists()
    assert checksum(config['base_model_path']) == SOURCE_SHA
    rows = selection['train'] + selection['unseen']
    for row in rows:
        assert checksum(row['path']) == row['source_sha256']
    components = load_anima_components(config['base_model_path'], companion_path=config['base_model_path'],
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    encoder = components['text_encoder'].cpu().eval().requires_grad_(False)
    encoder_hash = module_fingerprint(encoder)
    encoder.cuda()
    with torch.no_grad():
        contexts = [ops.encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
                    row['caption'], device='cuda', dtype=torch.bfloat16) for row in rows]
        uncond = ops.encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
                    '', device='cuda', dtype=torch.bfloat16)
    encoder.cpu()
    assert module_fingerprint(encoder) == encoder_hash
    cache = dict(contexts=[{k: v.cpu() for k, v in c.items()} for c in contexts],
        uncond={k: v.cpu() for k, v in uncond.items()}, encoder_sha256=encoder_hash, latents={})
    receipt = dict(source_sha256=SOURCE_SHA, codec_hashes={}, reference_hashes={}, complete=False,
        encoder_sha256=encoder_hash, preprocessing='Single aspect-preserving Lanczos pad; no upscaling',
        posterior='Per-image fixed seed611809508+index; fixed BF16 training latent')
    for arm in ('original', 'swap'):
        if arm == 'swap':
            receipt['initialization'] = prepare_swap(components, config, rows[0], 'preserve_nd')
            receipt['alignment'] = dict(components['transformer'].vae_latent_bridge.declaration)
        vae = components['vae'].cpu().float().eval().requires_grad_(False)
        before = module_fingerprint(vae)
        vae.cuda()
        trainer = SimpleNamespace(config=config, vae=vae, vae_dtype=torch.float32,
            training_dtype=torch.bfloat16, device=torch.device('cuda'),
            transformer=components['transformer'], transformer_original=components['transformer'],
            is_minit2i=False, is_sensenova=False, is_qwen_image_21=False, is_ming_image_01=False,
            _latent_encoding_mode='swap_onthefly',
            arch=SimpleNamespace(vae_encode=anima_ops.vae_encode), log_prefix='[SmallSet]')
        latents = []
        for index, row in enumerate(rows):
            image = Image.open(here / (row['label'] + '_teacher.png')).convert('RGB')
            torch.manual_seed(611809508 + index)
            latent = BaseTrainer.encode_image(trainer, image, target_width=1024, target_height=1024,
                                             bucket_strategy='resize')
            assert latent.dtype == torch.bfloat16
            expected = (1, 16, 128, 128) if arm == 'original' else (1, 64, 64, 64)
            assert tuple(latent.shape) == expected
            latents.append(latent.cpu())
            with torch.no_grad():
                reconstruction = ops.vae_decode_latents(vae, latent.float().cuda())[0].convert('RGB')
            reconstruction.save(here / (row['label'] + '_' + arm + '_vae.png'))
            receipt['reference_hashes'][row['label'] + '_' + arm] = hashlib_pixels(reconstruction)
            print('ENCODED', arm, index, flush=True)
        vae.cpu()
        assert module_fingerprint(vae) == before
        receipt['codec_hashes'][arm] = before
        cache['latents'][arm] = latents
        gc.collect()
        torch.cuda.empty_cache()
    model = components['transformer'].cpu().float().eval().requires_grad_(False)
    assert_native(model, 'swap')
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(here / 'swap_initial.safetensors'), metadata=metadata(model, 'swap'))
    receipt.update(complete=True, initial_sha256=checksum(here / 'swap_initial.safetensors'))
    torch.save(cache, here / 'cache.pt')
    save(here / 'schedule.json', schedule(8, 4000))
    save(here / 'preparation.json', receipt)
    refresh()


def hashlib_pixels(image):
    import hashlib
    return hashlib.sha256(image.tobytes()).hexdigest()


def contexts_cuda(cache):
    return [{k: v.cuda() for k, v in context.items()} for context in cache['contexts']], {
        k: v.cuda() for k, v in cache['uncond'].items()}


def forward(model, state, sigma, context, *, clean=False):
    import torch
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model(x=state.bfloat16(), timesteps=torch.tensor([sigma], device='cuda', dtype=torch.bfloat16),
            context=context['prompt_embeds'], padding_mask=state.new_zeros(1, 1, *state.shape[-2:]).bfloat16(),
            target_input_ids=context['t5_input_ids'], target_attention_mask=context['t5_attn_mask'],
            source_attention_mask=context['source_mask'],
            **(dict(return_clean_prediction=True) if clean else {})).float()


def evaluate(here, output, model, arm, cache, *, generate=True):
    import torch
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    output.mkdir(exist_ok=False, parents=True)
    was_training = model.training
    model.eval()
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    contexts, uncond = contexts_cuda(cache)
    result = dict(per_image={}, generation_files=[], teacher_at_inference=False)
    rows = read(here / 'selection.json')['train']
    with torch.no_grad():
        for index, row in enumerate(rows):
            clean = cache['latents'][arm][index].float().cuda().unsqueeze(2)
            entries = []
            for sigma in SIGMAS:
                errors = []
                for seed in (911001, 911002):
                    noise = torch.randn(clean.shape, device='cuda', generator=torch.Generator(device='cuda').manual_seed(seed))
                    state = (1 - sigma) * clean + sigma * noise
                    value = forward(model, state, sigma, contexts[index], clean=arm == 'swap')
                    q = value if arm == 'swap' else state.bfloat16().float() - sigma * value
                    record = error_metrics(q, clean)
                    if sigma > 0:
                        record['velocity_equivalent_mse'] = record['clean_mse'] / sigma ** 2
                    errors.append(record)
                entries.append(dict(sigma=sigma, errors=errors))
            result['per_image'][row['label']] = entries
            if generate:
                for seed in SEEDS:
                    with torch.autocast('cuda', dtype=torch.bfloat16), patch.object(ops, 'calculate_shift_anima', return_value=3.):
                        latent = ops.sample_txt2img(model, AnimaFlowMatchScheduler(), contexts[index], uncond,
                            1024, 1024, 40, 1., torch.Generator(device='cuda').manual_seed(seed),
                            'cuda', torch.bfloat16, spectrum_params={})
                    stem = row['label'] + '_seed' + str(seed)
                    torch.save(latent.cpu(), output / (stem + '.pt'))
                    result['generation_files'].append(stem)
            save(output / 'evaluation.json', result)
            print('EVALUATED', output.name, row['label'], flush=True)
    model.train(was_training)
    if was_training:
        model.llm_adapter.eval()
        set_attention_backend(model, 'sdpa', AttentionMode.TRAINING)
    return result


def decode(here, output, arm, cache):
    import torch
    import numpy as np
    from PIL import Image
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.common.module_identity import module_fingerprint
    from examples.anima_training_sample_audit import image_metrics
    vae = load_vae(here, arm).cpu()
    expected_hash = read(here / 'preparation.json')['codec_hashes'][arm]
    assert module_fingerprint(vae) == expected_hash
    vae.cuda()
    result = read(output / 'evaluation.json')
    rows = read(here / 'selection.json')['train'] + read(here / 'selection.json')['unseen']
    by_label = {row['label']: (index, row) for index, row in enumerate(rows)}
    result['pixel_metrics'] = {}
    with torch.no_grad():
        for stem in result['generation_files']:
            label = stem.split('_seed')[0]
            index, row = by_label[label]
            reference = Image.open(here / (label + '_' + arm + '_vae.png')).convert('RGB')
            if label not in result.get('checked_references', []):
                actual = ops.vae_decode_latents(vae, cache['latents'][arm][index].float().cuda())[0].convert('RGB')
                assert np.array_equal(np.asarray(actual), np.asarray(reference))
                result.setdefault('checked_references', []).append(label)
            latent = torch.load(output / (stem + '.pt'), map_location='cuda', weights_only=True).float()
            image = ops.vae_decode_latents(vae, latent)[0].convert('RGB')
            image.save(output / (stem + '.png'))
            result['pixel_metrics'][stem] = dict(full=image_metrics(image, reference), **{
                region: image_metrics(image.crop(box), reference.crop(box)) for region, box in row['rois'].items()})
    vae.cpu()
    result['vae_sha256_after'] = module_fingerprint(vae)
    assert result['vae_sha256_after'] == expected_hash
    train_labels = {row['label'] for row in read(here / 'selection.json')['train']}
    primary = [values for stem, values in result['pixel_metrics'].items() if stem.split('_seed')[0] in train_labels]
    result['train_numeric_pass'] = bool(primary) and all((v['mse'] == 0 or v['psnr_db'] >= 28) and v['ssim'] >= .90
        for item in primary for v in item.values())
    save(output / 'evaluation.json', result)
    vae.cpu()
    del vae
    gc.collect()
    torch.cuda.empty_cache()


def train(here, arm, updates, smoke):
    import torch
    import bitsandbytes as bnb
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    from core.models.anima.checkpointing import configure as checkpointing
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.training.ops import anima_ops
    from core.training.optimizers.fused_grad_clip import FusedGradClipper
    from examples.anima_multiscale_overfit_support import freeze_conditioner, lr_multiplier
    from examples.anima_probe_control import save_snapshot
    output = here / (arm + ('_preflight' if smoke else ''))
    output.mkdir(exist_ok=False)
    config = read(here / 'params.json')
    cache = torch.load(here / 'cache.pt', map_location='cpu', weights_only=True)
    contexts, _ = contexts_cuda(cache)
    model = load_model(here, arm).float().requires_grad_(True)
    before = freeze_conditioner(model)
    trainer = SimpleNamespace(config=config, transformer=model, transformer_original=model,
        learning_rate=3e-5, unet_lr=None, device=torch.device('cuda'), training_dtype=torch.bfloat16,
        mixed_precision=True, reconstruction_loss_weight=0., timestep_sampler=None, repa_enable=False,
        is_minit2i=False, is_sensenova=False, is_qwen_image_21=False, is_ming_image_01=False,
        log_prefix='[SmallSet]', _latent_encoding_mode='swap_onthefly')
    groups = AnimaFullParameterAdapter(trainer).arch_param_groups()
    assert freeze_conditioner(model, groups) == before
    report = dict(arm=arm, complete=False, updates_requested=updates, updates_completed=0,
        source_sha256=SOURCE_SHA, conditioner_sha256_before=before, training=[],
        N=4096, D=2048, blocks=28, head_channels=64 if arm == 'swap' else 16,
        loss='native clean' if arm == 'swap' else 'native velocity', output_R=False,
        encoder_sha256=cache['encoder_sha256'], groups=[{k: v for k, v in g.items() if k != 'params'} for g in groups])
    model.cuda().train()
    model.llm_adapter.eval()
    model.enable_gradient_checkpointing()
    checkpointing(model, config)
    set_attention_backend(model, 'sdpa', AttentionMode.TRAINING)
    optimizer = bnb.optim.AdamW8bit(groups, lr=3e-5, betas=(.9, .999), eps=1e-8, weight_decay=0.)
    clipper = FusedGradClipper(8., 20)
    clipper.name_parameters({id(p): n for n, p in model.named_parameters()})
    base_lrs = [g['lr'] for g in groups]
    order = schedule(8, updates)
    noise_generator = torch.Generator(device='cuda').manual_seed(817263)
    torch.manual_seed(817263)
    initial_head = model.final_layer.linear.weight.detach().cpu().clone()
    initial_time = model.vae_latent_bridge.output_time.detach().cpu().clone() if arm == 'swap' else None
    started = time.monotonic()
    trainable = [p for p in model.parameters() if p.requires_grad]
    for update, item in enumerate(order, 1):
        index, sigma = item['image'], item['sigma']
        clean = cache['latents'][arm][index].float().cuda()
        trainer._active_mnt_noise = torch.randn(clean.shape, device='cuda', dtype=torch.bfloat16, generator=noise_generator)
        multiplier = lr_multiplier(update, updates, 20, True)
        for group, peak in zip(optimizer.param_groups, base_lrs):
            group['lr'] = peak * multiplier
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = anima_ops.train_step(trainer, clean, contexts[index]['prompt_embeds'], contexts[index],
            timesteps=torch.tensor([sigma], device='cuda'))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None for p in model.llm_adapter.parameters())
        if update in (1, 3, 20) or update % 500 == 0:
            report.setdefault('head_gradients', {})[str(update)] = dict(
                constant=float(model.final_layer.linear.weight.grad.float().norm()),
                **(dict(timed=float(model.vae_latent_bridge.output_time.grad.float().norm())) if arm == 'swap' else {}))
        if update == 1:
            report['gradient_coverage'] = sum(p.numel() for p in trainable if p.grad is not None) / sum(p.numel() for p in trainable)
            assert report['gradient_coverage'] > .99
        for group in optimizer.param_groups:
            for parameter in group['params']:
                clipper.clip(parameter, optimizer)
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        report['updates_completed'] = update
        report['training'].append(dict(update=update, image=index, sigma=sigma, prediction_mse=float(loss.detach()),
            lr_multiplier=multiplier, grad_norm=float(norm), elapsed_seconds=time.monotonic() - started))
        clipper.take_step_summary(include_topk=False)
        if update % 25 == 0 or update == updates:
            save(output / 'report.json', report)
            print('TRAIN', arm, update, float(loss.detach()), time.monotonic() - started, flush=True)
        paused = (here / 'pause.request.json').exists() or (output / 'pause.request.json').exists()
        if paused or update == updates:
            report['conditioner_sha256_after'] = freeze_conditioner(model, groups)
            assert report['conditioner_sha256_after'] == before
            report['head_delta_rms'] = float((model.final_layer.linear.weight.detach().cpu() - initial_head).square().mean().sqrt())
            if arm == 'swap':
                report['time_delta_rms'] = float((model.vae_latent_bridge.output_time.detach().cpu() - initial_time).square().mean().sqrt())
            report['snapshot'] = save_snapshot(output / 'resume', model, optimizer, update=update,
                source_sha256=SOURCE_SHA, metadata=metadata(model, arm), extra=dict(
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                    noise_rng=noise_generator.get_state(), schedule=order, config=config,
                    clipping=clipper.state_dict() if hasattr(clipper, 'state_dict') else {}, training=report['training']))
            report.update(paused=paused, train_elapsed_seconds=time.monotonic() - started,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
            save(output / 'report.json', report)
            refresh()
            if paused:
                raise RuntimeError('Cooperative pause saved at update boundary')
        if not smoke and update == 2000 and update != updates:
            evaluate(here, output / 'raw2000', model, arm, cache)
    del optimizer
    model.eval()
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    from core.models.anima.anima_loader import load_anima_dit
    probe_state = cache['latents'][arm][0].float().cuda().unsqueeze(2) * .75
    with torch.no_grad():
        expected = forward(model, probe_state, .25, contexts[0], clean=arm == 'swap').cpu()
    model.cpu()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    restored = load_anima_dit(report['snapshot']['weights'], dtype=torch.float32).cuda().eval()
    assert_native(restored, arm)
    set_attention_backend(restored, 'sdpa', AttentionMode.INFERENCE)
    with torch.no_grad():
        actual = forward(restored, probe_state, .25, contexts[0], clean=arm == 'swap').cpu()
    delta = actual - expected
    report['native_reload'] = dict(mse=float(delta.square().mean()), max_abs=float(delta.abs().max()))
    assert report['native_reload']['mse'] == 0
    evaluate(here, output / 'raw_final', restored, arm, cache, generate=not smoke)
    restored.cpu()
    del restored, probe_state
    gc.collect()
    torch.cuda.empty_cache()
    if not smoke:
        if (output / 'raw2000').exists():
            decode(here, output / 'raw2000', arm, cache)
        decode(here, output / 'raw_final', arm, cache)
    report['complete'] = True
    save(output / 'report.json', report)
    refresh()


def calibrate(here):
    import torch
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.components.native_io_calibration import RidgeProjection
    from core.attention import AttentionMode
    output = here / 'calibration'
    output.mkdir(exist_ok=False)
    source = read(here / 'swap/report.json')['snapshot']['weights']
    model = load_anima_dit(source, dtype=torch.float32).cuda().eval().requires_grad_(False)
    assert_native(model, 'swap')
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    cache = torch.load(here / 'cache.pt', map_location='cpu', weights_only=True)
    contexts, _ = contexts_cuda(cache)
    pair = model.vae_latent_bridge
    def fixed_fingerprint():
        import hashlib
        digest = hashlib.sha256()
        for name, value in model.state_dict().items():
            if name in ('final_layer.linear.weight', 'vae_latent_bridge.output_time'):
                continue
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()
    fixed_before = fixed_fingerprint()
    original = [model.final_layer.linear.weight.detach().clone(), pair.output_time.detach().clone()]
    features = {}
    hook = model.final_layer.linear.register_forward_pre_hook(lambda m, a: features.update(hidden=a[0].detach().float()))
    report = dict(complete=False, source_sha256=checksum(source), fitted_parameters=['final_layer.linear.weight', 'vae_latent_bridge.output_time'],
        calibration_images=[8], calibration_sigmas=CAL_SIGMAS, calibration_noises=[737801, 737802],
        evaluation_noises=[911001, 911002], phase_aware=True, teacher_at_inference=False, conditions={})
    timed = [RidgeProjection() for _ in range(4)]
    constant = [RidgeProjection() for _ in range(4)]
    for index in range(8):
        clean = cache['latents']['swap'][index].float().cuda().unsqueeze(2)
        for sigma in CAL_SIGMAS:
            for seed in report['calibration_noises']:
                if (here / 'pause.request.json').exists():
                    raise RuntimeError('Cooperative calibration pause')
                noise = torch.randn(clean.shape, device='cuda', generator=torch.Generator(device='cuda').manual_seed(seed))
                state = (1 - sigma) * clean + sigma * noise
                with torch.no_grad():
                    q = forward(model, state, sigma, contexts[index], clean=True)
                    hidden = features['hidden']
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        center = model.unpatchify(torch.nn.functional.linear(hidden, original[0]))
                        time_value = model.unpatchify(torch.nn.functional.linear(hidden, original[1]))
                    fraction = float(torch.tensor(sigma, dtype=torch.bfloat16))
                    remainder = q - center.float() - fraction * time_value.float()
                    for phase in range(4):
                        a, b = phase_rows(hidden, clean - remainder, phase, fraction)
                        timed[phase].add(a.cpu(), b.cpu())
                        a0, b0 = phase_rows(hidden, clean - remainder - fraction * time_value.float(), phase, fraction, timed=False)
                        constant[phase].add(a0.cpu(), b0.cpu())
        print('CALIBRATION_IMAGE', index + 1, flush=True)
        if index != 7:
            continue
        count = index + 1
        for time_head in (True, False):
            fits = timed if time_head else constant
            ridges = (.01, .001, .0001) if time_head else (.001,)
            for ridge in ridges:
                model.final_layer.linear.weight.data.copy_(original[0])
                pair.output_time.data.copy_(original[1])
                coefficients = [fit.finish(ridge).float() for fit in fits]
                apply_coefficients(model, coefficients, timed=time_head)
                label = f'fit{count}_' + ('W0Wt' if time_head else 'W0') + f'_ridge{ridge:g}'
                torch.save(dict(coefficients=coefficients, timed=time_head, ridge=ridge, count=count,
                    source_sha256=report['source_sha256']), output / (label + '.pt'))
                result = evaluate(here, output / label, model, 'swap', cache,
                    generate=ridge == .001)
                report['conditions'][label] = dict(evaluation=str(output / label), samples_per_phase=fits[0].samples)
                if count == 8 and time_head and ridge == .001:
                    from safetensors.torch import save_file
                    candidate = output / 'shared8_native.safetensors'
                    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                        str(candidate), metadata=dict(metadata(model, 'swap'), updates='4000',
                        supervised_readout='8images,16states/image,ridge.001,W0+sigmaWt'))
                    report['native_candidate'] = str(candidate)
                save(output / 'report.json', report)
                model.final_layer.linear.weight.data.copy_(original[0])
                pair.output_time.data.copy_(original[1])
    hook.remove()
    assert fixed_fingerprint() == fixed_before
    report['non_head_sha256_before_after'] = fixed_before
    model.cpu()
    del model, timed, constant, features
    gc.collect()
    torch.cuda.empty_cache()
    restored = load_anima_dit(report['native_candidate'], dtype=torch.float32).cuda().eval()
    assert_native(restored, 'swap')
    set_attention_backend(restored, 'sdpa', AttentionMode.INFERENCE)
    overlay = torch.load(output / 'fit8_W0Wt_ridge0.001.pt', map_location='cpu', weights_only=True)
    for phase, coefficient in enumerate(overlay['coefficients']):
        rows = slice(phase * 64, (phase + 1) * 64)
        assert torch.equal(restored.final_layer.linear.weight[rows].cpu(), coefficient[:, :2048])
        assert torch.equal(restored.vae_latent_bridge.output_time[rows].cpu(), coefficient[:, 2048:])
    context = contexts[0]
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.bfloat16), patch.object(ops, 'calculate_shift_anima', return_value=3.):
            latent = ops.sample_txt2img(restored, AnimaFlowMatchScheduler(), context, contexts_cuda(cache)[1],
                1024, 1024, 40, 1., torch.Generator(device='cuda').manual_seed(SEEDS[0]), 'cuda', torch.bfloat16, spectrum_params={})
    label = read(here / 'selection.json')['train'][0]['label']
    expected = torch.load(output / 'fit8_W0Wt_ridge0.001' / (label + '_seed' + str(SEEDS[0]) + '.pt'), map_location='cuda', weights_only=True)
    report['native_reload_generation_mse'] = float((latent - expected).float().square().mean())
    assert report['native_reload_generation_mse'] == 0
    restored.cpu()
    del restored, latent, expected
    gc.collect()
    torch.cuda.empty_cache()
    for label in report['conditions']:
        if 'ridge0.001' in label:
            decode(here, output / label, 'swap', cache)
    report['complete'] = True
    save(output / 'report.json', report)
    refresh()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=('prepare', 'train', 'calibrate'), required=True)
    parser.add_argument('--arm', choices=('original', 'swap'), default='swap')
    parser.add_argument('--updates', type=int, default=4000)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print('Dry run:', args.stage, args.arm, args.updates, 'run184 remains stopped; frozen conditioning')
        return
    here = args.root.resolve()
    if ROOT / 'outputs/audits' not in here.parents:
        raise ValueError('Private probe outputs must be inside outputs/audits')
    guard()
    setup()
    if args.stage == 'prepare':
        prepare(here)
    elif args.stage == 'train':
        train(here, args.arm, args.updates, args.smoke)
    else:
        calibrate(here)


if __name__ == '__main__':
    main()
