"""CPU oracles for fixed Anima grids and revision-safe preview changes."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from fastapi import HTTPException

from api import routes
from api.param_defaults import GENERATION_DEFAULTS, TRAINING_DEFAULTS
from core.models.anima import anima_pipeline_ops as ops
from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
from core.training import training_config, training_sample_rpc
from core.training.arch.anima import AnimaArchHandler
from core.training.arch.base_arch import SampleContext
from core.training.train_runner import _resolve_training_sample_config


@pytest.mark.parametrize('shift', [1., 3., 7., 51.676338112107004])
@pytest.mark.parametrize('steps', [1, 40, 100])
def test_fixed_grid_matches_shifted_uniform_oracle(shift, steps):
    scheduler = AnimaFlowMatchScheduler()
    scheduler.set_timesteps(steps, torch.device('cpu'), shift=shift)
    raw = torch.arange(steps, 0, -1, dtype=torch.float64) / steps
    oracle = shift * raw / (1 + (shift - 1) * raw)
    torch.testing.assert_close(scheduler.sigmas[:-1].double(), oracle, rtol=2e-7, atol=1e-7)
    assert scheduler.sigmas[-1] == 0
    assert scheduler.effective_shift == shift
    assert bool(torch.all(scheduler.sigmas[:-1] > scheduler.sigmas[1:]))


@pytest.mark.parametrize('value', [0., -1., float('nan'), float('inf'), -float('inf')])
def test_invalid_shifts_refused_at_api_and_scheduler(value):
    with pytest.raises(ValueError):
        AnimaFlowMatchScheduler(shift=value)
    with pytest.raises(ValueError):
        AnimaFlowMatchScheduler().set_timesteps(40, torch.device('cpu'), shift=value)
    with pytest.raises(ValueError):
        routes.GenerationParams(prompt='test', timestep_shift=value)
    with pytest.raises(ValueError):
        routes.TrainingRunCreateRequest(training_method='full_finetune', base_model_path='anima',
                                        anima_sample_timestep_shift=value)


@pytest.mark.parametrize('route', ['txt2img', 'img2img', 'inpaint'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('shift', [None, 1., 3., 7.])
def test_every_sampler_uses_fixed_requested_grid(route, dtype, shift):
    observed = []
    class Denoiser:
        def modules(self):
            return ()
        in_channels = 4
        patch_spatial = 2
        def __call__(self, *, x, timesteps, **kwargs):
            observed.append(timesteps.float().item())
            return torch.ones_like(x) * timesteps.flatten()[0]
    scheduler = AnimaFlowMatchScheduler()
    cond = dict(prompt_embeds=torch.zeros(1, 1, 1), t5_input_ids=None,
                t5_attn_mask=None, source_mask=None)
    kwargs = dict(transformer=Denoiser(), scheduler=scheduler, cond_embeds=cond,
                  uncond_embeds=None, num_inference_steps=40, guidance_scale=1.,
                  generator=torch.Generator().manual_seed(42), device='cpu', dtype=dtype,
                  spectrum_params={})
    if shift is not None:
        kwargs['timestep_shift'] = shift
    if route == 'txt2img':
        kwargs.update(height=32, width=48)
    else:
        kwargs.update(init_latents=torch.zeros(1, 4, 1, 4, 6), denoising_strength=1.)
    if route == 'inpaint':
        kwargs['mask_latents'] = torch.ones(1, 1, 1, 4, 6)
    result = getattr(ops, 'sample_' + route)(**kwargs)
    effective = GENERATION_DEFAULTS['timestep_shift'] if shift is None else shift
    expected = AnimaFlowMatchScheduler(shift=effective)
    expected.set_timesteps(40, torch.device('cpu'))
    assert observed == expected.timesteps.to(dtype).float().tolist()
    assert scheduler.effective_shift == effective
    assert bool(torch.isfinite(result).all())


def test_legacy_sample_config_and_handler_use_independent_sampling_default(monkeypatch):
    assert TRAINING_DEFAULTS['anima_sample_timestep_shift'] == GENERATION_DEFAULTS['timestep_shift']
    assert _resolve_training_sample_config({'sample': {}}, 'anima')['anima_timestep_shift'] == 3.
    assert _resolve_training_sample_config({'sample': {'anima_timestep_shift': 7.}}, 'anima')['anima_timestep_shift'] == 7.
    from core.training.ops import anima_ops
    generate = Mock(return_value='image')
    monkeypatch.setattr(anima_ops, 'generate_sample', generate)
    context = SampleContext(prompt='test', width=32, height=32, num_inference_steps=2,
                            guidance_scale=5., seed=1, anima_timestep_shift=7.)
    assert AnimaArchHandler().sample(SimpleNamespace(), context) == 'image'
    assert generate.call_args.kwargs['timestep_shift'] == 7.


class Session:
    def __init__(self, run): self.run = run
    def query(self, _): return self
    def filter(self, *_): return self
    def first(self): return self.run
    def commit(self): pass
    def rollback(self): pass


def test_live_shift_persists_and_older_callers_preserve_it(tmp_path, monkeypatch):
    monkeypatch.setattr(training_config, '_detect_arch', lambda _: 'anima')
    monkeypatch.setattr(routes, '_training_sample_support', lambda _: ('anima', None))
    original = {'config': {'process': [{'train': {'lr': 7.5e-7, 'multiscale_optimizer_epsilon': 1e-10},
                                        'sample': {'prompts': [{'positive': 'test', 'negative': ''}]}}]}}
    run = SimpleNamespace(id=185, run_name='live-shift', output_dir=str(tmp_path),
                          base_model_path='anima', config_yaml=yaml.safe_dump(original))
    monkeypatch.setattr(routes.training_process_manager, 'processes', {185: SimpleNamespace(is_running=True)})
    config = routes._live_sample_status(run)['config']
    assert config['anima_timestep_shift'] == 3.
    request = routes.TrainingLiveSampleConfigUpdate(expected_revision=0, **dict(config, anima_timestep_shift=7.))
    actual = asyncio.run(routes.update_live_training_sample_config(185, request, Session(run)))
    assert actual['config']['anima_timestep_shift'] == 7.
    assert actual['anima_timestep_shift_supported'] is True
    assert actual['pending'] is True
    # An older browser edits CFG without carrying the newly added field.
    old_config = {k: v for k, v in actual['config'].items() if k != 'anima_timestep_shift'}
    old_config['guidance_scale'] = 5.
    legacy = routes.TrainingLiveSampleConfigUpdate(expected_revision=1, **old_config)
    actual = asyncio.run(routes.update_live_training_sample_config(185, legacy, Session(run)))
    assert actual['config']['anima_timestep_shift'] == 7.
    assert training_sample_rpc.read_live_config(tmp_path, 185)['config']['anima_timestep_shift'] == 7.
    document = yaml.safe_load((tmp_path / 'live-shift_config.yaml').read_text())
    assert document['config']['process'][0]['train'] == original['config']['process'][0]['train']
    with pytest.raises(HTTPException) as stale:
        asyncio.run(routes.update_live_training_sample_config(185, request, Session(run)))
    assert stale.value.status_code == 409


def test_other_architectures_cannot_set_anima_live_shift(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, '_training_sample_support', lambda _: ('sdxl', None))
    monkeypatch.setattr(training_config, '_detect_arch', lambda _: 'sdxl')
    run = SimpleNamespace(id=2, run_name='other', output_dir=str(tmp_path), base_model_path='sdxl',
                          config_yaml='config:\n  process:\n  - sample: {}\n')
    monkeypatch.setattr(routes.training_process_manager, 'processes', {2: SimpleNamespace(is_running=True)})
    config = routes._live_sample_status(run)['config']
    config['prompts'] = [{'positive': 'test', 'negative': ''}]
    request = routes.TrainingLiveSampleConfigUpdate(expected_revision=0, anima_timestep_shift=3., **config)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(routes.update_live_training_sample_config(2, request, Session(run)))
    assert refused.value.status_code == 400
    assert not (tmp_path / 'other_config.yaml').exists()


@pytest.mark.parametrize('tokens,base,expected_shift', [
    (4096, 3.0, 3.0),
    (10752, 3.0, 3.0 * (10752 / 4096) ** 0.35),
    (16384, 3.0, 3.0 * (16384 / 4096) ** 0.35),
    (65536, 3.0, 5.5),
    (256, 1.0, 1.5),
])
def test_adaptive_dual_schedule_oracle_and_clamps(tokens, base, expected_shift):
    scheduler = AnimaFlowMatchScheduler()
    scheduler.set_timesteps(28, torch.device('cpu'), shift=base, schedule_type='adaptive_dual', tokens=tokens)
    assert scheduler.effective_schedule_type == 'adaptive_dual'
    assert scheduler.effective_shift == pytest.approx(expected_shift, rel=1e-6)
    u = torch.arange(28, 0, -1, dtype=torch.float64) / 28
    up = u.pow(1.35)
    oracle = (expected_shift * up) / (expected_shift * up + (1.0 - u))
    torch.testing.assert_close(scheduler.sigmas[:-1].double(), oracle, rtol=2e-7, atol=1e-7)
    assert scheduler.sigmas[0] == pytest.approx(1.0)
    assert scheduler.sigmas[-1] == 0.0
    assert bool(torch.all(scheduler.sigmas[:-1] > scheduler.sigmas[1:]))


def test_adaptive_dual_normalizes_legacy_and_rejects_unknown():
    s_flow = AnimaFlowMatchScheduler()
    s_flow.set_timesteps(20, torch.device('cpu'), shift=3.0, schedule_type='flow', tokens=10752)
    s_uni = AnimaFlowMatchScheduler()
    s_uni.set_timesteps(20, torch.device('cpu'), shift=3.0, schedule_type='uniform', tokens=10752)
    torch.testing.assert_close(s_flow.sigmas, s_uni.sigmas)
    assert s_flow.effective_schedule_type == 'uniform'
    with pytest.raises(ValueError):
        AnimaFlowMatchScheduler().set_timesteps(20, torch.device('cpu'), shift=3.0, schedule_type='not_a_schedule')


@pytest.mark.parametrize('route', ['txt2img', 'img2img', 'inpaint'])
def test_every_sampler_honors_adaptive_dual_and_records_metadata(route):
    observed = []
    class Denoiser:
        def modules(self): return ()
        in_channels = 4
        patch_spatial = 2
        def __call__(self, *, x, timesteps, **kwargs):
            observed.append(timesteps.float().item())
            return torch.ones_like(x) * timesteps.flatten()[0]
    scheduler = AnimaFlowMatchScheduler()
    cond = dict(prompt_embeds=torch.zeros(1, 1, 1), t5_input_ids=None,
                t5_attn_mask=None, source_mask=None)
    meta = {}
    kwargs = dict(transformer=Denoiser(), scheduler=scheduler, cond_embeds=cond,
                  uncond_embeds=None, num_inference_steps=16, guidance_scale=1.,
                  generator=torch.Generator().manual_seed(7), device='cpu', dtype=torch.float32,
                  timestep_shift=3.0, schedule_type='adaptive_dual', spectrum_params=meta)
    if route == 'txt2img':
        kwargs.update(height=128, width=192)  # latent 16x24 -> patch 8x12 = 96 tokens
        tokens = 96
    else:
        kwargs.update(init_latents=torch.zeros(1, 4, 1, 16, 24), denoising_strength=1.)
        tokens = 96
    if route == 'inpaint':
        kwargs['mask_latents'] = torch.ones(1, 1, 1, 16, 24)
    result = getattr(ops, 'sample_' + route)(**kwargs)
    expected = AnimaFlowMatchScheduler()
    expected.set_timesteps(16, torch.device('cpu'), shift=3.0, schedule_type='adaptive_dual', tokens=tokens)
    assert observed == expected.timesteps.float().tolist()
    assert meta['anima_effective_schedule_type'] == 'adaptive_dual'
    assert meta['anima_effective_shift'] == round(expected.effective_shift, 4)
    assert bool(torch.isfinite(result).all())


def test_guidance_preview_supports_adaptive_dual():
    from api import schema_routes
    req = schema_routes.GuidancePreviewRequest(
        steps=28, cfg_scale=4.5, timestep_shift=3.0,
        schedule_type='adaptive_dual', width=1344, height=2048,
    )
    out = asyncio.run(schema_routes.preview_guidance(req))
    assert out['schedule_type'] == 'adaptive_dual'
    assert out['effective_shift'] == pytest.approx(round(3.0 * (10752 / 4096) ** 0.35, 4))
    assert len(out['points']) == 28
    assert out['points'][-1]['sigma'] < 0.06

