"""Upstream schedule oracles and real production-loop ownership contracts."""
import copy
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FlowMatchHeunDiscreteScheduler

from core.inference.flow_schedules import clone_flow_scheduler, edit_timesteps, set_flow_timesteps
from core.models.flux2.sampling_schedule import compute_empirical_mu, prepare_schedule as flux_schedule
from core.models.zimage_sampling import prepare_schedule as z_schedule


def reference(config, steps, mu=None):
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)
    scheduler.set_timesteps(sigmas=np.arange(steps, 0, -1, dtype=np.float64) / steps,
                            device='cpu', mu=mu)
    return scheduler


def test_bfl_mu_matches_pinned_upstream_goldens():
    path = Path(__file__).resolve().parents[2] / 'docs/reference/validation/TIMESTEP_SHIFT_CROSS_ARCHITECTURE_2026_10_27.json'
    for row in json.loads(path.read_text(encoding='utf-8'))['flux_mu_cases']:
        assert compute_empirical_mu(row['tokens'], row['steps']) == row['official_mu']


@pytest.mark.parametrize('steps', [1, 2, 8, 40, 100])
@pytest.mark.parametrize('config', [
    dict(shift=3.),
    dict(shift=1., use_dynamic_shifting=True),
    dict(shift=1., use_dynamic_shifting=True, time_shift_type='linear', shift_terminal=.02),
    dict(shift=2., use_karras_sigmas=True),
    dict(shift=2., use_exponential_sigmas=True),
    dict(shift=1., num_train_timesteps=256),
])
def test_explicit_base_grid_and_model_transforms_match_upstream(config, steps):
    if steps == 1 and config.get('shift_terminal'):
        with pytest.raises(ValueError):
            set_flow_timesteps(FlowMatchEulerDiscreteScheduler(**config), steps, device='cpu', mu=1.15)
        return
    source = FlowMatchEulerDiscreteScheduler(**config)
    expected = reference(source.config, steps, mu=1.15)
    before = source.sigmas.clone()
    scheduler = clone_flow_scheduler(source)
    set_flow_timesteps(scheduler, steps, device='cpu', mu=1.15)
    torch.testing.assert_close(scheduler.sigmas, expected.sigmas, rtol=2e-6, atol=2e-7)
    torch.testing.assert_close(scheduler.timesteps, expected.timesteps, rtol=2e-6, atol=2e-5)
    assert torch.equal(source.sigmas, before)
    assert source.step_index is None and scheduler.begin_index == 0
    assert scheduler.sigmas[-1] == 0 and scheduler.sigmas[-2] > 0


def test_clone_keeps_entire_calibration_and_drops_solver_runtime():
    source = FlowMatchEulerDiscreteScheduler(num_train_timesteps=256, shift=2.75,
        use_dynamic_shifting=True, time_shift_type='linear', base_image_seq_len=100,
        max_image_seq_len=2000, base_shift=.7, max_shift=1.4, shift_terminal=.02)
    source.register_to_config(package_calibration={'version': 2})
    source.set_timesteps(4, device='cpu', mu=1.1)
    source.step(torch.zeros(1), source.timesteps[0], torch.ones(1))
    config = copy.deepcopy(dict(source.config))
    before = source.sigmas.clone()
    clone = clone_flow_scheduler(source)
    assert dict(source.config) == config and torch.equal(source.sigmas, before)
    assert clone.step_index is None and clone.config.package_calibration == {'version': 2}
    assert clone.config.shift_terminal == .02 and clone.config.time_shift_type == 'linear'
    assert clone.config.num_train_timesteps == 256
    clone.config.package_calibration['version'] = 3
    assert source.config.package_calibration == {'version': 2}
    changed = clone_flow_scheduler(source, overrides={'stochastic_sampling': True})
    assert changed.config.stochastic_sampling and not source.config.stochastic_sampling


@pytest.mark.parametrize('dynamic', [False, True])
@pytest.mark.parametrize('steps', [1, 4, 8])
def test_heun_uses_exact_euler_boundaries_and_integrates_constant_field(dynamic, steps):
    base = FlowMatchEulerDiscreteScheduler(shift=3., use_dynamic_shifting=dynamic,
        time_shift_type='linear', base_shift=.8, max_shift=1.4, max_image_seq_len=8192)
    scheduler = clone_flow_scheduler(base, scheduler_class=FlowMatchHeunDiscreteScheduler)
    set_flow_timesteps(scheduler, steps, device='cpu', mu=1.2)
    expected = reference(base.config, steps, mu=1.2)
    assert len(scheduler.timesteps) == 2 * steps - 1
    assert scheduler.config.max_image_seq_len == 8192
    torch.testing.assert_close(scheduler.sigmas[::2], expected.sigmas[:-1], rtol=1e-6, atol=1e-7)
    latent = torch.ones(1, 2)
    for timestep in scheduler.timesteps:
        latent = scheduler.step(torch.ones_like(latent), timestep, latent, return_dict=False)[0]
    torch.testing.assert_close(latent, torch.zeros_like(latent), rtol=0, atol=2e-7)


@pytest.mark.parametrize('algorithm', [FlowMatchEulerDiscreteScheduler, FlowMatchHeunDiscreteScheduler])
@pytest.mark.parametrize('strength', [.01, .5, 1.])
def test_edit_suffix_contains_complete_solver_steps(algorithm, strength):
    source = FlowMatchEulerDiscreteScheduler(shift=3.)
    scheduler = clone_flow_scheduler(source, scheduler_class=algorithm)
    z_schedule(scheduler, 8, 8, 12, 'cpu')
    selected = edit_timesteps(scheduler, 8, strength)
    used = max(1, int(8 * strength))
    assert scheduler.begin_index == (8 - used) * scheduler.order
    assert len(selected) == (used if scheduler.order == 1 else 2 * used - 1)
    latent = torch.ones(1)
    for timestep in selected:
        latent = scheduler.step(torch.ones_like(latent), timestep, latent, return_dict=False)[0]
    assert bool(torch.isfinite(latent).all())


@pytest.mark.parametrize('value', [0, -1, True, 2.5])
def test_invalid_step_counts_refused(value):
    with pytest.raises(ValueError): set_flow_timesteps(FlowMatchEulerDiscreteScheduler(), value, device='cpu')


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'), True])
def test_invalid_mu_refused(value):
    with pytest.raises(ValueError): set_flow_timesteps(FlowMatchEulerDiscreteScheduler(), 4, device='cpu', mu=value)


def test_dynamic_shift_requires_mu_and_heun_refuses_stochastic():
    with pytest.raises(ValueError):
        set_flow_timesteps(FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True), 4, device='cpu')
    heun = clone_flow_scheduler(FlowMatchEulerDiscreteScheduler(stochastic_sampling=True),
                               scheduler_class=FlowMatchHeunDiscreteScheduler)
    with pytest.raises(ValueError): set_flow_timesteps(heun, 4, device='cpu')


def test_zimage_uses_target_patch_count_and_custom_calibration():
    source = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True,
        base_image_seq_len=100, max_image_seq_len=2000, base_shift=.7, max_shift=1.4)
    actual = clone_flow_scheduler(source)
    z_schedule(actual, 8, 32, 48, 'cpu')
    tokens = 16 * 24
    mu = .7 + (tokens - 100) * (.7 / 1900)
    expected = reference(source.config, 8, mu)
    torch.testing.assert_close(actual.sigmas, expected.sigmas)


def test_no_product_duplicate_mu_or_partial_preview_constructor():
    from core.pipeline_backends import flux2, zimage
    from core.training.ops import flux2_ops, zimage_ops
    assert not hasattr(flux2.Flux2Mixin, '_flux2_compute_empirical_mu')
    assert not hasattr(flux2_ops, '_flux2_compute_empirical_mu_for_sample')
    for module in (flux2_ops, zimage_ops):
        source = inspect.getsource(module.generate_sample)
        assert 'clone_flow_scheduler' in source and 'prepare_schedule' in source
    assert 'sigma_min = 0' not in inspect.getsource(zimage.ZImageMixin)


@pytest.mark.parametrize('algorithm', ['euler', 'euler_a', 'heun'])
def test_zimage_scheduler_selection_preserves_calibration(algorithm):
    from core.pipeline_backends.zimage import ZImageMixin
    owner = ZImageMixin()
    original = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, time_shift_type='linear',
                                               shift_terminal=.02, max_shift=1.4)
    owner.zimage_components = {'scheduler': original}
    selected = owner._get_zimage_scheduler(algorithm)
    assert selected.config.time_shift_type == 'linear' and selected.config.shift_terminal == .02
    assert selected.config.max_shift == 1.4
    assert selected.config.stochastic_sampling == (algorithm == 'euler_a')
    assert selected is not original


@pytest.mark.parametrize('algorithm', ['euler', 'heun'])
@pytest.mark.parametrize('time_scale', [256, 1000])
def test_real_zimage_loop_observes_complete_requested_grid(algorithm, time_scale):
    from core.models.zimage_transformer import ZImageTransformer2DModel
    from core.pipeline_backends.zimage import ZImageMixin
    torch.manual_seed(19)
    model = ZImageTransformer2DModel(in_channels=4, dim=24, n_layers=2,
        n_refiner_layers=1, n_heads=2, n_kv_heads=2, cap_feat_dim=12,
        axes_dims=[4,4,4], axes_lens=[128,64,64]).eval()
    owner = ZImageMixin()
    owner.device = 'cpu'
    owner.cancel_requested = False
    owner.zimage_components = dict(transformer=model,
        vae=SimpleNamespace(spatial_scale_factor=8, config=SimpleNamespace(latent_channels=4)),
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3., num_train_timesteps=time_scale))
    scheduler = owner._get_zimage_scheduler(algorithm)
    times = []
    handle = model.register_forward_pre_hook(lambda module,args: times.extend(args[1].detach().float().tolist()))
    out = owner._zimage_denoising_loop(model, scheduler, [torch.zeros(3,12)], None,
        64, 96, 4, 1., False, torch.Generator().manual_seed(42), None, None)
    handle.remove()
    assert torch.isfinite(out).all()
    expected = ((time_scale - scheduler.timesteps) / time_scale).tolist()
    assert times == expected
    assert len(times) == (4 if algorithm == 'euler' else 7)

