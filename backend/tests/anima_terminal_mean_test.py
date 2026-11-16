"""Shared terminal residual removal: estimator, target shift, resume state and partition parity."""
import copy
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None

from api.param_defaults import TRAINING_DEFAULTS
from core.training.anima_experiment_config import settings, validate
from core.training.anima_experiments import TerminalMean, _compatible_contract
from anima_experiments_test import runtime
from anima_partition_experiments_test import owner, inputs, stitched
from core.models.anima.partition_training import backward_regions, training_plan

ON = {'anima_terminal_mean_enabled': True, 'anima_terminal_mean_horizon': 64.,
      'anima_terminal_mean_grid': 4, 'anima_terminal_mean_sigma_min': .9}


def estimator(**extra):
    return TerminalMean(settings({**ON, **extra}))


def test_estimate_converges_and_shift_preserves_caption_differences():
    torch.manual_seed(0)
    mean = torch.randn(2, 4, 4)
    tm = estimator()
    for _ in range(2000):
        sigma = torch.rand(3) * .1 + .9
        ramp = tm.ramp(sigma)
        noise = torch.randn(3, 2, 8, 8) * .1
        tm.observe(ramp.reshape(-1, 1, 1, 1) * torch.nn.functional.interpolate(mean[None], size=(8, 8)) + noise, sigma)
    torch.testing.assert_close(tm.total / tm.weight, mean, atol=.03, rtol=0)
    assert tm.weight / tm.horizon == pytest.approx(1, abs=.02)
    target = torch.randn(2, 2, 8, 8)
    shifted = tm.shift(target, torch.tensor([1., 1.]))
    torch.testing.assert_close(shifted[0] - shifted[1], target[0] - target[1])


def test_no_shift_below_ramp_or_before_the_first_terminal_row():
    tm = estimator()
    target = torch.randn(2, 2, 8, 8)
    assert tm.shift(target, torch.tensor([1., 1.])) is target
    tm.observe(torch.ones(1, 2, 8, 8), torch.tensor([1.]))
    assert tm.shift(target, torch.tensor([.5, .9])) is target
    # One row fills 1/horizon of the estimate, so the first correction is that fraction of it.
    torch.testing.assert_close(target - tm.shift(target, torch.tensor([1., 1.])), torch.full_like(target, 1 / 64))
    tm.observe(torch.ones(1, 2, 8, 8), torch.tensor([.5]))
    assert tm.rows == 1


def test_state_roundtrip_rescales_on_horizon_change_and_resets_on_grid_change():
    tm = estimator()
    tm.observe(torch.randn(4, 2, 8, 8), torch.tensor([1., .95, .99, .5]))
    state = tm.state()
    same = estimator()
    same.restore(state)
    torch.testing.assert_close(same.total, tm.total)
    assert (same.weight, same.rows) == (tm.weight, tm.rows)
    longer = estimator(anima_terminal_mean_horizon=128.)
    longer.restore(state)
    torch.testing.assert_close(longer.total / longer.weight, tm.total / tm.weight)
    torch.testing.assert_close(longer.total / longer.horizon, tm.total / tm.horizon)
    regrid = estimator(anima_terminal_mean_grid=8)
    regrid.restore(state)
    assert regrid.total is None and regrid.weight == 0


def test_resume_may_enable_retune_or_disable_the_removal():
    def contract(config):
        return {'version': 1, 'settings': runtime(config).config, 'reference_sha256': 'r'}
    base = {'anima_mlp_constraint_enabled': True}
    legacy = contract(base)
    for key in list(legacy['settings']):
        if key.startswith('anima_terminal_mean_'):
            legacy['settings'].pop(key)
    assert _compatible_contract(legacy, contract({**base, **ON}))
    assert _compatible_contract(contract({**base, **ON}), contract({**base, **ON, 'anima_terminal_mean_grid': 8}))
    assert _compatible_contract(contract({**base, **ON}), contract(base))
    assert not _compatible_contract(contract({**base, **ON}), contract({**base, **ON, 'anima_mlp_constraint_radius': .5}))


@pytest.mark.parametrize('extra', [{'anima_terminal_mean_grid': 0}, {'anima_terminal_mean_horizon': .5},
    {'anima_terminal_mean_sigma_min': 1.}, {'reconstruction_loss_weight': .1}, {'crop_decode_loss_enable': True},
    {'guidance_loss_weight': .5}])
def test_rejects_invalid_settings_and_clean_estimate_objectives(extra):
    with pytest.raises(ValueError):
        validate({**ON, 'anima_experiment_reference_path': 'x.safetensors', **extra}, arch='anima', full=True)


def test_defaults_are_off_and_spec_matches():
    import yaml
    from api.routes import TrainingRunCreateRequest
    spec = yaml.safe_load((Path(__file__).resolve().parents[2] / 'openapi.yaml').read_text(encoding='utf-8'))
    properties = spec['components']['schemas']['TrainingRunCreateRequest']['properties']
    assert TRAINING_DEFAULTS['anima_terminal_mean_enabled'] is False
    for key in ON:
        assert TrainingRunCreateRequest.model_fields[key].default == TRAINING_DEFAULTS[key]
        assert properties[key]['default'] == TRAINING_DEFAULTS[key]


@pytest.mark.parametrize('count,halo', [(2, 0), (4, 2), (4, 20)])
def test_partition_loss_and_estimate_match_the_full_canvas(count, halo):
    config = dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=count, dit_partition_halo_tokens=halo,
        dit_partition_split_ratio_min=.3, dit_partition_split_ratio_max=.7, **ON)
    trainer = owner(config)
    tm = TerminalMean(trainer._anima_experiments.config)
    trainer._anima_experiments.terminal_mean = tm
    clean, noise, sigma, text, aux = inputs()
    sigma = torch.tensor([.05, .95, 1.])
    tm.observe(torch.randn(3, 2, 8, 12), torch.ones(3))
    before = (tm.total.clone(), tm.weight, tm.rows)
    plan = training_plan(trainer, clean)
    reference = copy.deepcopy(trainer.transformer)
    actual = backward_regions(trainer, clean=clean, noise=noise, sigma=sigma, prompt_embeds=text,
        anima_aux=aux, plan=plan, backward_scale=1., cfg_drop_mask=torch.zeros(3, dtype=torch.bool))
    canvas = (1 - sigma[:, None, None, None]) * clean + sigma[:, None, None, None] * noise
    prediction = stitched(reference, canvas, noise, sigma, text, plan)
    oracle = TerminalMean(trainer._anima_experiments.config)
    oracle.total, oracle.weight, oracle.rows = before
    target = noise - clean
    expected = (prediction - oracle.shift(target, sigma)).square().flatten(1).mean(1).mean()
    assert actual[1] == pytest.approx(float(expected), rel=2e-6, abs=2e-6)
    oracle.observe(target - prediction.detach(), sigma)
    torch.testing.assert_close(tm.total, oracle.total)
    assert tm.rows == oracle.rows == 3 + 2
    assert 'anima_terminal_mean_rms' in trainer.metrics
