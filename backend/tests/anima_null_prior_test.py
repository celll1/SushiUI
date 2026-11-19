"""Null prior hold: masked terminal null flow, drift pull-back, resume state and partition parity."""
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
from core.training.anima_experiments import (
    NullPriorHold, _compatible_contract, null_branch_loss, paired_flow_losses,
)
from anima_experiments_test import runtime
from anima_partition_experiments_test import owner, inputs, stitched
from core.models.anima.partition_training import backward_regions, training_plan

ON = {'anima_null_prior_enabled': True, 'anima_null_prior_reference_rows': 4., 'anima_null_prior_horizon': 16.,
      'anima_null_prior_grid': 4, 'anima_null_prior_sigma_min': .9}


def hold_with(reference, drift_value, channels=2):
    held = NullPriorHold(settings(ON))
    held.reference = torch.full((channels, 4, 4), reference)
    held.total, held.weight = torch.full((channels, 4, 4), reference + drift_value) * 8, 8.
    return held


def test_null_loss_masks_terminal_flow_and_pulls_back_by_the_drift():
    prediction = torch.zeros(2, 2, 8, 8, requires_grad=True)
    target = torch.ones(2, 2, 8, 8)
    ramp = torch.tensor([0., 1.])
    torch.testing.assert_close(null_branch_loss(prediction, target, ramp, None), torch.tensor([1., 0.]))
    correction = torch.full((2, 2, 8, 8), .5)
    loss = null_branch_loss(prediction, target, ramp, correction)
    grad, = torch.autograd.grad(loss.sum(), prediction)
    torch.testing.assert_close(grad[0], torch.full_like(grad[0], -2 / 128))
    torch.testing.assert_close(grad[1], torch.full_like(grad[1], -2 * .5 / 128))


def test_reference_capture_then_drift_and_velocity_correction():
    held = NullPriorHold(settings(ON))
    sigma = torch.ones(2)
    for _ in range(2):
        held.observe(torch.full((2, 2, 8, 8), 3.), sigma)
    assert held.reference is not None and torch.equal(held.drift(), torch.zeros(2, 4, 4))
    ramp, correction = held.terms(torch.tensor([.5, 1.]), torch.tensor([.5, .8]), (2, 2, 8, 8))
    torch.testing.assert_close(ramp, torch.tensor([0., 1.]))
    assert float(correction.abs().max()) == 0
    for _ in range(200):
        held.observe(torch.full((2, 2, 8, 8), 4.), sigma)
    torch.testing.assert_close(held.drift(), torch.ones(2, 4, 4), atol=1e-3, rtol=0)
    _, correction = held.terms(torch.ones(1), torch.tensor([.5]), (1, 2, 8, 8))
    torch.testing.assert_close(correction, torch.full((1, 2, 8, 8), 2.), atol=2e-3, rtol=0)


def test_rows_below_the_ramp_are_neither_observed_nor_held():
    held = NullPriorHold(settings(ON))
    held.observe(torch.ones(3, 2, 8, 8), torch.tensor([.1, .5, .9]))
    assert held.rows == 0 and held.capture_total is None


def test_pairs_hold_only_empty_caption_branches():
    torch.manual_seed(0)
    prediction, target = torch.randn(3, 2, 4, 4), torch.randn(3, 2, 4, 4)
    conditional, unconditional = torch.randn(2, 2, 4, 4), torch.randn(2, 2, 4, 4)
    pair = (torch.tensor([0, 1]), conditional, unconditional)
    dropped = torch.tensor([True, False, False])
    plain = paired_flow_losses(prediction, target, pair, .1, dropped=dropped)
    hold = (torch.ones(3), torch.zeros(3, 2, 4, 4))
    held = paired_flow_losses(prediction, target, pair, .1, dropped=dropped, hold=hold)
    flow = lambda a, b: (a - b).square().flatten(1).mean(1)
    # Row 0 primary is empty (held to 0); row 1 keeps its conditional flow and holds its empty branch.
    torch.testing.assert_close(held[0], .9 * flow(conditional[0:1], target[0:1])[0])
    torch.testing.assert_close(held[1], .9 * flow(prediction[1:2], target[1:2])[0])
    torch.testing.assert_close(held[2], plain[2])
    torch.testing.assert_close(paired_flow_losses(prediction, target, pair, .1, dropped=dropped, hold=None), plain)


def test_state_roundtrip_and_grid_change_recaptures():
    held = hold_with(1., .5)
    state = held.state()
    same = NullPriorHold(settings(ON))
    same.restore(state)
    torch.testing.assert_close(same.drift(), held.drift())
    longer = NullPriorHold(settings({**ON, 'anima_null_prior_horizon': 64.}))
    longer.restore(state)
    torch.testing.assert_close(longer.drift(), held.drift())
    regrid = NullPriorHold(settings({**ON, 'anima_null_prior_grid': 8}))
    regrid.restore(state)
    assert regrid.reference is None


def test_resume_may_toggle_the_hold_and_settings_are_validated():
    def contract(config):
        return {'version': 1, 'settings': runtime(config).config, 'reference_sha256': 'r'}
    base = {'anima_mlp_constraint_enabled': True}
    legacy = contract(base)
    for key in list(legacy['settings']):
        if key.startswith('anima_null_prior_'):
            legacy['settings'].pop(key)
    assert _compatible_contract(legacy, contract({**base, **ON}))
    assert _compatible_contract(contract({**base, 'anima_terminal_mean_enabled': True}), contract({**base, **ON}))
    common = {'anima_experiment_reference_path': 'x.safetensors', **ON}
    for extra in ({'anima_null_prior_grid': 0}, {'anima_null_prior_reference_rows': .5},
                  {'anima_terminal_mean_enabled': True}, {'reconstruction_loss_weight': .1}):
        with pytest.raises(ValueError):
            validate({**common, **extra}, arch='anima', full=True)


def test_defaults_are_off_and_spec_matches():
    import yaml
    from api.routes import TrainingRunCreateRequest
    spec = yaml.safe_load((Path(__file__).resolve().parents[2] / 'openapi.yaml').read_text(encoding='utf-8'))
    properties = spec['components']['schemas']['TrainingRunCreateRequest']['properties']
    assert TRAINING_DEFAULTS['anima_null_prior_enabled'] is False
    for key in ON:
        assert TrainingRunCreateRequest.model_fields[key].default == TRAINING_DEFAULTS[key]
        assert properties[key]['default'] == TRAINING_DEFAULTS[key]


@pytest.mark.parametrize('count,halo', [(2, 0), (4, 2), (4, 20)])
def test_partition_loss_gradient_and_estimate_match_the_full_canvas(count, halo):
    config = dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=count, dit_partition_halo_tokens=halo,
        dit_partition_split_ratio_min=.3, dit_partition_split_ratio_max=.7, **ON)
    trainer = owner(config)
    held = hold_with(.2, .3)
    trainer._anima_experiments.null_prior = held
    before = (held.total.clone(), held.weight, held.rows)
    clean, noise, _, text, aux = inputs()
    sigma = torch.tensor([.05, .95, 1.])
    dropped = torch.tensor([True, True, False])
    plan = training_plan(trainer, clean)
    reference = copy.deepcopy(trainer.transformer)
    actual = backward_regions(trainer, clean=clean, noise=noise, sigma=sigma, prompt_embeds=text,
        anima_aux=aux, plan=plan, backward_scale=1., cfg_drop_mask=dropped)
    oracle = hold_with(.2, .3)
    canvas = (1 - sigma[:, None, None, None]) * clean + sigma[:, None, None, None] * noise
    prediction = stitched(reference, canvas, noise, sigma, text, plan)
    target = noise - clean
    ramp, correction = oracle.terms(sigma, sigma, target.shape)
    flow = (prediction - target).square().flatten(1).mean(1)
    expected = torch.where(dropped, null_branch_loss(prediction, target, ramp, correction), flow).mean()
    expected.backward()
    assert actual[1] == pytest.approx(float(expected.detach()), rel=2e-6, abs=2e-6)
    for name, parameter in trainer.transformer.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad, rtol=3e-6, atol=3e-6)
    oracle.total, oracle.weight, oracle.rows = before
    oracle.observe((canvas - sigma[:, None, None, None] * prediction.detach())[:2], sigma[:2])
    torch.testing.assert_close(held.total, oracle.total)
    assert held.rows == oracle.rows == 1
    assert 'anima_null_prior_drift_rms' in trainer.metrics


def test_full_frame_train_step_holds_dropped_rows(monkeypatch):
    from types import SimpleNamespace
    from torch import nn
    from core.training.ops import anima_ops
    import core.training.mnt as mnt

    class Gain(nn.Module):
        def __init__(self):
            super().__init__()
            self.gain = nn.Parameter(torch.tensor(.5))

        def forward(self, x, timesteps, context, padding_mask, target_input_ids, target_attention_mask,
                    source_attention_mask):
            return self.gain * x

    torch.manual_seed(1)
    latents, noise = torch.randn(3, 2, 8, 8), torch.randn(3, 2, 8, 8)
    monkeypatch.setattr(mnt, 'training_noise_like', lambda trainer, value: noise.clone())
    model = Gain()
    rt = runtime(ON)
    rt.null_prior = hold_with(.2, .3)
    trainer = SimpleNamespace(config={}, log_prefix='[test]', device=torch.device('cpu'), training_dtype=torch.float32,
        timestep_sampler=None, mixed_precision=False, transformer=model, transformer_original=model,
        reconstruction_loss_weight=0., tread_config=None, block_skip_config=None, blockskip_config=None,
        _anima_experiments=rt, log_extra_metric=lambda *a: None)
    sigma = torch.tensor([.05, .95, 1.])
    dropped = torch.tensor([True, True, False])
    aux = {k: torch.ones(3, 5, dtype=torch.long) for k in ('source_mask', 't5_input_ids', 't5_attn_mask')}
    loss, _, _ = anima_ops.train_step(trainer, latents=latents, prompt_embeds=torch.zeros(3, 5, 8), anima_aux=aux,
                                      timesteps=sigma, cfg_drop_mask=dropped)
    view = sigma[:, None, None, None]
    noisy = (1 - view) * latents + view * noise
    prediction = .5 * noisy
    oracle = hold_with(.2, .3)
    ramp, correction = oracle.terms(sigma, sigma, latents.shape)
    flow = (prediction - (noise - latents)).square().flatten(1).mean(1)
    expected = torch.where(dropped, null_branch_loss(prediction, noise - latents, ramp, correction), flow).mean()
    torch.testing.assert_close(loss.detach(), expected)
    assert rt.null_prior.rows == 1
