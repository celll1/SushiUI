"""CPU contracts for the terminal low-frequency CFG pair objective."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None

from core.training.anima_experiments import (
    PairConditioning, PartitionPenalty, _compatible_contract, hinge, paired_loss, prepare_pairs, terminal_cap,
    terminal_penalty,
)
from tests.anima_experiments_test import runtime

TERMINAL = {'anima_cfg_penalty_enabled': True, 'anima_cfg_penalty_weight': 1.0, 'anima_cfg_pair_probability': 1.0,
            'anima_cfg_penalty_mode': 'terminal_lowfreq', 'anima_cfg_penalty_sigma_min': 0.9,
            'anima_cfg_penalty_pool': 2, 'anima_cfg_penalty_gap_cap': 0.1}


def test_only_the_empty_caption_branch_receives_the_terminal_penalty():
    c = torch.zeros(2, 1, 4, 4, requires_grad=True)
    u = torch.ones(2, 1, 4, 4, requires_grad=True)
    sigma = torch.tensor([1.0, 0.95])
    loss, rms = terminal_penalty(c, u, sigma, probability=1, full_batch=2, config=runtime(TERMINAL).config)
    grad_c, grad_u = torch.autograd.grad(loss, (c, u), allow_unused=True)
    assert grad_c is None and grad_u.abs().sum() > 0
    torch.testing.assert_close(rms, sigma)
    # Ramp: sigma 1 counts fully, sigma 0.95 half; excess (rms/cap - 1).
    torch.testing.assert_close(loss, torch.tensor((1 * 9.0 ** 2 + .5 * 8.5 ** 2) / 2))


def test_gap_below_cap_and_sigma_at_ramp_start_are_inactive():
    c = torch.zeros(1, 1, 4, 4)
    config = runtime(TERMINAL).config
    loss, _ = terminal_penalty(c, c + .05, torch.tensor([1.0]), probability=1, full_batch=1, config=config)
    assert float(loss) == 0
    loss, _ = terminal_penalty(c, c + 1, torch.tensor([0.9]), probability=1, full_batch=1, config=config)
    assert float(loss) == 0


def test_pairs_are_drawn_only_at_or_above_the_minimum_sigma():
    trainer = SimpleNamespace(_anima_experiments=runtime(TERMINAL),
        _guidance_null_encoding=(torch.zeros(512, 3), {k: torch.ones(512, dtype=torch.long)
            for k in ('source_mask', 't5_input_ids', 't5_attn_mask')}))
    text = torch.ones(3, 512, 3)
    aux = {k: torch.ones(3, 512, dtype=torch.long) for k in ('source_mask', 't5_input_ids', 't5_attn_mask')}
    pairing = prepare_pairs(trainer, text, aux, None, torch.tensor([0.5, 0.9, 0.99]))
    assert pairing.indices.tolist() == [1, 2]
    torch.testing.assert_close(pairing.sigma, torch.tensor([0.9, 0.99]))
    with pytest.raises(ValueError, match='per-image sigma'):
        prepare_pairs(trainer, text, aux, None)


def test_paired_loss_uses_the_selected_rows_sigma():
    rt = runtime(TERMINAL)
    trainer = SimpleNamespace(_anima_experiments=rt, cfg_null_drop_rate=lambda: .1)
    c = torch.zeros(1, 1, 4, 4)
    u = torch.ones(1, 1, 4, 4, requires_grad=True)
    target = torch.zeros(2, 1, 4, 4)
    prediction = torch.zeros(2, 1, 4, 4)
    loss = paired_loss(trainer, prediction, target, (torch.tensor([1]), c, u), torch.tensor([0.2, 1.0]))
    flow = .1 * 1.0 / 2  # null branch flow on the paired row, averaged over the batch
    torch.testing.assert_close(loss, torch.tensor(flow + 9.0 ** 2 / 2))


def test_partition_replay_matches_the_full_canvas_value_and_gradient():
    torch.manual_seed(0)
    c = torch.randn(1, 2, 4, 8)
    u = torch.randn(1, 2, 4, 8, requires_grad=True)
    sigma = torch.tensor([0.97])
    for extra in ({}, {'anima_cfg_penalty_hinge': 'huber', 'anima_cfg_penalty_huber_delta': .5,
                       'anima_cfg_penalty_gap_cap_terminal': .3}):
        rt = runtime({**TERMINAL, **extra})
        trainer = SimpleNamespace(_anima_experiments=rt, log_extra_metric=lambda *a: None)
        expected, _ = terminal_penalty(c, u, sigma, probability=1, full_batch=1, config=rt.config)
        pairing = PairConditioning(torch.tensor([0]), torch.zeros(1, dtype=torch.bool), torch.zeros(2, 1, 1), {}, sigma)
        cap = PartitionPenalty(trainer, pairing, 1)
        halves = ((slice(None), slice(0, 4)), (slice(None), slice(4, 8)))
        for rows, cols in halves:
            cap.observe(c[..., rows, cols], u[..., rows, cols].detach(), .5)
        cap.finalize()
        total = sum(cap.region_loss(c[..., r, k], u[..., r, k], .5) for r, k in halves)
        torch.testing.assert_close(total, expected)
        torch.testing.assert_close(torch.autograd.grad(total, u)[0],
                                   torch.autograd.grad(expected, u)[0])


def test_resume_accepts_legacy_contracts_and_only_the_terminal_switch():
    def contract(config):
        return {'version': 1, 'settings': runtime(config).config, 'reference_sha256': 'r'}
    legacy_config = {'anima_cfg_penalty_enabled': True, 'anima_cfg_penalty_weight': .001}
    legacy = contract(legacy_config)
    for key in ('anima_cfg_penalty_mode', 'anima_cfg_penalty_sigma_min', 'anima_cfg_penalty_pool',
                'anima_cfg_penalty_gap_cap', 'anima_cfg_penalty_gap_cap_terminal', 'anima_cfg_penalty_hinge',
                'anima_cfg_penalty_huber_delta'):
        legacy['settings'].pop(key)
    assert _compatible_contract(legacy, contract(legacy_config))
    assert _compatible_contract(legacy, contract(TERMINAL))
    assert _compatible_contract(contract(TERMINAL), contract({**TERMINAL, 'anima_cfg_penalty_weight': .2}))
    assert not _compatible_contract(contract(TERMINAL), contract(legacy_config))
    assert not _compatible_contract(legacy, contract({**TERMINAL, 'anima_input_jitter_mode': 'mismatch',
                                                      'anima_input_jitter_strength': .1}))


def test_huber_hinge_is_continuous_and_bounds_the_slope():
    config = runtime({**TERMINAL, 'anima_cfg_penalty_hinge': 'huber', 'anima_cfg_penalty_huber_delta': 1.0}).config
    excess = torch.tensor([0.0, 0.5, 1.0, 3.0, 30.0])
    value, slope = hinge(excess, config)
    torch.testing.assert_close(value, torch.tensor([0.0, 0.25, 1.0, 5.0, 59.0]))
    torch.testing.assert_close(slope, torch.tensor([0.0, 1.0, 2.0, 2.0, 2.0]))
    squared, _ = hinge(excess, runtime(TERMINAL).config)
    torch.testing.assert_close(squared, excess.square())


def test_gap_cap_interpolates_toward_sigma_one():
    config = runtime({**TERMINAL, 'anima_cfg_penalty_gap_cap_terminal': 0.5}).config
    torch.testing.assert_close(terminal_cap(torch.tensor([0.5, 0.9, 0.95, 1.0]), config),
                               torch.tensor([0.1, 0.1, 0.3, 0.5]))
    torch.testing.assert_close(terminal_cap(torch.tensor([1.0]), runtime(TERMINAL).config), torch.tensor([0.1]))
