"""The opt-in loss comparison changes only the intended per-sample weighting."""
import torch
from torch.nn import functional as F

from examples.anima_clean_velocity_control import LossControl, make_plan


def test_positive_sigma_matches_velocity_value_and_gradient():
    sigma = torch.tensor([1/64, .125, .5, 1.], dtype=torch.float64)
    clean = torch.randn(4, 3, 2, 2, dtype=torch.float64)
    noise = torch.randn_like(clean)
    state = (1-sigma[:, None, None, None])*clean+sigma[:, None, None, None]*noise
    q = torch.randn_like(clean, requires_grad=True)
    direct = ((state-q)/sigma[:, None, None, None]-(noise-clean)).square().mean()
    control = LossControl(F, sigma, 'velocity', 1/64)
    weighted = control.mse_loss(q, clean, reduction='none').mean()
    torch.testing.assert_close(weighted, direct)
    torch.testing.assert_close(torch.autograd.grad(weighted, q, retain_graph=True)[0],
                               torch.autograd.grad(direct, q)[0])


def test_zero_and_near_zero_sigma_use_finite_capped_clean_regression():
    sigma = torch.tensor([0., 1e-5, 1/128, 1/64])
    q = torch.ones(4, 1, 2, 2, requires_grad=True)
    control = LossControl(F, sigma, 'velocity', 1/64)
    loss = control.mse_loss(q, torch.zeros_like(q), reduction='none').mean()
    loss.backward()
    assert loss.item() == 4096 and torch.isfinite(q.grad).all()
    assert torch.equal(control.weights, torch.full_like(sigma, 4096))


def test_clean_arm_and_scalar_diagnostics_are_unchanged():
    q = torch.randn(4, 2, 3, 3)
    target = torch.randn_like(q)
    for mode in ('clean', 'velocity'):
        control = LossControl(F, torch.full((4,), .125), mode, 1/64)
        actual = control.mse_loss(q, target, reduction='none')
        expected = F.mse_loss(q, target, reduction='none')
        torch.testing.assert_close(actual, expected if mode == 'clean' else expected*64)
        torch.testing.assert_close(control.mse_loss(q, target), F.mse_loss(q, target))
        assert control.calls == 1


def test_data_noise_and_timestep_plan_is_identical_across_arms():
    first = make_plan(1000, 8, 4)
    assert first == make_plan(1000, 8, 4)
    assert len({row['noise_seed'] for row in first}) == 1000
    assert all(len(row['indices']) == 4 and all(0 <= t < 1 for t in row['sigma']) for row in first)
    assert all(sorted(first[i]['indices']+first[i+1]['indices']) == list(range(8))
               for i in range(0, 1000, 2))
