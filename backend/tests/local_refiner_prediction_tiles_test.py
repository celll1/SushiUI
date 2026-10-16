"""Prediction units and exact local halos, independent of a host architecture."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from core.models.components.local_refiner import PredictionPort, StepSpec, create_refiner
from local_latent_refiner_test import spec


@pytest.mark.parametrize("kind,process,target,sign", [
    ("epsilon", "ddpm", "epsilon", None), ("epsilon", "flow", "epsilon", None),
    ("vp_v", "ddpm", "velocity", "eps_minus_x0"), ("eps_minus_x0", "flow", "velocity", "eps_minus_x0"),
    ("x0_minus_eps", "flow", "velocity", "x0_minus_eps"), ("x0", "ddpm", "sample", None),
    ("x0", "flow", "sample", None),
])
def test_refined_prediction_keeps_loss_units_and_production_x0_recovery(kind, process, target, sign):
    from core.training.ops.x0_recovery import predict_x0
    torch.manual_seed(31)
    clock = StepSpec(("alpha", "sigma"), "explicit_corruption_coefficients")
    module = create_refiner(replace(spec(), prediction=PredictionPort(kind, clock)), seed=5)
    clean, noise = torch.randn(2, 4, 10, 14), torch.randn(2, 4, 10, 14)
    sigma = torch.tensor([.3, .8])
    alpha = (1-sigma.square()).sqrt() if process == "ddpm" else 1-sigma
    a, s = alpha[:, None, None, None], sigma[:, None, None, None]
    x = a*clean+s*noise
    desired = {"epsilon": noise, "vp_v": a*noise-s*clean, "eps_minus_x0": noise-clean,
               "x0_minus_eps": clean-noise, "x0": clean}[kind]
    base, hidden = desired+.1, torch.randn(2, 5, 7, 6)
    step = torch.stack((alpha, sigma), 1)
    assert torch.equal(module.predict(x, base, hidden, step), base)
    optimizer = torch.optim.AdamW(module.parameters(), lr=.001)
    (module.predict(x, base, hidden, step)-desired).square().mean().backward()
    optimizer.step(); optimizer.zero_grad()
    refined = module.predict(x, base, hidden, step)
    assert not torch.equal(refined, base)
    scheduler = SimpleNamespace(alphas_cumprod=alpha.square())
    time = torch.arange(2) if process == "ddpm" else sigma
    recovered = predict_x0(process, target, x, refined, time, scheduler, velocity_sign=sign)
    expected = ((x-s*refined)/a if kind == "epsilon" else a*x-s*refined if kind == "vp_v"
                else x-s*refined if kind == "eps_minus_x0" else x+s*refined if kind == "x0_minus_eps" else refined)
    torch.testing.assert_close(recovered, expected)
    (refined-desired).square().mean().backward()
    assert module.context_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", ["epsilon", "vp_v", "eps_minus_x0", "x0_minus_eps", "x0", "affine_residual"])
def test_native_endpoints_and_affine_zero_gain_are_finite(kind):
    port = PredictionPort(kind, StepSpec(("a", "s"), "explicit"), "affine" if kind == "affine_residual" else "identity")
    module = create_refiner(replace(spec(1), prediction=port), seed=3)
    torch.nn.init.normal_(module.out.weight, std=.03)
    x, q, h = torch.randn(2, 4, 16), torch.randn(2, 4, 16), torch.randn(2, 8, 6)
    kwargs = dict(skip=torch.ones(2), gain=torch.tensor([0., .7])) if kind == "affine_residual" else {}
    value = module.predict(x, q, h, torch.tensor([[1., 0.], [0., 1.]]), **kwargs)
    assert torch.isfinite(value).all()
    if kwargs:
        assert torch.equal(value[0], x[0])
        value.sum().backward()
        with pytest.raises(ValueError, match="finite"):
            module.predict(x, q, h, torch.ones(2, 2), skip=torch.ones(2), gain=torch.tensor([float("nan"), 1.]))


def test_x0_port_keeps_reverse_clock_noise_scale_and_weighted_velocity_loss_outside_branch():
    port = PredictionPort("x0", StepSpec(("model_t", "noise_scale"), "t1_clean_scaled_noise"))
    module = create_refiner(replace(spec(), prediction=port), seed=37)
    torch.nn.init.normal_(module.out.weight, std=.02)
    clean, noise, h = torch.randn(3, 4, 12, 16), torch.randn(3, 4, 12, 16), torch.randn(3, 6, 8, 6)
    t, scale = torch.tensor([0., .4, 1.]), torch.tensor([1.7, 1.3, 2.])
    a, s = t[:, None, None, None], (scale*(1-t))[:, None, None, None]
    x = a*clean+s*noise
    pred = module.predict(x, clean+.1, h, torch.stack((t, scale), 1), tile_shape=(4, 6))
    denominator = (1-t).clamp_min(.05)[:, None, None, None]
    loss = ((pred-x)/denominator-(clean-x)/denominator).square().mean()
    loss.backward()
    torch.testing.assert_close((pred-x)/denominator,
                               (module.predict(x, clean+.1, h, torch.stack((t, scale), 1))-x)/denominator)
    assert torch.isfinite(pred).all() and module.out.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("d,patch,grid,tile", [
    (1, (3,), (57,), (9,)), (2, (2, 3), (26, 36), (6, 9)),
    (3, (1, 2, 3), (7, 14, 24), (3, 4, 9)),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tiled_nonzero_branch_matches_fixed_full_context_with_ragged_mask(d, patch, grid, tile, dtype):
    s = replace(spec(d), patch=patch)
    module = create_refiner(s, seed=19)
    torch.nn.init.normal_(module.out.weight, std=.1)
    x, q = torch.randn(2, 4, *grid).to(dtype), torch.randn(2, 4, *grid).to(dtype)
    h = torch.randn(2, *(n//p for n, p in zip(grid, patch)), 6).to(dtype)
    mask = torch.ones(2, 1, *grid, dtype=torch.bool)
    mask[1, ..., -3:] = False
    step = torch.tensor([[.2], [.8]])
    with torch.no_grad():
        expected = module.predict(x, q, h, step, mask)
        actual = module.predict(x, q, h, step, mask, tile_shape=tile)
    torch.testing.assert_close(actual, expected, rtol=2e-5 if dtype == torch.float32 else .008,
                               atol=2e-6 if dtype == torch.float32 else .008)
    assert torch.equal(actual[1, ..., -3:], q[1, ..., -3:])
    assert not torch.equal(expected, q)


def test_tiled_causal_halo_and_cancellation():
    module = create_refiner(spec(1, causal=True), seed=27)
    torch.nn.init.normal_(module.out.weight, std=.1)
    x, q, h = torch.randn(2, 4, 35), torch.randn(2, 4, 35), torch.randn(2, 35, 6)
    step = torch.rand(2, 1)
    full = module.predict(x, q, h, step)
    tiled = module.predict(x, q, h, step, tile_shape=(5,))
    torch.testing.assert_close(tiled, full)
    changed = x.clone(); changed[..., 18:] += 30
    torch.testing.assert_close(module.predict(changed, q, h, step, tile_shape=(5,))[..., :18], tiled[..., :18])
    with pytest.raises(ValueError, match="patch-aligned"):
        module.predict(x, q, h, step, tile_shape=(0,))
    def cancel():
        raise InterruptedError("cancelled")
    with pytest.raises(InterruptedError):
        module.predict(x, q, h, step, tile_shape=(5,), cancelled=cancel)
