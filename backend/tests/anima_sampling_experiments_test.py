"""Analytic ODE and compute-budget checks for the offline experiment engine."""
import importlib.util
import math
from pathlib import Path
import sys

import pytest
import torch

path = Path(__file__).resolve().parents[2]/'tools'/'anima_sampling_experiments.py'
spec = importlib.util.spec_from_file_location('anima_sampling_experiments', path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def integrate(steps, method, budget, function):
    scheduler = mod.BoundedScheduler(mod.shifted_grid(steps, 3.), method, budget,
                                     indices=tuple(range(steps)))
    scheduler.set_timesteps(steps, 'cpu')
    calls = []
    def evaluate(x, sigma):
        calls.append(float(sigma))
        return function(x, sigma)
    scheduler.evaluate = evaluate
    x = torch.ones(1, 1, 2, 3)
    for i in range(steps):
        x = scheduler.step(function(x, scheduler.sigmas[i]), i, x)
    return x, scheduler, calls


@pytest.mark.parametrize('method', ['euler','heun','midpoint','history'])
def test_constant_velocity_and_budget(method):
    x, s, calls = integrate(36, method, 2, lambda x,t: torch.full_like(x, .75))
    torch.testing.assert_close(x, torch.full_like(x, .25), rtol=0, atol=1e-6)
    assert len(calls) == s.extra_evaluations == (2 if method in ('heun','midpoint') else 0)
    s.set_timesteps(36, 'cpu')
    assert s.extra_evaluations == 0 and s.previous_v is None and s.records == []


@pytest.mark.parametrize('method', ['heun','midpoint'])
def test_second_order_on_linear_ode(method):
    errors = []
    for n in (18, 36):
        x, s, calls = integrate(n, method, n, lambda x,t: x)
        assert len(calls) == n
        errors.append(abs(x.flatten()[0].item()-math.exp(-1)))
    assert errors[1] < errors[0]/3.5


def test_zero_budget_is_bitwise_euler():
    grid = mod.shifted_grid(36, 3.)
    s = mod.BoundedScheduler(grid, 'heun', 0, indices=(0,3))
    s.set_timesteps(36, 'cpu')
    x = torch.linspace(-1,1,120).reshape(1,4,1,5,6)
    oracle = x.clone()
    for i in range(36):
        v = x.square()*.1+s.sigmas[i]
        oracle = oracle+(grid[i+1]-grid[i])*v
        x = s.step(v, i, x)
        assert torch.equal(x, oracle)


def test_splice_matches_shared_sigma_and_is_monotonic():
    a, b = mod.shifted_grid(36,1.), mod.shifted_grid(36,3.)
    grid = mod.splice_grid(a,b,.75)
    assert len(grid)-1 == 27
    torch.testing.assert_close(grid[:10], a[:10], rtol=0, atol=1e-7)
    torch.testing.assert_close(grid[9:], b[18:], rtol=0, atol=1e-7)
    assert (grid[:-1] > grid[1:]).all()


@pytest.mark.parametrize('mode,options', [
    ('bandlimit', dict(kernel=9,start=.9,end=.4,initial_high=.1)),
    ('ema', dict(tau=.04, initial_interval=.01,release_sigma=.3)),
    ('pressure', dict(ratio=1.,local=True)),
    ('notch', dict(low=.4,high=.9,scale=1.)),
])
def test_unit_guidance_preserves_conditional_in_bfloat16(mode, options):
    g = torch.Generator().manual_seed(41)
    c, n = [torch.randn(2,4,1,12,10,generator=g).bfloat16() for _ in range(2)]
    update = mod.GuidanceUpdate(mode, options)
    assert torch.equal(update(c,n,1.,.9), c.float())


def test_bandlimit_preserves_conditional_and_constant_extra_correction():
    c = torch.randn(1,4,1,12,10)
    n = c-0.03
    update = mod.GuidanceUpdate('bandlimit', dict(kernel=9,start=.9,end=.4,initial_high=0.))
    torch.testing.assert_close(update(c,n,7.5,1.), c+6.5*(c-n), rtol=0, atol=1e-6)
    torch.testing.assert_close(update(c,n,7.5,.1), c+6.5*(c-n), rtol=0, atol=1e-6)


def test_adaptive_corrector_has_hard_budget():
    s = mod.BoundedScheduler(mod.shifted_grid(36,3.), 'heun', 2,
                            adaptive_window=(.2,.99), relative_error=1e-10)
    s.set_timesteps(36,'cpu')
    s.evaluate = lambda x,t: x*2+t
    x = torch.ones(1,2,1,3,4)
    for i in range(36):
        x = s.step(x*2+s.sigmas[i], i, x)
    assert s.extra_evaluations == 2
    assert sum(r['corrected'] for r in s.records) == 2
    assert x.isfinite().all()


@pytest.mark.parametrize('kind',['mean','lowpass'])
def test_filtered_corrector_preserves_uniform_field_second_order(kind):
    s = mod.BoundedScheduler(mod.shifted_grid(36,3.),'midpoint',36,
                            indices=tuple(range(36)),correction_filter=kind)
    s.set_timesteps(36,'cpu')
    s.evaluate = lambda x,t:x
    x = torch.ones(1,2,1,12,10)
    for i in range(36):
        x=s.step(x,i,x)
    assert abs(float(x.mean())-math.exp(-1)) < .00015


def test_mean_corrector_does_not_inject_spatial_pattern():
    s = mod.BoundedScheduler(mod.shifted_grid(1,1.),'midpoint',1,indices=(0,),correction_filter='mean')
    s.set_timesteps(1,'cpu')
    pattern = torch.arange(24).reshape(1,1,1,4,6).float()
    s.evaluate = lambda x,t:pattern
    x = torch.zeros_like(pattern)
    y = s.step(torch.zeros_like(x),0,x)
    torch.testing.assert_close(y, -pattern.mean().expand_as(y))


@pytest.mark.parametrize('kernel',[True,0,2,-1])
def test_invalid_spatial_filter_is_rejected(kernel):
    with pytest.raises(ValueError):
        mod.spatial_lowpass(torch.ones(1,2,3,4),kernel)


def test_ancestral_update_preserves_gaussian_marginal_for_oracle_field():
    s = mod.BoundedScheduler(torch.tensor([1.,.5,0.]),'euler',0,ancestral_eta=.7,noise_seed=581)
    s.set_timesteps(2,'cpu')
    noise = torch.randn(1,1,1,320,320,generator=torch.Generator().manual_seed(96))
    clean = torch.full_like(noise,1.25)
    global_state = torch.random.get_rng_state().clone()
    updated = s.step(noise-clean,0,noise)
    assert torch.equal(global_state,torch.random.get_rng_state())
    assert abs(float(updated.mean())-.625) < .006
    assert abs(float(updated.var())-.25) < .004
    s.set_timesteps(2,'cpu')
    assert torch.equal(updated,s.step(noise-clean,0,noise))
    # The terminal interval must be deterministic.
    assert s.step(torch.ones_like(updated),1,updated).equal(updated-.5)
    assert s.records[-1]['sigma_up'] == 0.


def test_zero_ancestral_eta_leaves_euler_bitwise_unchanged():
    grid = mod.shifted_grid(36,3.)
    a = mod.BoundedScheduler(grid,'euler',0,ancestral_eta=0.,noise_seed=1)
    b = mod.BoundedScheduler(grid,'euler',0,ancestral_eta=0.,noise_seed=88)
    for s in (a,b):s.set_timesteps(36,'cpu')
    x = torch.randn(1,2,1,5,6)
    for i in range(36):
        y = a.step(x*.2,i,x)
        assert torch.equal(y,b.step(x*.2,i,x))
        x=y


def test_channelwise_x0_moment_control_preserves_conditional_moments():
    generator = torch.Generator().manual_seed(41)
    x,c,n = [torch.randn(2,4,1,10,12,generator=generator) for _ in range(3)]
    update = mod.GuidanceUpdate('x0_moments',dict(strength=1.))
    result = x-.8*update(c,n,7.5,.8,sample=x)
    target = x-.8*c
    torch.testing.assert_close(result.mean((-2,-1)),target.mean((-2,-1)),atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(result.std((-2,-1)),target.std((-2,-1)),atol=1e-6,rtol=1e-5)
    assert torch.equal(update(c,n,1.,.8,sample=x),c)


def test_velocity_projection_is_orthogonal_to_conditional_velocity():
    generator = torch.Generator().manual_seed(42)
    c,n = [torch.randn(2,4,1,10,12,generator=generator) for _ in range(2)]
    update = mod.GuidanceUpdate('orthogonal',dict(strength=1.,channelwise=False))
    result = update(c,n,7.5,.8)-c
    torch.testing.assert_close((result*c).sum((1,2,3,4)),torch.zeros(2),atol=2e-4,rtol=0)


def test_weak_model_block_patches_restore_after_success_and_failure():
    blocks = torch.nn.ModuleList([torch.nn.Linear(3,3,bias=False) for _ in range(3)])
    for b in blocks:b.weight.data.fill_(.25)
    x = torch.ones(2,3)
    reference = blocks[1](x).clone()
    with mod.skip_blocks(blocks,[1]):
        assert torch.equal(blocks[1](x),x)
        assert torch.equal(blocks[0](x),reference)
    assert torch.equal(blocks[1](x),reference)
    with pytest.raises(RuntimeError):
        with mod.skip_blocks(blocks,[1]):
            raise RuntimeError('trial evaluator failed')
    assert torch.equal(blocks[1](x),reference)


@pytest.mark.parametrize('indices',[[True],[1.5],[4],[1,1]])
def test_invalid_weak_model_blocks_rejected_without_mutation(indices):
    blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
    with pytest.raises(ValueError):
        with mod.skip_blocks(blocks,indices):pass
    assert all('forward' not in b.__dict__ for b in blocks)
