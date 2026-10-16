"""Numerical contracts of the architecture-neutral target-grid branch."""
from dataclasses import replace
from pathlib import Path
import itertools
import json
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.models.components.local_refiner import (
    CodecGridSpec, StepSpec, PredictionPort, RefinerSpec, LocalLatentRefiner,
    create_refiner, manifest_entry, read_manifest, METADATA_KEY,
)


def spec(d=2, *, causal=False, channels=4, width=8):
    return RefinerSpec(
        grid=CodecGridSpec(channels, tuple(f"axis{i}" for i in range(d)), "source", "target", "digest", "identity", "test"),
        prediction=PredictionPort("eps_minus_x0", StepSpec(("sigma",), "clean_zero")),
        profile="test", feature_tap="last", feature_width=6, patch=(1 if causal else 2,)*d,
        width=width, depth=2, kernel=(3,)*d, causal_axis=0 if causal else None)


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_attach_identity_and_fp32_weights_survive_dtype_conversion(d, dtype):
    s = spec(d)
    model = create_refiner(s, seed=17)
    saved = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.to(dtype=dtype)
    for name, parameter in model.named_parameters():
        assert parameter.dtype == torch.float32
        assert torch.equal(parameter, saved[name])
    x, q = torch.randn((2, 4, *((4,)*d)), dtype=dtype), torch.randn((2, 4, *((4,)*d)), dtype=dtype)
    h = torch.randn((2, *((2,)*d), 6), dtype=dtype)
    out = model(x, q, h, torch.tensor([[0.], [1.]]))
    assert torch.equal(out, q)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("d,patch", [(1, (3,)), (2, (2, 3)), (3, (1, 2, 3))])
def test_context_phase_order_with_asymmetric_patches(d, patch):
    s = replace(spec(d), patch=patch)
    model = create_refiner(s, seed=1)
    with torch.no_grad():
        model.context_proj.weight.zero_()
        model.context_proj.bias.copy_(torch.arange(model.context_proj.bias.numel()))
    grid = tuple(2*p for p in patch)
    u = model.project_context(torch.ones((1, *((2,)*d), 6)), grid)
    phases = list(itertools.product(*(range(p) for p in patch)))
    for c in range(s.width):
        for phase, offsets in enumerate(phases):
            for index in itertools.product(range(2), repeat=d):
                where = tuple(i*p+r for i, p, r in zip(index, patch, offsets))
                assert u[(0, c, *where)] == c*len(phases)+phase


def test_output_then_context_gradients_and_checkpoint_equivalence():
    model = create_refiner(spec(), seed=7)
    x, q, h = torch.randn(2, 4, 4, 4), torch.randn(2, 4, 4, 4), torch.randn(2, 2, 2, 6)
    t = torch.tensor([[.2], [.8]])
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    model(x, q, h, t).square().mean().backward()
    assert model.out.weight.grad.abs().sum() > 0
    assert model.context_proj.weight.grad.abs().sum() == 0
    optimizer.step()
    optimizer.zero_grad()
    direct = model(x, q, h, t)
    direct.square().mean().backward()
    assert model.context_proj.weight.grad.abs().sum() > 0
    gradients = {n: p.grad.clone() for n, p in model.named_parameters()}
    optimizer.zero_grad()
    checkpointed = model(x, q, h, t, checkpoint_blocks=True)
    checkpointed.square().mean().backward()
    torch.testing.assert_close(direct, checkpointed, rtol=0, atol=0)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, gradients[name])


def test_causal_context_and_convolutions_do_not_read_future():
    model = create_refiner(spec(1, causal=True), seed=7)
    torch.nn.init.normal_(model.out.weight)
    x, q, h = torch.randn(2, 4, 12), torch.randn(2, 4, 12), torch.randn(2, 12, 6)
    t = torch.tensor([[.2], [.8]])
    first = model(x, q, h, t)
    x[..., 7:] += 9
    q[..., 7:] -= 11
    h[:, 7:] *= -3
    second = model(x, q, h, t)
    torch.testing.assert_close(first[..., :7], second[..., :7], rtol=0, atol=0)
    assert not torch.equal(first[..., 7:], second[..., 7:])


def test_masks_and_batches_remain_separate():
    model = create_refiner(spec(), seed=9)
    torch.nn.init.normal_(model.out.weight)
    x, q, h = torch.randn(2, 4, 6, 6), torch.randn(2, 4, 6, 6), torch.randn(2, 3, 3, 6)
    mask = torch.ones(2, 1, 6, 6, dtype=torch.bool)
    mask[..., -2:, :] = False
    t = torch.tensor([[.2], [.8]])
    first = model(x, q, h, t, mask)
    assert torch.equal(first[..., -2:, :], q[..., -2:, :])
    x[1] += 50
    h[1] += 10
    torch.testing.assert_close(first[0], model(x, q, h, t, mask)[0], rtol=0, atol=0)


def test_seed_does_not_advance_existing_rng_and_manifest_is_strict():
    torch.manual_seed(123)
    before = torch.get_rng_state()
    model = create_refiner(spec(), seed=27)
    assert torch.equal(before, torch.get_rng_state())
    prefix = "net.latent_detail_refiner."
    value = dict(version=1, minimum_reader="sushi_local_refiner_v1",
                 entries=[manifest_entry(spec(), prefix=prefix, seed=27)])
    metadata = {METADATA_KEY: json.dumps(value)}
    state = {prefix+k: v for k, v in model.state_dict().items()}
    assert read_manifest(metadata, state) == json.loads(json.dumps(value))
    for change in ("missing", "dtype", "shape", "nan", "extra", "undeclared"):
        broken = {k: v.clone() for k, v in state.items()}
        name = next(iter(broken))
        if change == "missing":
            broken.pop(name)
        elif change == "dtype":
            broken[name] = broken[name].bfloat16()
        elif change == "shape":
            broken[name] = broken[name][:-1]
        elif change == "nan":
            broken[name].fill_(float("nan"))
        elif change == "extra":
            broken[prefix+"extra"] = torch.ones(1)
        else:
            broken["other.latent_detail_refiner.extra"] = torch.ones(1)
        with pytest.raises(ValueError):
            read_manifest(metadata, broken)
    with pytest.raises(ValueError, match="no manifest"):
        read_manifest({}, state)


@pytest.mark.parametrize("kind", ["epsilon", "vp_v", "eps_minus_x0", "x0_minus_eps", "x0"])
def test_native_prediction_ports_do_not_change_units_or_endpoint_values(kind):
    port = PredictionPort(kind, StepSpec(("a", "s"), "declared"))
    x, q = torch.randn(2, 4, 3), torch.randn(2, 4, 3)
    assert port.assemble(x, q) is q


def test_affine_preconditioning_keeps_zero_gain_endpoint_without_division():
    port = PredictionPort("affine_residual", StepSpec(("sigma",), "declared"), "affine")
    x, q = torch.randn(2, 4, 3), torch.randn(2, 4, 3, requires_grad=True)
    out = port.assemble(x, q, skip=torch.tensor([1., .5]), gain=torch.tensor([0., .3]))
    assert torch.equal(out[0], x[0])
    out.sum().backward()
    assert q.grad[0].abs().sum() == 0 and q.grad[1].abs().sum() > 0


def test_rank_and_axis_declarations_are_enforced():
    assert spec(channels=10, width=3).width == 3
    with pytest.raises(ValueError, match="width"):
        spec(width=0)
    with pytest.raises(ValueError, match="future phases"):
        replace(spec(1, causal=True), patch=(2,))
    model = create_refiner(spec(), seed=1)
    with pytest.raises(ValueError, match="batch"):
        model(torch.randn(2, 4, 4, 4), torch.randn(2, 4, 4, 4), torch.randn(1, 2, 2, 6), torch.rand(2, 1))
