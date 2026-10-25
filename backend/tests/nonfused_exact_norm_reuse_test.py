"""Ordinary clipping reuses the exact reduced norm without changing fused sums."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from core.training.base_trainer import BaseTrainer
from core.training.optimizers import fused_grad_norm as norms
from core.training.optimizers.fused_grad_clip import FusedGradClipper


def test_repeated_observations_keep_original_fused_sum_semantics():
    p = torch.nn.Parameter(torch.zeros(7))
    accumulator = norms.FusedGradNormAccumulator(keep_raw_norms=True)
    accumulator.begin_step(True)
    p.grad = torch.arange(7, dtype=torch.float32)
    accumulator.record(p)
    first = accumulator.squared(p).clone()
    assert torch.equal(accumulator.raw_norm(p), norms.gradient_norm(p.grad))
    p.grad.mul_(2)
    accumulator.record(p)
    assert accumulator.raw_norm(p) is None
    assert torch.equal(accumulator.squared(p), first * 5)
    accumulator.begin_step(False)
    assert accumulator.raw_norm(p) is None and not accumulator.has(p)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("monitor", [False, True])
def test_clip_gradients_scales_and_summary_match_reference(dtype, monitor):
    torch.manual_seed(73)
    reference = [torch.nn.Parameter(torch.zeros(31, dtype=dtype)), torch.nn.Parameter(torch.zeros(7, dtype=dtype))]
    candidate = [torch.nn.Parameter(p.detach().clone()) for p in reference]
    old = FusedGradClipper(8., warmup_steps=1, monitor_only=monitor)
    new = FusedGradClipper(8., warmup_steps=1, monitor_only=monitor)
    optimizer = SimpleNamespace()
    for step, factor in enumerate([1., 2., 20000., 0., 0.1, 3.]):
        accumulator = norms.FusedGradNormAccumulator(keep_raw_norms=not monitor)
        accumulator.begin_step(True)
        for a, b in zip(reference, candidate):
            a.grad = (torch.randn_like(a) * factor) if step != 3 else torch.zeros_like(a)
            b.grad = a.grad.clone()
            accumulator.record(b)
        norms.attach_grad_norm_accumulator(optimizer, accumulator)
        for a, b in zip(reference, candidate):
            old.clip(a)
            new.clip(b, optimizer)
            if not monitor:
                assert torch.equal(a.grad, b.grad)
                assert torch.equal(old._scale[id(a)], new._scale[id(b)])
        if not monitor:
            for a, b in zip(reference, candidate):
                assert old._seen[id(a)] == new._seen[id(b)]
        old.take_step_summary();new.take_step_summary()


def test_trainer_reuses_one_norm_reduction_and_detaches_after_clip(monkeypatch):
    p = torch.nn.Parameter(torch.ones(9))
    p.grad = torch.arange(9, dtype=torch.float32)
    optimizer = torch.optim.SGD([p], lr=0.01)
    owner = SimpleNamespace(optimizer=optimizer, optimizers=None, lora_layers={},
        _grad_norm_entry_cache=((p, "unet"),), log_prefix="[test]", use_fused_backward=False,
        fused_optimizer_groups=None, _fused_grad_clipper=FusedGradClipper(8., warmup_steps=0))
    calls = []
    original = norms.gradient_norm
    monkeypatch.setattr(norms, "gradient_norm", lambda grad: (calls.append(grad), original(grad))[1])
    value = BaseTrainer._calculate_grad_norms(owner)
    assert value[0] > 0 and len(calls) == 1
    BaseTrainer._clip_nonfused_parameters(owner)
    assert len(calls) == 1
    assert norms.get_grad_norm_accumulator(optimizer) is None
    p.grad.fill_(float("nan"))
    BaseTrainer._calculate_grad_norms(owner)
    assert norms.get_grad_norm_accumulator(optimizer) is None
