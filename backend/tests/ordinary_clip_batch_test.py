"""Exact batch algebra on CPU; the CUDA guard itself is tested unchanged."""
import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch
from core.training.optimizers import fused_grad_clip as module
from core.training.optimizers.fused_grad_norm import FusedGradNormAccumulator, attach_grad_norm_accumulator


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64, torch.bfloat16])
def test_batched_scalar_algebra_and_foreach_match_sequential_on_cpu(dtype):
    source = textwrap.dedent(inspect.getsource(module.FusedGradClipper.clip_many))
    namespace = dict(vars(module))
    exec(compile(source.replace("device.type != 'cuda'", "device.type != 'cpu'"), '<cpu-algebra>', 'exec'), namespace)
    fast = namespace['clip_many']
    reference = [torch.nn.Parameter(torch.zeros(n, dtype=dtype)) for n in (13, 4096, 7, 33)]
    candidate = [torch.nn.Parameter(p.detach().clone()) for p in reference]
    old, new = (module.FusedGradClipper(8., warmup_steps=2) for _ in range(2))
    for clipper, params in ((old,reference),(new,candidate)):
        clipper.name_parameters({id(p):str(i) for i,p in enumerate(params)})
    hits = []
    for number in range(10):
        acc = FusedGradNormAccumulator(keep_raw_norms=True);acc.begin_step(True);acc._ordinary_finite=True
        for i,(p,q) in enumerate(zip(reference,candidate)):
            torch.manual_seed(103+number+i)
            p.grad=torch.randn_like(p)*(20000. if number in (3,7) else 1.)
            if number in (0,4):p.grad.zero_()
            if number==5 and i==2:p.grad=None
            q.grad=None if p.grad is None else p.grad.clone();acc.record(q)
        owner=SimpleNamespace();attach_grad_norm_accumulator(owner,acc)
        handled=fast(new,candidate,owner);hits.append(handled)
        for p,q in zip(reference,candidate):
            old.clip(p)
            if not handled:new.clip(q,owner)
            if p.grad is not None:assert torch.equal(p.grad,q.grad)
            if id(p) in old._scale:
                assert torch.equal(old._scale[id(p)],new._scale[id(q)])
                assert old._seen[id(p)]==new._seen[id(q)]
        assert old.take_step_summary(include_topk=True)==new.take_step_summary(include_topk=True)
    assert any(hits) and not hits[0]


def test_batch_guard_rejects_cpu_unverified_cache_and_monitor():
    p=torch.nn.Parameter(torch.ones(7));p.grad=torch.ones_like(p)
    old=module.FusedGradClipper(8.,warmup_steps=0);old.clip(p);old.take_step_summary()
    owner=SimpleNamespace()
    assert not old.clip_many([p],owner)
    acc=FusedGradNormAccumulator(keep_raw_norms=True);acc.enabled=True;acc.record(p)
    attach_grad_norm_accumulator(owner,acc)
    assert not old.clip_many([p],owner)
    acc._ordinary_finite=True
    assert not old.clip_many([p],owner)
    assert old.clip_many([],owner)


def test_batch_alias_guard_retains_the_sequential_path():
    namespace = dict(vars(module))
    source = textwrap.dedent(inspect.getsource(module.FusedGradClipper.clip_many))
    exec(compile(source.replace("device.type != 'cuda'", "device.type != 'cpu'"), '<cpu-alias-guard>', 'exec'), namespace)
    params = [torch.nn.Parameter(torch.ones(7)) for _ in range(2)]
    storage = torch.ones(14)
    for i, param in enumerate(params): param.grad = storage[i:i+7]
    clipper = module.FusedGradClipper(8., warmup_steps=2)
    acc = FusedGradNormAccumulator(keep_raw_norms=True); acc.enabled=True; acc._ordinary_finite=True
    for param in params:
        clipper.clip(param); acc.record(param)
    owner=SimpleNamespace(); attach_grad_norm_accumulator(owner,acc)
    before=storage.clone()
    assert not namespace['clip_many'](clipper,params,owner)
    assert torch.equal(before,storage)
