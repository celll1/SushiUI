"""DiT fusion preserves eager ownership, autocast boundaries and replay failures."""
from contextlib import nullcontext
from copy import deepcopy
from functools import lru_cache

import pytest
import torch

from core.models.anima import training_pointwise as P


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize('mixed', [False, True])
def test_regions_preserve_outputs_and_all_input_gradients(monkeypatch, dtype, mixed):
    monkeypatch.setattr(P, '_compiled', lambda kind, *signature: P.FUNCTIONS[kind])
    torch.manual_seed(813)
    values = [torch.randn(2, 1, 4, 6, 32).to(dtype),
              torch.randn(2, 1, 1, 1, 32).to(dtype), torch.randn(2, 1, 1, 1, 32).to(dtype)]
    norm = torch.nn.LayerNorm(32, eps=1e-6, elementwise_affine=False)
    linear = torch.nn.Linear(32, 16, bias=False).to(dtype)
    runs = []
    for fused in (False, True):
        inputs = [v.clone().requires_grad_() for v in values]
        record = {}
        context = torch.autocast('cpu', dtype=torch.bfloat16) if mixed else nullcontext()
        with P.fusion_scope(record if fused else None, device_types=('cpu',)), context:
            modulation = P.normalized_modulation(inputs[0], norm, *inputs[1:], linear_inputs=(linear,))
            # The cast moves across this consumer only; compare after native autocast.
            projected = linear(modulation)
            value = P.gated_residual(projected, inputs[1][..., :16], projected)
        value.float().square().mean().backward()
        runs.append((value, [v.grad for v in inputs]))
        linear.zero_grad()
        if fused:
            assert record['dit_calls'] == record['calls'] == 2
            assert not record['dit_failed']
    torch.testing.assert_close(runs[0][0], runs[1][0], rtol=0, atol=0)
    for reference, actual in zip(runs[0][1], runs[1][1]):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize('kind', ['modulate', 'residual'])
def test_compiled_forward_and_backward_allow_retained_graphs(monkeypatch, kind):
    @lru_cache(None)
    def compile_region(name, *signature):
        return torch.compile(P.FUNCTIONS[name], backend='aot_eager', fullgraph=True, dynamic=True)
    monkeypatch.setattr(P, '_compiled', compile_region)
    torch.manual_seed(814)
    args = [torch.randn(2, 1, 4, 6, 32, requires_grad=True),
            torch.randn(2, 1, 1, 1, 32, requires_grad=True),
            torch.randn(2, 1, 1, 1, 32, requires_grad=True)]
    tail = (torch.bfloat16,) if kind == 'modulate' else ()
    expected_args = [v.detach().clone().requires_grad_() for v in args]
    expected = P.FUNCTIONS[kind](*expected_args, *tail)
    if kind == 'modulate': expected = expected[0]
    record = {}
    actual = P._dispatch(record, kind, (*args, *tail), lambda: pytest.fail('compiler fallback'))
    assert type(actual.grad_fn).__name__ in ('_ModulationBackward', '_ResidualBackward')
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for value in (actual, expected):
        value.float().square().mean().backward(retain_graph=True)
        value.float().sum().backward()
    for a, b in zip(args, expected_args):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    assert record['dit_backward_calls'] == 2


def test_scope_default_and_outer_compilers_keep_original_math(monkeypatch):
    monkeypatch.setattr(P, '_compiled', lambda kind, *signature: pytest.fail('unexpected compiler'))
    norm = torch.nn.LayerNorm(8, elementwise_affine=False)
    x, scale, shift = torch.randn(2, 4, 8), torch.randn(2, 1, 8), torch.randn(2, 1, 8)
    expected = norm(x)*(1+scale)+shift
    with P.fusion_scope({}):
        torch.testing.assert_close(P.normalized_modulation(x, norm, scale, shift), expected, rtol=0, atol=0)
    with P.fusion_scope({}, device_types=('cpu',)):
        with P.fusion_scope(None):
            P.normalized_modulation(x, norm, scale, shift)
        monkeypatch.setattr(torch.compiler, 'is_compiling', lambda: True)
        P.normalized_modulation(x, norm, scale, shift)
    assert P._ACTIVE.get() is None


def test_compiler_options_do_not_capture_weights_or_cuda_graphs(monkeypatch):
    P._compiled.cache_clear()
    calls = []
    monkeypatch.setattr(torch, 'compile', lambda fn, **kw: calls.append((fn, kw)) or fn)
    try:
        P._compiled('residual')
    finally:
        P._compiled.cache_clear()
    function, options = calls[0]
    assert function is not P._residual and function.__code__ is not P._residual.__code__
    assert function.__code__.co_code == P._residual.__code__.co_code and function.__closure__ is None
    assert options['fullgraph'] and options['dynamic']
    assert options['options'] == dict(emulate_precision_casts=True, **{'triton.cudagraphs': False, 'freezing': False})


def test_native_norm_hooks_and_non_linear_consumers_keep_their_dtype(monkeypatch):
    monkeypatch.setattr(P, '_compiled', lambda kind, *signature: P.FUNCTIONS[kind])
    norm = torch.nn.LayerNorm(8, elementwise_affine=False)
    x, scale, shift = torch.randn(2, 4, 8), torch.randn(2, 1, 8), torch.randn(2, 1, 8)
    linear = torch.nn.Linear(8, 8)
    with P.fusion_scope({}, device_types=('cpu',)), torch.autocast('cpu', dtype=torch.bfloat16):
        assert P.normalized_modulation(x, norm, scale, shift, linear_inputs=(linear,)).dtype == torch.bfloat16
        assert P.normalized_modulation(x, norm, scale, shift).dtype == torch.float32
        hook = linear.register_forward_pre_hook(lambda m, a: None)
        try:
            assert P.normalized_modulation(x, norm, scale, shift, linear_inputs=(linear,)).dtype == torch.float32
        finally:
            hook.remove()
        calls = []
        hook = norm.register_forward_hook(lambda m, a, y: calls.append(True))
        try:
            P.normalized_modulation(x, norm, scale, shift, linear_inputs=(linear,))
        finally:
            hook.remove()
        assert calls == [True]
        hook = linear.register_full_backward_hook(lambda m, gin, gout: None)
        try:
            assert P.normalized_modulation(x, norm, scale, shift, linear_inputs=(linear,)).dtype == torch.float32
        finally:
            hook.remove()


def test_fallback_is_sticky_and_replay_or_cuda_errors_propagate(monkeypatch):
    calls = []
    def failed(kind, *signature):
        calls.append(kind)
        raise RuntimeError('compiler unavailable')
    monkeypatch.setattr(P, '_compiled', failed)
    x = torch.randn(2, 8, requires_grad=True)
    record = {}
    with P.fusion_scope(record, device_types=('cpu',)):
        for _ in range(2):
            torch.testing.assert_close(P.gated_residual(x, x, x), x+x*x, rtol=0, atol=0)
    assert calls == ['residual'] and 'compiler unavailable' in record['dit_failed']['residual']
    from torch.utils.checkpoint import _StopRecomputationError
    for error in (torch.OutOfMemoryError('CUDA out of memory'), _StopRecomputationError()):
        def raise_error(kind, *signature): raise error
        monkeypatch.setattr(P, '_compiled', raise_error)
        with P.fusion_scope({}, device_types=('cpu',)), pytest.raises(type(error)):
            P.gated_residual(x, x, x)


def test_backward_failure_is_not_retried_as_eager(monkeypatch):
    def compile_region(kind, *signature):
        if kind.endswith('_backward'):
            def failed(*args): raise RuntimeError('backward compilation failed')
            return failed
        return P.FUNCTIONS[kind]
    monkeypatch.setattr(P, '_compiled', compile_region)
    x = torch.ones(2, requires_grad=True)
    record = {}
    with P.fusion_scope(record, device_types=('cpu',)):
        result = P.gated_residual(x, x, x)
        with pytest.raises(RuntimeError, match='backward compilation failed'):
            result.sum().backward()
    assert record['dit_calls'] == 1 and not record['dit_failed']


def test_fused_norm_aot_retained_graphs_and_scope_restoration(monkeypatch):
    from torch._functorch import config
    @lru_cache(None)
    def compile_region(name, *signature):
        return torch.compile(P.FUNCTIONS[name], backend='aot_eager', fullgraph=True, dynamic=True)
    monkeypatch.setattr(P, '_compiled', compile_region)
    saved = config.backward_pass_autocast, config.donated_buffer
    torch.manual_seed(819)
    source = [torch.randn(2, 4, 16), torch.randn(2, 1, 16), torch.randn(2, 1, 16)]
    runs = []
    for mode in (None, 'fused_norm'):
        x, scale, shift = [v.clone().requires_grad_() for v in source]
        record = {}
        norm = torch.nn.LayerNorm(16, eps=1e-6, elementwise_affine=False)
        with P.fusion_scope(record if mode else None, device_types=('cpu',), mode=mode):
            y = P.normalized_modulation(x, norm, scale, shift)
            y = P.gated_residual(x, scale, y)
            y.square().mean().backward(retain_graph=True)
            y.sum().backward()
        runs.append((y, x.grad, scale.grad, shift.grad))
        if mode:
            assert record['dit_calls'] == 2 and record['dit_backward_calls'] == 4
            assert not record['dit_failed']
    for reference, actual in zip(*runs):
        torch.testing.assert_close(actual, reference)
    assert saved == (config.backward_pass_autocast, config.donated_buffer)
    assert P._ACTIVE.get() is None


def test_fused_norm_preserves_norm_overrides_and_hooks(monkeypatch):
    compiled = []
    monkeypatch.setattr(P, '_compiled', lambda kind, *signature: compiled.append(kind) or P.FUNCTIONS[kind])
    norm = torch.nn.LayerNorm(8, elementwise_affine=False)
    x, scale, shift = torch.randn(2, 4, 8), torch.randn(2, 1, 8), torch.randn(2, 1, 8)
    with P.fusion_scope({}, device_types=('cpu',), mode='fused_norm'):
        P.normalized_modulation(x, norm, scale, shift)
        hook = norm.register_forward_hook(lambda m, a, y: y + 1)
        try:
            actual = P.normalized_modulation(x, norm, scale, shift)
            torch.testing.assert_close(actual, (torch.nn.functional.layer_norm(x, (8,)) + 1)*(1+scale)+shift)
        finally:
            hook.remove()
    assert compiled == ['fused_norm', 'modulate']


def test_checkpoint_replay_carries_fusion_into_autograd_worker(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from torch.utils.checkpoint import checkpoint
    from core.rewiring import pointwise as cnn
    monkeypatch.setattr(P, '_compiled', lambda kind, *signature: P.FUNCTIONS[kind])
    record = {}
    x = torch.randn(2, 4, 8, requires_grad=True)
    norm = torch.nn.LayerNorm(8, elementwise_affine=False)
    seen = []
    def block(value):
        seen.append((P._ACTIVE.get(), cnn._ACTIVE.get()))
        return P.normalized_modulation(value, norm, value[:, :1], value[:, :1]).square()
    with P.fusion_scope(record, device_types=('cpu',)), cnn.fusion_scope(record, device_types=('cpu',)):
        y = checkpoint(P.checkpoint_callable(block), x, use_reentrant=False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(y.sum().backward).result()
    assert len(seen) == 2 and all(a[0] is record and b[0] is record for a, b in seen)
    assert torch.isfinite(x.grad).all() and P._ACTIVE.get() is None and cnn._ACTIVE.get() is None


def test_native_multi_consumer_cast_does_not_move_gradient_sum_into_bfloat16(monkeypatch):
    monkeypatch.setattr(P, '_compiled', lambda kind, *signature: P.FUNCTIONS[kind])
    x, scale, shift = torch.randn(2, 4, 8), torch.randn(2, 1, 8), torch.randn(2, 1, 8)
    norm = torch.nn.LayerNorm(8, elementwise_affine=False)
    linears = tuple(torch.nn.Linear(8, 8) for _ in range(3))
    for mode, dtype in (('native_norm', torch.float32), ('fused_norm', torch.bfloat16)):
        with P.fusion_scope({}, mode=mode, device_types=('cpu',)), torch.autocast('cpu', dtype=torch.bfloat16):
            assert P.normalized_modulation(x, norm, scale, shift, linear_inputs=linears).dtype == dtype


def test_late_specialization_failure_cannot_change_checkpoint_saved_tensors(monkeypatch):
    monkeypatch.setattr(P, '_compiled', lambda kind, *signature: P.FUNCTIONS[kind])
    record = {}
    value = torch.randn(2, 8, requires_grad=True)
    with P.fusion_scope(record, device_types=('cpu',)):
        P.gated_residual(value, value, value)
        def failed(kind, *signature): raise RuntimeError('specialization failed')
        monkeypatch.setattr(P, '_compiled', failed)
        with pytest.raises(RuntimeError, match='cannot change saved tensors'):
            P.gated_residual(value, value, value)
    assert not record['dit_failed']


def test_spatial_shapes_share_flattened_kernels_and_structural_guard_families(monkeypatch):
    calls = []
    def select(kind, signature):
        def run(*args):
            calls.append((kind, signature, tuple(a.shape for a in args if isinstance(a, torch.Tensor))))
            return P.FUNCTIONS[kind](*args)
        return run
    monkeypatch.setattr(P, '_compiled', select)
    for h, w in ((4, 6), (6, 4), (4, 10), (8, 12)):
        x = torch.randn(2, 1, h, w, 16)
        gate = torch.randn(2, 1, 1, 1, 16)
        y = torch.randn_like(x)
        result = P._call('fused_residual', x, gate, y)
        torch.testing.assert_close(result, x + gate*y, rtol=0, atol=0)
    assert all(len(shapes[0]) == 3 for _, _, shapes in calls)
    assert len({signature for _, signature, _ in calls}) == 1


def test_compiler_families_cover_scalars_layouts_and_fixed_batch(monkeypatch):
    calls=[]
    def select(kind, signature):
        def run(*args):
            calls.append((signature,args[0]._dynamo_static_indices.copy()))
            return P.FUNCTIONS[kind](*args)
        return run
    monkeypatch.setattr(P,'_compiled',select)
    for batch,n,layout,epsilon,dtype in (
            (2,24,'tokens',1e-6,None),(2,40,'tokens',1e-6,None),
            (3,24,'tokens',1e-6,None),(2,24,'channels',1e-6,None),
            (2,24,'sliced',1e-6,None),(2,24,'tokens',1e-5,None),
            (2,24,'tokens',1e-6,torch.bfloat16)):
        if layout=='channels':x=torch.randn(batch,16,n).transpose(1,2)
        elif layout=='sliced':x=torch.randn(batch,n,32)[...,::2]
        else:x=torch.randn(batch,n,16)
        scale,shift=torch.randn(batch,1,32).chunk(2,-1)
        result=P._call('fused_norm',x,scale,shift,epsilon,dtype)
        expected=P.FUNCTIONS['fused_norm'](x,scale,shift,epsilon,dtype)
        torch.testing.assert_close(result,expected,rtol=0,atol=0)
    assert calls[0][0]==calls[1][0]
    assert len({signature for signature,_ in calls})==6
    assert all(indices=={0,2} for _,indices in calls)


@pytest.mark.parametrize('batch',[1,4])
def test_flat_broadcast_conditioners_preserve_projection_gradients(monkeypatch,batch):
    calls=[]
    def select(kind,*signature):
        def run(*args):
            conditions=args[1:3] if kind=='fused_norm' else args[1:2]
            assert all(value.shape==(batch*16,) for value in conditions)
            if len(conditions)==2:
                assert conditions[0].untyped_storage()._cdata!=conditions[1].untyped_storage()._cdata
            calls.append(kind)
            return P.FUNCTIONS[kind](*args)
        return run
    monkeypatch.setattr(P,'_compiled',select)
    torch.manual_seed(919)
    values=(torch.randn(batch,1,1,6,16),torch.randn(batch,144))
    norm=torch.nn.LayerNorm(16,eps=1e-6,elementwise_affine=False)
    outcomes=[]
    for fused in (False,True):
        x,projection=[value.clone().requires_grad_() for value in values]
        gate,scale,shift,*_=projection.reshape(batch,1,1,1,-1).chunk(9,-1)
        if fused:
            with P.fusion_scope({},device_types=('cpu',),mode='fused_norm'):
                y=P.normalized_modulation(x,norm,scale,shift)
                result=P.gated_residual(x,gate,y)
        else:result=x+gate*(norm(x)*(1+scale)+shift)
        result.square().mean().backward()
        outcomes.append((result,x.grad,projection.grad))
    for actual,expected in zip(outcomes[1],outcomes[0]):
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert calls==['fused_norm','fused_residual']


@pytest.mark.parametrize('layout',['tokens','channels','spatial'])
def test_compiler_inputs_hide_view_roots_without_activation_copy_or_gradient_loss(monkeypatch,layout):
    if layout=='tokens':base=torch.randn(2,48,16,requires_grad=True);x=base[:,12:36]
    elif layout=='channels':base=torch.randn(2,16,48,requires_grad=True);x=base[:,:,12:36].transpose(1,2)
    else:base=torch.randn(2,4,6,16,requires_grad=True);x=base.reshape(2,24,16)
    projection=torch.randn(2,144,requires_grad=True)
    gate,scale,shift,*_=projection.reshape(2,1,-1).chunk(9,-1)
    calls=[]
    def select(kind,*signature):
        def run(*args):
            assert all(value._base is None for value in args if isinstance(value,torch.Tensor))
            assert args[0].data_ptr()==x.data_ptr() and args[0].stride()==x.stride()
            if kind=='fused_residual':assert args[0] is args[2]
            calls.append(kind)
            return P.FUNCTIONS[kind](*args)
        return run
    monkeypatch.setattr(P,'_compiled',select)
    actual=P._call('fused_norm',x,scale,shift,1e-6,None)+P._call('fused_residual',x,gate,x)
    expected=(torch.nn.functional.layer_norm(x,(16,),eps=1e-6)*(1+scale)+shift)+(x+gate*x)
    actual_grad=torch.autograd.grad(actual.square().mean(),(base,projection),retain_graph=True)
    expected_grad=torch.autograd.grad(expected.square().mean(),(base,projection))
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    for a,b in zip(actual_grad,expected_grad):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
    assert calls==['fused_norm','fused_residual']


def test_real_compiler_supports_variable_grids_dtypes_and_cfg_rows_without_budget_increase(monkeypatch):
    from types import FunctionType
    from torch._dynamo import config
    @lru_cache(maxsize=64)
    def compile_family(kind, signature):
        fn = P.FUNCTIONS[kind]
        isolated = FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__)
        return torch.compile(isolated, backend='aot_eager', fullgraph=True, dynamic=True)
    monkeypatch.setattr(P, '_compiled', compile_family)
    norm = torch.nn.LayerNorm(16, eps=1e-6, elementwise_affine=False)
    with config.patch(recompile_limit=2):
        for batch, h, w in ((4, 4, 6), (5, 6, 4), (4, 4, 10), (1, 8, 12), (2, 6, 8)):
            for dtype in (torch.float32, torch.bfloat16):
                for gradients in (False, True):
                    x = torch.randn(batch, 1, h, w, 16).to(dtype).requires_grad_(gradients)
                    gate = torch.randn(batch, 1, 1, 1, 16, requires_grad=gradients)
                    record = {}
                    with P.fusion_scope(record, device_types=('cpu',), mode='fused_norm'), torch.set_grad_enabled(gradients):
                        with torch.autocast('cpu', dtype=torch.bfloat16):
                            y = P.normalized_modulation(x, norm, gate, gate)
                            out = P.gated_residual(x, gate, y)
                        if gradients:
                            out.square().mean().backward()
                            assert torch.isfinite(x.grad).all()
                    assert record.get('dit_calls') == 2 and not record.get('dit_failed')
