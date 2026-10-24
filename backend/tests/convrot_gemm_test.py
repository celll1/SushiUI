"""CPU dispatch/ownership proofs; physical launch parity is a separate gate."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from core.models.common import convrot_gemm as gemm


class Config:
    def __init__(self, kwargs, num_stages, num_warps):
        self.kwargs = kwargs
        self.num_stages = num_stages
        self.num_warps = num_warps


def fake_runtime():
    originals = [SimpleNamespace(
        configs=[Config(dict(block_m=m, block_n=n, block_k=k, group_size_m=8), s, w)
                 for m, n, k, s, w in gemm.CONFIG_SPECS[:6]],
        keys=['m', 'n', 'k'], fn=object(), cache={('old',): 'winner'},
    ) for _ in range(2)]
    kernels = SimpleNamespace(**dict(zip(gemm._KERNEL_NAMES, originals)))
    triton = SimpleNamespace(Config=Config, autotune=lambda configs, key: lambda fn:
                            SimpleNamespace(configs=configs, keys=key, fn=fn, cache={}))
    return kernels, triton, originals


def test_independent_tuning_reuses_math_and_preserves_upstream(monkeypatch):
    monkeypatch.setattr(gemm.importlib.metadata, 'version', lambda _: '0.2.28')
    kernels, triton, originals = fake_runtime()
    tuners = gemm._make_tuners(kernels, triton)
    assert len(set(gemm.CONFIG_SPECS)) == 10
    for original, new in zip(originals, tuners):
        assert new.fn is original.fn and new is not original
        assert len(new.configs) == 10 and len(original.configs) == 6
        assert original.cache == {('old',): 'winner'} and not new.cache
    tuners[0].cache['new'] = True
    assert not tuners[1].cache


@pytest.mark.parametrize('damage', ['version', 'keys', 'configs', 'group'])
def test_private_abi_refuses_before_tuner_creation(monkeypatch, damage):
    kernels, triton, originals = fake_runtime()
    monkeypatch.setattr(gemm.importlib.metadata, 'version', lambda _: '9.0' if damage == 'version' else '0.2.28')
    if damage == 'keys': originals[0].keys = ['m']
    if damage == 'configs': originals[0].configs.pop()
    if damage == 'group': originals[0].configs[0].kwargs['group_size_m'] = 4
    with pytest.raises(ValueError): gemm._make_tuners(kernels, triton)


def test_unsupported_abi_keeps_original_once(monkeypatch):
    monkeypatch.setattr(gemm, '_INITIALIZED', False)
    monkeypatch.setattr(gemm, '_TUNERS', None)
    factory = Mock(side_effect=ValueError('unsupported ABI'))
    monkeypatch.setattr(gemm, '_make_tuners', factory)
    assert gemm._expanded_tuners(object()) is None
    assert gemm._expanded_tuners(object()) is None
    assert factory.call_count == 1


def test_device_failure_not_relabelled_as_compatibility_fallback(monkeypatch):
    monkeypatch.setattr(gemm, '_INITIALIZED', False)
    monkeypatch.setattr(gemm, '_TUNERS', None)
    monkeypatch.setattr(gemm, '_make_tuners', Mock(side_effect=torch.OutOfMemoryError('device failure')))
    with pytest.raises(torch.OutOfMemoryError): gemm._expanded_tuners(object())
    assert not gemm._INITIALIZED


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_cpu_public_dispatch_preserves_existing_backend_and_overrides(monkeypatch, dtype):
    import comfy_kitchen
    call = Mock(return_value=torch.ones(3, 5))
    monkeypatch.setattr(comfy_kitchen, 'int8_linear', call)
    x = torch.zeros(3, 256, dtype=dtype);w = torch.zeros(5, 256, dtype=torch.int8);s = torch.ones(5)
    assert gemm.int8_linear(x, w, s, convrot=True) is call.return_value
    assert call.call_args.kwargs == dict(bias=None, out_dtype=dtype, convrot=True, convrot_groupsize=256)


def test_custom_op_keeps_native_implementation_and_kwargs(monkeypatch):
    from comfy_kitchen.registry import registry
    calls = []
    def native(**kwargs):
        calls.append(kwargs)
        return F.linear(kwargs['x'], kwargs['weight'].float(), kwargs['bias'])
    monkeypatch.setattr(registry, 'get_implementation', lambda name, kwargs: native)
    x = torch.randn(2, 3, 256);w = torch.ones(9, 256, dtype=torch.int8);s = torch.ones(9);b = torch.randn(9)
    y = gemm._convrot_op(x, w, s, b, 0, 256)
    assert torch.equal(y, F.linear(x, w.float(), b))
    assert calls[0]['convrot'] and calls[0]['input_act'] is None
    compiled = torch.compile(lambda value: gemm._convrot_op(value, w, s, b, 0, 256), backend='eager', fullgraph=True)
    assert torch.equal(compiled(x), y)


def test_custom_op_fake_shape_and_dtype():
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        x = torch.empty(2, 3, 256);w = torch.empty(19, 256, dtype=torch.int8);s = torch.empty(19)
        result = gemm._convrot_op(x, w, s, None, 2, 256)
        assert result.shape == (2, 3, 19) and result.dtype == torch.bfloat16


@pytest.mark.parametrize('compiling', [False,True])
def test_eager_avoids_opaque_dispatch_cost_while_compile_keeps_fake_contract(monkeypatch,compiling):
    calls=[]
    monkeypatch.setattr(torch.compiler,'is_compiling',lambda:compiling)
    def native(**kwargs):
        assert kwargs['out_dtype']==torch.bfloat16 and kwargs['convrot'] and kwargs['input_act'] is None
        calls.append('direct');return 'result'
    monkeypatch.setattr(gemm,'_REGISTRY',SimpleNamespace(get_implementation=lambda name,kwargs:native))
    monkeypatch.setattr(gemm,'_run_backend',lambda *a:pytest.fail('Native eager used a second dispatcher'))
    monkeypatch.setattr(gemm,'_convrot_op',lambda *a:calls.append('opaque') or 'result')
    x=SimpleNamespace(device=SimpleNamespace(type='cuda'),dtype=torch.bfloat16)
    assert gemm.int8_linear(x,None,None,convrot=True)=='result'
    assert calls==['opaque' if compiling else 'direct']


@pytest.mark.parametrize('compatible', [False, True])
def test_selected_triton_uses_expansion_only_for_supported_abi(monkeypatch, compatible):
    from comfy_kitchen.registry import registry
    from comfy_kitchen.backends.triton import quantization as kernels
    calls=[]
    def original(**kwargs):
        calls.append('original')
        return F.linear(kwargs['x'],kwargs['weight'].float())
    original.__module__='comfy_kitchen.backends.triton.quantization'
    monkeypatch.setattr(kernels,'int8_linear',original)
    monkeypatch.setattr(registry,'get_implementation',lambda name,kwargs:original)
    monkeypatch.setattr(gemm,'_expanded_tuners',lambda _:('owned',) if compatible else None)
    def expanded(*args):
        assert args[1]==('owned',)
        calls.append('expanded')
        return F.linear(args[2],args[3].float())
    monkeypatch.setattr(gemm,'_triton_linear',expanded)
    x=torch.randn(2,256);w=torch.ones(9,256,dtype=torch.int8);s=torch.ones(9)
    assert torch.equal(gemm._convrot_op(x,w,s,None,0,256),F.linear(x,w.float()))
    assert calls==['expanded' if compatible else 'original']


class CpuLaunch:
    def __init__(self, per_channel): self.per_channel = per_channel
    def __getitem__(self, grid):
        def launch(**kw):
            assert grid(dict(block_m=128, block_n=128)) == (1,)
            value = kw['a_ptr'].long() @ kw['b_ptr'].long().T
            scale = kw['b_scale_ptr'].reshape(1, -1) if self.per_channel else kw['b_scale_ptr']
            result = value.float() * (kw['a_scale_ptr'] * scale)
            if kw['has_bias']: result = result + kw['bias_ptr']
            kw['c_ptr'].copy_(result)
        return launch


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('per_channel', [False, True])
@pytest.mark.parametrize('has_bias', [False, True])
def test_triton_wrapper_scale_bias_geometry_and_noncontiguous_inputs(dtype, per_channel, has_bias):
    torch.manual_seed(713)
    x = torch.randint(-4, 5, (3, 2, 256)).to(dtype).transpose(0, 1)
    w = torch.randint(-4, 5, (256, 33), dtype=torch.int8).T
    scale = torch.linspace(.01, .02, 33) if per_channel else torch.tensor([.01])
    bias = torch.arange(33).to(dtype) if has_bias else None
    kernels = SimpleNamespace(_build_hadamard=lambda *a, **k: None,
        _rotate_activation=lambda value, *args: value,
        triton_quantize_rowwise=lambda value: (value.to(torch.int8), torch.ones(value.shape[0], 1)))
    actual = gemm._triton_linear(kernels, (CpuLaunch(False), CpuLaunch(True)), x, w, scale, bias, dtype, 256)
    expected = (x.reshape(-1,256).long() @ w.long().T).float() * scale
    if bias is not None: expected += bias
    assert torch.equal(actual, expected.to(dtype).reshape(2, 3, 33))


@pytest.mark.parametrize('m,n,k,strides', [(2**22,8,512,(512,1)),(1,2,256,(2**30,2**30)),(0,3,256,(256,1))])
def test_large_or_empty_index_geometry_refuses(m,n,k,strides):
    weight = SimpleNamespace(stride=lambda axis: strides[axis])
    with pytest.raises(ValueError): gemm._validate_index_range(m,n,k,weight)


def test_failed_launch_releases_autotuner_operand_references():
    class Broken:
        nargs = None
        def __getitem__(self, grid):
            def launch(**kwargs):
                self.nargs = kwargs
                raise torch.OutOfMemoryError('probe')
            return launch
    tuner = Broken()
    kernels = SimpleNamespace(_build_hadamard=lambda *a, **k: None,
        _rotate_activation=lambda value, *args: value,
        triton_quantize_rowwise=lambda value: (value.to(torch.int8), torch.ones(value.shape[0],1)))
    with pytest.raises(torch.OutOfMemoryError):
        gemm._triton_linear(kernels,(tuner,tuner),torch.ones(2,256),torch.ones(8,256,dtype=torch.int8),torch.ones(8),None,torch.float32,256)
    assert tuner.nargs is None


@pytest.mark.parametrize('mode', ['transient', 'cached', 'prefetch'])
def test_real_frozen_autograd_routes_keep_gradients_and_frozen_state(monkeypatch, mode):
    import comfy_kitchen
    from core.models.common import quantized_frozen_training as shared
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
    torch.manual_seed(713)
    weight = torch.randint(-4, 5, (16,256), dtype=torch.int8);scale = torch.ones(16)*.01
    backward_weight = dequantize_int8_convrot_weight(weight, scale[:,None], 256)
    calls = []
    def kernel(x,w,s,**kwargs):
        calls.append(True)
        return F.linear(x, backward_weight) + .03125
    monkeypatch.setattr(comfy_kitchen, 'int8_linear', kernel)
    before = weight.clone();cache = SimpleNamespace(dtype=torch.float32, acquire=lambda *a:backward_weight)
    adapter = torch.nn.Linear(256,16,bias=False);opt = torch.optim.AdamW(adapter.parameters(), lr=.01)
    for _ in range(2):
        x = torch.randn(3,256,requires_grad=True)
        args = (x,weight,scale,None)
        if mode == 'transient': base=shared.ConvRotFrozenLinearFn.apply(*args,256,'layer')
        elif mode == 'cached': base=shared.ConvRotCachedBackwardLinearFn.apply(*args,backward_weight,256,'layer')
        else: base=shared.ConvRotPrefetchBackwardLinearFn.apply(*args,256,'layer',cache)
        base.retain_grad();loss=(base+adapter(x)).square().mean();loss.backward()
        expected=base.grad @ backward_weight + base.grad @ adapter.weight.detach()
        torch.testing.assert_close(x.grad,expected,rtol=1e-6,atol=1e-7)
        assert torch.isfinite(adapter.weight.grad).all() and adapter.weight.grad.abs().sum()>0
        opt.step();opt.zero_grad(set_to_none=True)
    assert len(calls)==2 and torch.equal(before,weight)


def test_real_inference_adapter_base_and_qkv_use_same_boundary(monkeypatch):
    import comfy_kitchen
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from core.models.common.qkv_fusion import FusedConvRotQKV
    calls=[]
    def kernel(x,w,s,**kwargs):
        calls.append(w.shape[0]);return torch.zeros((*x.shape[:-1],w.shape[0]),dtype=x.dtype)
    monkeypatch.setattr(comfy_kitchen,'int8_linear',kernel)
    layers=[ConvRotInt8Linear(256,8,False,torch.bfloat16,convrot_groupsize=256,marker_numel=1,device='cpu').eval() for _ in range(3)]
    for layer in layers:
        layer.weight.zero_();layer.weight_scale.fill_(1)
    x=torch.ones(2,256,dtype=torch.bfloat16)
    with torch.no_grad():
        assert layers[0](x).shape==(2,8)
        assert layers[0].forward_adapter_base(x,'convrot_bf16').shape==(2,8)
        fused=FusedConvRotQKV(layers);assert len(fused(x))==3
    assert calls==[8,8,24] and not any('tuner' in name for name in layers[0].state_dict())
