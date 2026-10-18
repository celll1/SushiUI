"""Real CPU AOT graphs and MOSS block-compile lifecycle; no hardware performance claims."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import training_compile as policy


def backend(monkeypatch):
    import torch._dynamo
    from torch._dynamo.backends.registry import lookup_backend
    torch._dynamo.reset()
    monkeypatch.setattr(torch._dynamo.config,'suppress_errors',False)
    compiler=torch.compile;aot=lookup_backend('aot_eager');graphs=[];calls=[]
    def capture(graph,examples):
        graphs.append(graph)
        return aot(graph,examples)
    def compile(fn,*,mode,dynamic):
        calls.append((mode,dynamic))
        return compiler(fn,backend=capture,dynamic=dynamic)
    monkeypatch.setattr(torch,'compile',compile)
    return graphs,calls


def owner(model,mode='default',dynamic=None):
    return SimpleNamespace(config={},transformer=model,torch_compile=mode,torch_compile_dynamic=dynamic,
        blocks_to_swap=0,trains_base_weights=True,log_prefix='test')


@pytest.mark.parametrize('mode',sorted(policy.MODES-{'off'}))
@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_adapter_modes_accept_resident_before_load(mode,method):
    assert policy.settings(dict(torch_compile=mode),method)==(mode,None)
    with pytest.raises(ValueError,match='Block Swap'):
        policy.settings(dict(torch_compile=mode,blocks_to_swap=1),method)


@pytest.mark.parametrize('change',[dict(torch_compile='bad'),dict(torch_compile=True),dict(torch_compile_dynamic=1),
 dict(torch_compile_dynamic='auto'),dict(torch_compile='default',blocks_to_swap=1)])
def test_invalid_configuration(change):
    with pytest.raises(ValueError):policy.settings(change,'full_finetune')


def test_off_preserves_forward(monkeypatch):
    from moss_image_native_test import CONFIG
    from core.models.moss_image.model import MOSSImageTransformer
    value=MOSSImageTransformer(**CONFIG);before=value.layers[0].forward
    monkeypatch.setattr(torch,'compile',lambda *a,**k:pytest.fail('compile called'))
    policy.configure(owner(value,'off'))
    assert value.layers[0].forward==before and not hasattr(value,'_moss_compile_report')


@pytest.mark.parametrize('dynamic',[None,False,True])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_actual_aot_all_gradients_state_and_ragged_shapes(monkeypatch,dynamic,checkpointing):
    from moss_image_native_test import CONFIG,inputs
    from core.models.moss_image.model import MOSSImageTransformer
    graphs,calls=backend(monkeypatch)
    torch.manual_seed(13);reference=MOSSImageTransformer(**CONFIG).train()
    reference.gradient_checkpointing=checkpointing
    value=deepcopy(reference);keys=set(value.state_dict());params=[id(p) for p in value.parameters()]
    root=value.forward;trainer=owner(value,dynamic=dynamic)
    policy.configure(trainer);policy.configure(trainer)
    assert len(calls)==4 and all(item==('default',dynamic) for item in calls)
    assert root==value.forward and keys==set(value.state_dict()) and params==[id(p) for p in value.parameters()]
    for h,w,tokens in [(2,3,5),(3,4,3)]:
        torch.manual_seed(11);states=torch.randn(2,8,h,w);times=torch.tensor([100.,700.]);text=torch.randn(2,tokens,16)
        mask=torch.ones(2,tokens,dtype=torch.bool);mask[0,-1]=False
        args=[states,times,text,mask];left=[arg.clone().requires_grad_(arg.is_floating_point()) for arg in args]
        right=[arg.clone().requires_grad_(arg.is_floating_point()) for arg in args]
        expected=reference(*left).sample;actual=value(*right).sample
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
        expected.square().mean().backward();actual.square().mean().backward()
        for a,b in zip(left,right):
            if a.requires_grad:torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-6)
        for name,param in reference.named_parameters():torch.testing.assert_close(param.grad,dict(value.named_parameters())[name].grad,atol=1e-6,rtol=1e-6,msg=name)
        reference.zero_grad(set_to_none=True);value.zero_grad(set_to_none=True)
    assert graphs and all(item['status']=='executed' for item in value._moss_compile_report['blocks'].values())
    assert not any('_orig_mod' in key for key in value.state_dict())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('failure',['setup','forward'])
def test_compiler_failure_falls_back_per_block(monkeypatch,failure):
    from moss_image_native_test import CONFIG,inputs
    from core.models.moss_image.model import MOSSImageTransformer
    value=MOSSImageTransformer(**CONFIG).train();reference=deepcopy(value);invocations=[]
    def compile(fn,**kwargs):
        if failure=='setup':raise RuntimeError('compiler setup')
        def broken(*a,**k):invocations.append(1);raise RuntimeError('compiler forward')
        return broken
    monkeypatch.setattr(torch,'compile',compile);policy.configure(owner(value))
    for _ in range(2):
        actual=value(*inputs()).sample;expected=reference(*inputs()).sample
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert len(invocations)==(4 if failure=='forward' else 0)
    assert all(item['status']==failure+'-fallback' for item in value._moss_compile_report['blocks'].values())


def test_backward_compiler_failure_propagates(monkeypatch):
    from moss_image_native_test import CONFIG,inputs
    from core.models.moss_image.model import MOSSImageTransformer
    class Fail(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):return x
        @staticmethod
        def backward(ctx,grad):raise RuntimeError('backward compiler failure')
    monkeypatch.setattr(torch,'compile',lambda fn,**kwargs:lambda *a,**k:Fail.apply(fn(*a,**k)))
    value=MOSSImageTransformer(**CONFIG).train();policy.configure(owner(value))
    with pytest.raises(RuntimeError,match='backward compiler failure'):value(*inputs()).sample.sum().backward()


@pytest.mark.parametrize('change',[dict(torch_compile='off'),dict(torch_compile='reduce-overhead'),dict(torch_compile_dynamic=True)])
def test_live_policy_changes_require_reload(monkeypatch,change):
    from moss_image_native_test import CONFIG
    from core.models.moss_image.model import MOSSImageTransformer
    monkeypatch.setattr(torch,'compile',lambda fn,**kwargs:fn)
    trainer=owner(MOSSImageTransformer(**CONFIG));policy.configure(trainer)
    for name,value in change.items():setattr(trainer,name,value)
    with pytest.raises(ValueError,match='Reload'):policy.configure(trainer)
