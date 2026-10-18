"""CPU checkpoint-input hooks preserve independent eager values and all gradients."""
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import checkpointing as policy


def observe(monkeypatch):
    import torch.autograd.graph as graph
    original=graph.save_on_cpu;events=[]
    def create(*args,**kwargs):
        result=original(*args,**kwargs);pack=result.pack_hook;unpack=result.unpack_hook
        def save(tensor):events.append(('pack',kwargs.get('pin_memory'),tensor.numel()));return pack(tensor)
        def restore(value):events.append(('unpack',kwargs.get('pin_memory'),value[1].numel()));return unpack(value)
        result.pack_hook=save;result.unpack_hook=restore;return result
    monkeypatch.setattr(graph,'save_on_cpu',create)
    return events


def configure(model,mode):
    policy.configure(SimpleNamespace(transformer=model,gradient_checkpointing=True,config={
        'cpu_offload_checkpointing':mode=='cpu','async_cpu_offload_checkpointing':mode=='pinned'}))


def assert_gradients(left,right,atol=3e-6,rtol=2e-4):
    for name,p in left.named_parameters():
        q=dict(right.named_parameters())[name];assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=atol,rtol=rtol,msg=name)


@pytest.mark.parametrize('mode',['cpu','pinned'])
@pytest.mark.parametrize('profile',['native','gated','parent_hybrid'])
@pytest.mark.parametrize('update',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_real_saved_tensor_hooks_all_refiner_input_and_parameter_gradients(monkeypatch,mode,profile,update,partitioned,*,dtype=torch.float32):
    from moss_image_partition_refiner_test import factory
    from moss_image_local_refiner_test import codec
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from core.models.moss_image.partition import execute
    from moss_image_partition_test import owner
    events=observe(monkeypatch);torch.manual_seed(17)
    declaration=read_vae_declaration(native_metadata(codec()))
    reference=factory(profile,True,declaration,update,dtype);value=factory(profile,True,declaration,update,dtype)
    value.load_state_dict(reference.state_dict());configure(value,mode)
    left=[torch.randn(2,8,4,6,dtype=dtype,requires_grad=True),torch.tensor([200.,600.],requires_grad=True),torch.randn(2,5,16,dtype=dtype,requires_grad=True)]
    right=[tensor.detach().clone().requires_grad_() for tensor in left]
    mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    def run(model,args):
        if not partitioned:return model(*args,mask).sample
        trainer=owner(model,dict(dit_partition_fixed_count=2,dit_partition_halo_tokens=1,dit_partition_gradient_checkpointing_blocks=1))
        return execute(trainer,*args,mask)
    expected=run(reference,left);actual=run(value,right)
    atol,rtol=(.002,.03) if dtype==torch.bfloat16 else (3e-6,2e-4)
    torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
    expected.float().square().mean().backward();actual.float().square().mean().backward()
    for a,b in zip(left,right):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol)
    assert_gradients(reference,value,atol,rtol)
    assert any(kind=='pack' and size>0 for kind,pinned,size in events)
    assert any(kind=='unpack' and size>0 for kind,pinned,size in events)
    assert value._moss_checkpoint_input_offload==mode and all(pinned is False for kind,pinned,size in events)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['cpu','pinned'])
@pytest.mark.parametrize('update',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_bf16_parent_hybrid_refiner_gradients(monkeypatch,mode,update,partitioned):
    test_real_saved_tensor_hooks_all_refiner_input_and_parameter_gradients(monkeypatch,mode,'parent_hybrid',update,partitioned,dtype=torch.bfloat16)


@pytest.mark.parametrize('cpu,pinned,expected',[(False,False,'off'),(True,False,'cpu'),(False,True,'pinned'),(True,True,'pinned')])
def test_policy_and_precedence(cpu,pinned,expected):
    config=dict(cpu_offload_checkpointing=cpu,async_cpu_offload_checkpointing=pinned)
    assert policy.settings(config)==expected
    assert (policy.recipe(config) is None)==(expected=='off')


@pytest.mark.parametrize('change',[dict(cpu_offload_checkpointing=1),dict(async_cpu_offload_checkpointing=None),
 dict(cpu_offload_checkpointing=True,gradient_checkpointing=False),dict(async_cpu_offload_checkpointing=True,gradient_checkpointing=False)])
def test_invalid_configuration_refuses_before_load(change):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='checkpoint offload'):preflight_training(change,method='lora')


def test_cpu_pinned_policy_never_queries_or_allocates_cuda(monkeypatch):
    def refused(*args,**kwargs):raise AssertionError('CPU checkpointing must not query CUDA')
    monkeypatch.setattr(torch.cuda,'is_available',refused)
    model=torch.nn.Linear(3,3);configure(model,'pinned');x=torch.randn(2,3,requires_grad=True)
    policy.checkpoint(model,lambda value:model(value).sin(),x,use_reentrant=False).square().mean().backward()
    assert x.grad is not None and model.weight.grad is not None and not torch.cuda.is_initialized()
