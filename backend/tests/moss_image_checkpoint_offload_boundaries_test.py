"""Checkpoint CPU input hooks retain replay limits, RNG, compiler and conductor contexts."""
from types import SimpleNamespace
import pytest
import torch
from moss_image_checkpoint_offload_test import observe,configure
from core.models.moss_image import checkpointing as policy


@pytest.mark.parametrize('mode',['cpu','pinned'])
@pytest.mark.parametrize('limit',[0,1,2])
def test_selected_joint_prefix_preserves_replay_limit(monkeypatch,mode,limit):
    from core.models.moss_image.model import MOSSImageTransformer
    from moss_image_native_test import CONFIG,inputs
    events=observe(monkeypatch);value=MOSSImageTransformer(**CONFIG).train();value.gradient_checkpointing=True
    value._training_gradient_checkpointing_blocks=limit;configure(value,mode);counts=[0,0]
    def count(index):
        def hook(*args):counts[index]+=1
        return hook
    hooks=[layer.register_forward_pre_hook(count(index)) for index,layer in enumerate(value.layers)]
    try:value(*inputs()).sample.square().mean().backward()
    finally:
        for hook in hooks:hook.remove()
    assert counts==[2 if index<limit else 1 for index in range(2)]
    assert any(kind=='unpack' and size>0 for kind,pinned,size in events)==bool(limit)


@pytest.mark.parametrize('mode',['cpu','pinned'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('dropped',[False,True])
def test_native_routing_stochastic_gradient_oracle(monkeypatch,mode,dtype,dropped):
    import moss_image_training_depth_test as existing
    original=existing.MOSSImageTransformer;events=observe(monkeypatch)
    def factory(*args,**kwargs):
        model=original(*args,**kwargs);configure(model,mode);return model
    monkeypatch.setattr(existing,'MOSSImageTransformer',factory)
    existing.test_joint_row_rotary_and_all_gradient_oracle(monkeypatch,dtype,True,dropped)
    assert any(kind=='unpack' and size>0 for kind,pinned,size in events)


@pytest.mark.parametrize('mode',['cpu','pinned'])
@pytest.mark.parametrize('profile',['gated','parent_hybrid'])
@pytest.mark.parametrize('kind',['routing','folded'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_unet_depth_independent_gradients_features_and_rng(monkeypatch,mode,profile,kind,partitioned):
    import moss_image_unet_routing_test as routing
    import moss_image_unet_folded_test as folded
    existing=routing if kind=='routing' else folded
    original=existing.body;events=observe(monkeypatch)
    def body(*args,**kwargs):
        value=original(*args,**kwargs);configure(value,mode);return value
    monkeypatch.setattr(existing,'body',body)
    if kind=='routing':
        routing.test_cross_resolution_routing_all_gradients_rotary_text_and_rng(monkeypatch,profile,'combined','up',torch.float32,True,partitioned,shape=(4,6))
    else:
        folded.test_dense_teacher_independent_surrogate_all_gradients_rng_and_repa(profile,1,1,torch.float32,True,partitioned,shape=(4,6))
    assert any(kind=='unpack' and size>0 for kind,pinned,size in events)


@pytest.mark.parametrize('mode',['cpu','pinned'])
@pytest.mark.parametrize('update',['joint','refiner_only','base_only'])
def test_actual_aot_parent_partition_refiner(monkeypatch,mode,update):
    import moss_image_partition_refiner_test as existing
    from moss_image_compile_refiner_test import test_actual_aot_refiner_all_gradients
    original=existing.factory;events=observe(monkeypatch)
    def factory(*args,**kwargs):
        model=original(*args,**kwargs);configure(model,mode);return model
    monkeypatch.setattr(existing,'factory',factory)
    test_actual_aot_refiner_all_gradients(monkeypatch,'parent_hybrid',update,True)
    assert any(kind=='unpack' and size>0 for kind,pinned,size in events)


@pytest.mark.parametrize('mode',['cpu','pinned'])
@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_actual_aot_adapter_all_gradients(tmp_path,monkeypatch,mode,algorithm,decompose):
    import moss_image_compile_adapters_test as existing
    original=existing.adapted;events=observe(monkeypatch)
    def adapted(*args,**kwargs):
        model=original(*args,**kwargs);configure(model,mode);return model
    monkeypatch.setattr(existing,'adapted',adapted)
    existing.test_real_aot_adapter_all_gradients(tmp_path,monkeypatch,algorithm,decompose,False,torch.float32)
    assert any(kind=='unpack' and size>0 for kind,pinned,size in events)


@pytest.mark.parametrize('mode',['cpu','pinned'])
def test_actual_aot_control_through_packed_dit(tmp_path,monkeypatch,mode):
    import moss_image_adapter_test as existing
    from moss_image_compile_adapters_test import test_real_aot_control_all_gradients
    original=existing.base;events=observe(monkeypatch)
    def base(*args,**kwargs):
        model=original(*args,**kwargs);configure(model,mode);return model
    monkeypatch.setattr(existing,'base',base)
    test_real_aot_control_all_gradients(tmp_path,monkeypatch,True,True)
    assert any(kind=='unpack' and size>0 for kind,pinned,size in events)


@pytest.mark.parametrize('mode',['cpu','pinned'])
def test_failed_forward_restores_outer_saved_tensor_hooks(mode):
    model=torch.nn.Linear(3,3);configure(model,mode);events=[];x=torch.randn(2,3,requires_grad=True)
    def save(value):events.append('save');return value
    def restore(value):events.append('restore');return value
    def fail(value):
        result=model(value).sin()
        raise RuntimeError('checkpoint forward failed')
    with torch.autograd.graph.saved_tensors_hooks(save,restore):
        with pytest.raises(RuntimeError,match='checkpoint forward failed'):policy.checkpoint(model,fail,x,use_reentrant=False)
        assert not events
        x.square().sum().backward()
    assert events==['save','restore'];torch.testing.assert_close(x.grad,2*x)


@pytest.mark.parametrize('mode',['cpu','pinned'])
def test_conventional_conductor_checkpoint_contexts_are_retained(mode):
    from core.models.moss_image.block_offload import checkpoint_context,_RECOMPUTE
    model=torch.nn.Linear(3,3);configure(model,mode);conductor=SimpleNamespace(conventional_backward=True)
    model._layer_offload_conductor=conductor;calls=[];x=torch.randn(2,3,requires_grad=True)
    def forward(value):calls.append(_RECOMPUTE.get() is conductor);return model(value).sin()
    policy.checkpoint(model,forward,x,use_reentrant=False,**checkpoint_context(model)).square().mean().backward()
    assert calls==[False,True] and _RECOMPUTE.get() is None and x.grad is not None
    assert not torch.cuda.is_initialized()
