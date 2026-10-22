"""Independent MOSS gradients and actual training using simulated async transfers."""
from types import SimpleNamespace
import pytest
import torch
from moss_image_async_checkpoint_test import arm_protocol,owner
from moss_image_checkpoint_offload_test import assert_gradients
from core.models.moss_image import checkpointing as policy


@pytest.mark.parametrize('profile',['native','gated','parent_hybrid'])
@pytest.mark.parametrize('update',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('partitioned',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_async_all_input_parameter_gradients_against_eager(monkeypatch,profile,update,partitioned,dtype):
    from moss_image_partition_refiner_test import factory
    from moss_image_local_refiner_test import codec
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from core.models.moss_image.partition import execute
    from moss_image_partition_test import owner as tiled
    engines=arm_protocol(monkeypatch);torch.manual_seed(17)
    declaration=read_vae_declaration(native_metadata(codec()))
    reference=factory(profile,True,declaration,update,dtype);value=factory(profile,True,declaration,update,dtype)
    value.load_state_dict(reference.state_dict());trainer=owner(value)
    left=[torch.randn(2,8,4,6,dtype=dtype,requires_grad=True),torch.tensor([200.,600.],requires_grad=True),torch.randn(2,5,16,dtype=dtype,requires_grad=True)]
    right=[tensor.detach().clone().requires_grad_() for tensor in left]
    mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    def run(model,args):
        if not partitioned:return model(*args,mask).sample
        return execute(tiled(model,dict(dit_partition_fixed_count=2,dit_partition_halo_tokens=1,dit_partition_gradient_checkpointing_blocks=1)),*args,mask)
    expected=run(reference,left);expected.float().square().mean().backward()
    with policy.execution(trainer):
        actual=run(value,right);actual.float().square().mean().backward()
    atol,rtol=(.002,.03) if dtype==torch.bfloat16 else (3e-6,2e-4)
    torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
    for a,b in zip(left,right):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol)
    assert_gradients(reference,value,atol,rtol)
    assert engines and all(not engine._active for engine in engines)
    assert trainer.moss_checkpoint_offload_report['stats']['async_bytes']>0
    policy.close(trainer);assert not torch.cuda.is_initialized()


def collect(monkeypatch):
    import moss_image_unet_partition_test as existing
    original=existing.training_owner;values=[]
    def create(*args,extra=None,**kwargs):
        result=original(*args,extra=dict(extra or {},async_cpu_offload_checkpointing=True,activation_offload_pinned_budget_mb=64),**kwargs)
        values.append(result);return result
    monkeypatch.setattr(existing,'training_owner',create);return values


def completed(values,engines):
    assert values and engines and any('unpack' in engine.events for engine in engines)
    assert all(not engine._active and engine.events.count('begin')==engine.events.count('end') for engine in engines)
    assert all(value._activation_async_offloader is None and not hasattr(value.transformer,'_moss_async_checkpoint_engine') for value in values)
    assert all(value.moss_checkpoint_offload_report['stats']['bytes']>0 for value in values)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('profile',['gated','parent_hybrid'])
def test_actual_packed_qwen_unet_summary_continuation(tmp_path,monkeypatch,method,profile):
    from moss_image_unet_partition_test import test_actual_unet_summary_continuation
    engines=arm_protocol(monkeypatch);values=collect(monkeypatch)
    test_actual_unet_summary_continuation(tmp_path,profile,method,True,text=True)
    completed(values,engines)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_summary_export_generation(tmp_path,monkeypatch,method):
    from moss_image_unet_partition_test import test_trained_unet_summary_restores_in_generation
    engines=arm_protocol(monkeypatch);values=collect(monkeypatch)
    test_trained_unet_summary_restores_in_generation(tmp_path,'hybrid',method)
    completed(values,engines)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_compiled_pending_continuation(tmp_path,monkeypatch,method):
    from moss_image_checkpoint_offload_integration_test import test_compiled_pending_gradients_continue_and_changed_offload_refuses
    engines=arm_protocol(monkeypatch)
    import moss_image_checkpoint_offload_integration_test as existing
    class Transfers:
        def __iter__(self):return (event for engine in engines for event in engine.transfers)
    monkeypatch.setattr(existing,'observe',lambda monkeypatch:Transfers())
    test_compiled_pending_gradients_continue_and_changed_offload_refuses(tmp_path,monkeypatch,'pinned',method)
    assert engines and all(not engine._active for engine in engines)
    assert any('unpack' in engine.events for engine in engines) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_repa_projector_updates(tmp_path,monkeypatch,method):
    from moss_image_unet_partition_test import test_actual_coarse_grid_repa_projector_updates
    engines=arm_protocol(monkeypatch);values=collect(monkeypatch)
    test_actual_coarse_grid_repa_projector_updates(tmp_path,monkeypatch,method)
    completed(values,engines)


def test_real_oom_microbatch_retry_ends_each_attempt_pool(tmp_path,monkeypatch):
    from moss_image_loader_test import saved_components
    from moss_image_full_text_test import owner as full_owner
    from moss_image_control_training_test import dataset,train
    from core.training.ops import moss_image_ops
    engines=arm_protocol(monkeypatch);saved_components(tmp_path);data=dataset(tmp_path)
    reference=full_owner(tmp_path,tmp_path/'eager'/'run',joint=True,checkpointing=True)
    opts=dict(total_steps=2,batch_size=2,text_encoding_mode='onthefly_gpu')
    target='language_model.layers.1.self_attn.q_proj.weight'
    def gradients(trainer):
        records=[];parameter=dict(trainer.text_encoder.named_parameters())[target]
        hook=parameter.register_hook(lambda grad:records.append(grad.detach().clone()))
        return records,hook
    full_grads,hook=gradients(reference);train(reference,data,**opts);hook.remove()
    original=moss_image_ops.train_step
    def retried(trainer):
        calls=[];cleanups=[]
        def step(value,ctx):
            calls.append(len(ctx.latents))
            if len(calls)==1:raise RuntimeError('CUDA out of memory. injected before forward')
            return original(value,ctx)
        def cleanup():
            cleanups.append(True)
            assert all(not engine._active for engine in engines)
            trainer.optimizer.zero_grad(set_to_none=True)
        monkeypatch.setattr(moss_image_ops,'train_step',step);monkeypatch.setattr(trainer,'_oom_recovery_cleanup',cleanup)
        records,hook=gradients(trainer)
        try:train(trainer,data,**opts)
        finally:hook.remove()
        assert cleanups and calls[:3]==[2,1,1]
        return records
    eager_retry=full_owner(tmp_path,tmp_path/'eager_retry'/'run',joint=True,checkpointing=True)
    eager_grads=retried(eager_retry)
    value=full_owner(tmp_path,tmp_path/'retried'/'run',joint=True,checkpointing=True,
        async_cpu_offload_checkpointing=True,activation_offload_pinned_budget_mb=64)
    async_grads=retried(value)
    assert len(full_grads)==len(eager_grads)==len(async_grads)
    for left,right in zip(full_grads,eager_grads):torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-5)
    for left,right in zip(eager_grads,async_grads):torch.testing.assert_close(left,right,atol=0,rtol=0)
    print(dict(full_vs_eager_retry_qproj_gradient_max=max(float((a-b).abs().max()) for a,b in zip(full_grads,eager_grads)),
        full_qproj_gradient_max=max(float(a.abs().max()) for a in full_grads),
        full_vs_eager_retry_qproj_weight_max=float((dict(reference.text_encoder.named_parameters())[target]-dict(eager_retry.text_encoder.named_parameters())[target]).detach().abs().max())))
    for component in ('transformer','text_encoder'):
        for name,tensor in getattr(eager_retry,component).state_dict().items():
            torch.testing.assert_close(tensor,getattr(value,component).state_dict()[name],atol=1e-6,rtol=1e-6,msg=name)
    left=eager_retry.optimizer.state_dict()['state'];right=value.optimizer.state_dict()['state'];assert left.keys()==right.keys()
    for index,state in left.items():
        for name,tensor in state.items():
            if torch.is_tensor(tensor):torch.testing.assert_close(tensor,right[index][name],atol=1e-6,rtol=1e-6)
            else:assert tensor==right[index][name]
    completed([value],engines)
