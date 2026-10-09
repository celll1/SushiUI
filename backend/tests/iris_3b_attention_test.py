"""Iris attention routing preserves native math and model-local isolation."""
from copy import deepcopy
from dataclasses import replace
import pytest
import torch
from iris_3b_quantization_test import fixture,cpu_only
from iris_3b_full_trainer_test import cpu_threads
from core.models.iris_3b.attention import attention_backend,install_attention,validate_selection
from core.models.iris_3b.vendor.nn import attention as vendor_attention
from core.models.iris_3b.vendor.nn.attention import SelfAttention,JointAttention
from core.models.iris_3b.vendor.models.blocks.single_stream import SingleStreamBlock
from core.attention.registry import BACKENDS


def inputs():
    return torch.randn(2,3,8,12),torch.tensor([100.,700.]),torch.randn(2,8,2,32),torch.ones(2,8,dtype=torch.long)


def test_native_output_parameter_and_input_gradients_and_isolation():
    native,_=fixture();native.requires_grad_(True)
    routed=deepcopy(native)
    source,time,text,mask=inputs()
    x=source.clone().requires_grad_();y=source.clone().requires_grad_()
    untouched=vendor_attention.scaled_dot_product
    expected=native(x,time,text,y_mask=mask).x
    before={name:module.__dict__.get('forward') for name,module in routed.named_modules()}
    with attention_backend(routed,'native'):
        actual=routed(y,time,text,y_mask=mask).x
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-7)
        actual.square().mean().backward();expected.square().mean().backward()
        torch.testing.assert_close(y.grad,x.grad,rtol=1e-4,atol=1e-7)
        for name,parameter in native.named_parameters():
            other=dict(routed.named_parameters())[name]
            if parameter.grad is None:assert other.grad is None
            else:torch.testing.assert_close(other.grad,parameter.grad,rtol=1e-4,atol=1e-7)
        copied=deepcopy(routed)
        torch.testing.assert_close(copied(source,time,text,y_mask=mask).x,actual,rtol=0,atol=0)
        assert vendor_attention.scaled_dot_product is untouched
        assert all('forward' not in module.__dict__ for module in native.modules())
    assert all(module.__dict__.get('forward') is before[name] for name,module in routed.named_modules())


def test_all_native_sites_use_shared_registry_and_restore_on_cancel(monkeypatch):
    model,_=fixture();source,time,text,mask=inputs()
    calls=[]
    native=BACKENDS['native'].fn
    def kernel(q,k,v,**kwargs):
        calls.append(('flash',q.shape,k.shape,kwargs['attn_mask']))
        return native(q,k,v,**kwargs)
    def masked_native(q,k,v,**kwargs):
        calls.append(('native',q.shape,k.shape,kwargs['attn_mask']))
        return native(q,k,v,**kwargs)
    monkeypatch.setitem(BACKENDS,'native',replace(BACKENDS['native'],fn=masked_native))
    monkeypatch.setitem(BACKENDS,'flash',replace(BACKENDS['flash'],fn=kernel,needs_half_dtype=False))
    before={name:module.__dict__.get('forward') for name,module in model.named_modules()}
    expected_sites=sum(isinstance(module,(SelfAttention,JointAttention,SingleStreamBlock)) for module in model.modules())
    with pytest.raises(RuntimeError,match='cancelled'):
        with attention_backend(model,'flash'),torch.no_grad():
            model(source,time,text,y_mask=mask)
            assert len(calls)==expected_sites
            assert any(q[2]!=k[2] for _,q,k,_ in calls)
            assert any(kind=='native' and mask is not None for kind,_,_,mask in calls)
            raise RuntimeError('cancelled')
    assert all(module.__dict__.get('forward') is before[name] for name,module in model.named_modules())


def test_mask_and_training_only_resolution_remain_shared(monkeypatch):
    model=torch.nn.Sequential(SelfAttention(64,4,qkv_bias=True))
    data=torch.randn(2,5,64,requires_grad=True)
    mask=torch.ones(2,1,5,5,dtype=torch.bool);mask[:,:,:,4]=False
    expected=model[0](data,attn_mask=mask)
    def forbidden(*a,**k):raise AssertionError('untrainable or maskless kernel selected')
    monkeypatch.setitem(BACKENDS,'sage',replace(BACKENDS['sage'],fn=forbidden,needs_half_dtype=False,
                                             allowed_head_dims=None))
    with attention_backend(model,'sage'):
        actual=model[0](data,attn_mask=mask)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        actual.square().mean().backward()
        assert torch.isfinite(data.grad).all()
        with torch.no_grad():torch.testing.assert_close(model[0](data,attn_mask=mask),expected,rtol=0,atol=0)


@pytest.mark.parametrize('backend',['sla','fa4','bogus'])
def test_non_shared_selection_refused_before_modification(backend):
    model,_=fixture()
    with pytest.raises(ValueError):install_attention(model,backend)
    assert all('forward' not in module.__dict__ for module in model.modules())


def test_public_pipeline_selection_and_restore(monkeypatch):
    from iris_3b_generation_test import manager,request
    pipeline=manager();model=pipeline.iris_3b_components['transformer']
    calls=[]
    def kernel(q,k,v,**kwargs):
        calls.append(q.shape)
        return BACKENDS['native'].fn(q,k,v,**kwargs)
    monkeypatch.setitem(BACKENDS,'flash',replace(BACKENDS['flash'],fn=kernel,needs_half_dtype=False))
    result=pipeline._generate_txt2img_iris_3b(request()|{'attention_type':'flash'})
    assert result[0].size==(8,12) and calls
    assert all('forward' not in module.__dict__ for module in model.modules())


def test_public_preflight_refuses_legacy_implementation():
    from iris_3b_generation_test import manager,request
    pipeline=manager()
    with pytest.raises(ValueError,match='conduit'):
        pipeline._generate_txt2img_iris_3b(request()|{'attention_impl':'diffusers'})
    assert not pipeline.iris_3b_components['text_encoder'].moves


@pytest.mark.parametrize('method',['lora','full'])
def test_real_trainer_selected_backend_checkpoint_replay(tmp_path,monkeypatch,method):
    from iris_3b_full_trainer_test import setup
    from core.training.lora_trainer import LoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    initial,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    calls=[]
    def kernel(q,k,v,**kwargs):
        calls.append(torch.is_grad_enabled())
        return BACKENDS['native'].fn(q,k,v,**kwargs)
    monkeypatch.setitem(BACKENDS,'flash',replace(BACKENDS['flash'],fn=kernel,needs_half_dtype=False))
    trainer_type=LoRATrainer if method=='lora' else FullParameterTrainer
    owner=trainer_type(model_path=str(root),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        attention_backend='flash',
        train_config={'seed':17,'text_encoding_mode':'pre_encoded_cache','gradient_checkpointing':True})
    try:
        owner.train([data],num_epochs=1,total_steps=1,batch_size=1,
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[32],text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu')
        assert calls and all(calls)
        assert (owner.output_dir/'run_step_000001.safetensors').is_file()
    finally:owner.cleanup()


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
@pytest.mark.parametrize('training',[False,True])
def test_fp32_weights_autocast_matches_native_output_and_gradients(dtype,training):
    native,_=fixture();native.requires_grad_(training)
    routed=deepcopy(native)
    source,time,text,mask=inputs()
    x=source.clone().requires_grad_(training);y=source.clone().requires_grad_(training)
    with torch.set_grad_enabled(training),torch.autocast('cpu',dtype=dtype):
        expected=native(x,time,text,y_mask=mask).x
        with attention_backend(routed,'native'):
            actual=routed(y,time,text,y_mask=mask).x
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        if training:
            actual.float().square().mean().backward()
            expected.float().square().mean().backward()
            torch.testing.assert_close(y.grad,x.grad,rtol=0.02,atol=2e-6)
            for name,parameter in native.named_parameters():
                other=dict(routed.named_parameters())[name]
                if parameter.grad is None:assert other.grad is None
                else:torch.testing.assert_close(other.grad,parameter.grad,rtol=0.02,atol=2e-6)


def test_autocast_routes_half_inputs_to_external_backend(monkeypatch):
    model=torch.nn.Sequential(SelfAttention(64,4,qkv_bias=True))
    seen=[]
    native=BACKENDS['native'].fn
    def kernel(q,k,v,**kwargs):
        seen.append((q.dtype,k.dtype,v.dtype))
        return native(q,k,v,**kwargs)
    monkeypatch.setitem(BACKENDS,'flash',replace(BACKENDS['flash'],fn=kernel))
    with attention_backend(model,'flash'),torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        model(torch.randn(2,5,64))
    assert seen==[(torch.bfloat16,)*3]


@pytest.mark.parametrize('autocast',[False,True])
def test_invalid_qkv_dtypes_still_refused(autocast):
    model=torch.nn.Sequential(SelfAttention(64,4,qkv_bias=True))
    q=torch.randn(1,4,5,16,dtype=torch.float64 if autocast else torch.float32)
    k=q.clone();v=q.float() if autocast else q.bfloat16()
    with attention_backend(model,'native'),torch.autocast('cpu',enabled=autocast,dtype=torch.bfloat16):
        kernel=model[0].forward.__func__.__globals__['scaled_dot_product']
        with pytest.raises(ValueError,match='same dtype'):kernel(q,k,v)
