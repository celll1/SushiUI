"""Full K/V query tiling preserves native Iris math, masks and training state."""
from copy import deepcopy
from dataclasses import replace
import math
import pytest
import torch
import torch.nn.functional as F
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_component_contract_test import package
from iris_3b_quantization_test import fixture,cpu_only
from iris_3b_attention_test import inputs
from core.models.iris_3b.attention import full_kv_attention,attention_backend
from core.attention.contracts import AttentionMode


@pytest.mark.parametrize("dtype",[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize("mask_kind",["none","key_bool","query_bool","query_additive","matrix"])
@pytest.mark.parametrize("chunk",[1,4,30])
def test_full_kv_output_and_qkv_gradients(dtype,mask_kind,chunk):
    torch.manual_seed(613)
    tensors=[torch.randn(2,h,n,8,dtype=dtype) for h,n in [(4,11),(2,13),(2,13)]]
    q,k,v=[x.clone().requires_grad_() for x in tensors]
    qr,kr,vr=[x.double().requires_grad_() for x in tensors]
    mask=None
    if mask_kind=="key_bool":
        mask=torch.ones(2,1,1,13,dtype=torch.bool);mask[...,3]=False
    if mask_kind=="query_bool":
        mask=torch.ones(2,1,11,13,dtype=torch.bool);mask[...,::2,3]=False;mask[...,2,:]=False
    if mask_kind=="query_additive":
        mask=torch.randn(2,1,11,13,dtype=dtype)*.1;mask[...,::2,3]=-float("inf");mask[...,2,:]=-float("inf")
    if mask_kind=="matrix":
        mask=torch.ones(11,13,dtype=torch.bool);mask[::2,3]=False
    scores=(qr @ kr.repeat_interleave(2,dim=1).transpose(-1,-2))/math.sqrt(8)
    if mask is not None:
        scores=scores.masked_fill(~mask,-float("inf")) if mask.dtype==torch.bool else scores+mask.double()
    nonempty=torch.isfinite(scores).any(-1,keepdim=True)
    weights=torch.where(nonempty,scores,torch.zeros_like(scores)).softmax(-1)*nonempty
    expected=weights @ vr.repeat_interleave(2,dim=1)
    actual=full_kv_attention(q,k,v,backend="native",attn_mask=mask,enable_gqa=True,
        mode=AttentionMode.TRAINING,query_chunk_tokens=chunk)
    tolerance={torch.float32:2e-6,torch.float16:.003,torch.bfloat16:.025}[dtype]
    torch.testing.assert_close(actual.double(),expected,rtol=tolerance,atol=tolerance)
    expected.square().sum().backward();actual.float().square().sum().backward()
    for x,y in zip((q,k,v),(qr,kr,vr)):
        torch.testing.assert_close(x.grad.double(),y.grad,rtol=tolerance*4,atol=tolerance*4)


@pytest.mark.parametrize("packed",[False,True])
@pytest.mark.parametrize("checkpoint",[False,True])
@pytest.mark.parametrize("chunk",[3,1000])
def test_native_model_all_gradients_with_checkpoint_and_packed_base(packed,checkpoint,chunk):
    from core.models.iris_3b.quantization import convert_model
    native,_=fixture();native.requires_grad_(True).train()
    if packed:convert_model(native,"int8_convrot")
    routed=deepcopy(native)
    for model in (native,routed):model.activation_checkpointing="full" if checkpoint else "none"
    source,time,text,mask=inputs();mask[:,-2:]=0
    x=source.clone().requires_grad_();y=source.clone().requires_grad_()
    expected=native(x,time,text,y_mask=mask).x
    with attention_backend(routed,"native",query_chunk_tokens=chunk):
        actual=routed(y,time,text,y_mask=mask).x
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
        expected.square().mean().backward();actual.square().mean().backward()
        torch.testing.assert_close(y.grad,x.grad,rtol=2e-4,atol=2e-6)
        for name,p in native.named_parameters():
            other=dict(routed.named_parameters())[name]
            if p.grad is None:assert other.grad is None
            else:torch.testing.assert_close(other.grad,p.grad,rtol=3e-4,atol=2e-6)


def test_dispatch_keeps_full_keys_and_slices_only_query_masks(monkeypatch):
    import core.models.iris_3b.attention as attention
    original=attention.dispatch_attention;seen=[]
    q=torch.randn(2,4,11,8);k=torch.randn(2,2,13,8);v=k.clone()
    mask=torch.randn(2,1,11,13)
    def dispatch(part,key,value,**kw):
        seen.append((part.clone(),key,value,kw["attn_mask"].clone()))
        return original(part,key,value,**kw)
    monkeypatch.setattr(attention,"dispatch_attention",dispatch)
    full_kv_attention(q,k,v,backend="native",attn_mask=mask,enable_gqa=True,
        mode=AttentionMode.INFERENCE,query_chunk_tokens=4)
    assert len(seen)==3
    for index,(part,key,value,part_mask) in enumerate(seen):
        start=index*4;end=min(11,start+4)
        assert key is k and value is v
        torch.testing.assert_close(part,q[...,start:end,:],rtol=0,atol=0)
        torch.testing.assert_close(part_mask,mask[...,start:end,:],rtol=0,atol=0)


def test_nag_runs_after_complete_query_output_and_context_restores(monkeypatch):
    from core.models.iris_3b.nag import resolve_nag
    model,_=fixture();source,time,text,mask=inputs()
    nag=(1,0,8,resolve_nag(dict(nag_enable=True,nag_scale=2.)))
    with torch.no_grad(),attention_backend(model,"native",nag=nag):expected=model(source,time,text,y_mask=mask).x
    previous={name:module.__dict__.get("forward") for name,module in model.named_modules()}
    with pytest.raises(RuntimeError,match="cancel"):
        with torch.no_grad(),attention_backend(model,"native",nag=nag,query_chunk_tokens=3):
            actual=model(source,time,text,y_mask=mask).x
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
            raise RuntimeError("cancel")
    assert all(module.__dict__.get("forward") is previous[name] for name,module in model.named_modules())


@pytest.mark.parametrize("value",[-1,True,1.5,"4"])
def test_invalid_raw_chunk_before_weights(package,tmp_path,monkeypatch,value):
    from core.training.full_parameter_trainer import FullParameterTrainer
    def forbidden(*args,**kw):pytest.fail("invalid chunk reached Iris weights")
    monkeypatch.setattr("core.models.iris_3b.loader.load_components",forbidden)
    with pytest.raises(ValueError,match="Iris full-KV query chunk"):
        FullParameterTrainer(model_path=str(package),output_dir=str(tmp_path/"invalid"),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,
            train_config=dict(qwen_full_kv_query_chunk_tokens=value))


@pytest.mark.parametrize("method",["lora","full_finetune"])
def test_public_yaml_edit_round_trip(package,tmp_path,method):
    import yaml
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator,preserve_unmodelled_train_keys
    request=TrainingRunCreateRequest(base_model_path=str(package),training_method=method,total_steps=4,
        qwen_full_kv_query_chunk_tokens=3)
    generate=getattr(TrainingConfigGenerator,"generate_"+method+"_config")
    kwargs=dict(run_name="chunk",base_model_path=str(package),output_dir=str(tmp_path))
    original=generate(request.model_dump(),**kwargs)
    cleared=generate(dict(request.model_dump(),qwen_full_kv_query_chunk_tokens=0),**kwargs)
    result,preserved=preserve_unmodelled_train_keys(original,cleared)
    assert yaml.safe_load(original)["config"]["process"][0]["train"]["qwen_full_kv_query_chunk_tokens"]==3
    assert yaml.safe_load(result)["config"]["process"][0]["train"]["qwen_full_kv_query_chunk_tokens"]==0
    assert not preserved


@pytest.mark.parametrize("method",["full","lora"])
@pytest.mark.parametrize("hybrid",[False,True])
@pytest.mark.parametrize("checkpoint",[False,True])
def test_real_train_save_optimizer_resume_and_sample_context(tmp_path,monkeypatch,method,hybrid,checkpoint):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.models.iris_3b.loader import save_model
    from core.models.iris_3b.residual_unet import stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    seed_owner,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");seed_owner.cleanup()
    config=dict(seed=17,qwen_full_kv_query_chunk_tokens=3,text_encoding_mode="pre_encoded_cache",gradient_checkpointing=checkpoint)
    if hybrid:
        from iris_3b_rewiring_test import fixture as hybrid_fixture
        model,cfg,spec=hybrid_fixture();root=save_model(model,cfg,tmp_path/"hybrid.safetensors")
        config.update(dit_rewiring_mode="configure",dit_rewiring_spec=default_hybrid_spec(spec,stream_widths(cfg.model)))
    cls=FullParameterTrainer if method=="full" else LoRATrainer
    args=dict(model_path=str(root),output_dir=str(tmp_path/"chunk"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",mixed_precision=False,attention_backend="native",train_config=config)
    if method=="lora":args.update(lora_rank=4,lora_alpha=6)
    owner=cls(**args)
    import core.models.iris_3b.attention as attention
    calls=[];dispatch=attention.dispatch_attention
    def tracked(q,k,v,**kw):
        calls.append((q.shape[-2],k.shape[-2]))
        return dispatch(q,k,v,**kw)
    monkeypatch.setattr(attention,"dispatch_attention",tracked)
    def run(trainer,steps):
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,optimizer_type="adamw",
            save_every_n_steps=2,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
            text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu",multi_noise_timesteps=2,gradient_accumulation_steps=2)
    try:
        before=deepcopy(owner.transformer.state_dict());run(owner,2)
        assert calls and all(q<=3 for q,k in calls) and any(k>q for q,k in calls)
        assert any(not torch.equal(value,owner.transformer.state_dict()[name]) for name,value in before.items())
        saved=next(owner.output_dir.glob("*step_000002.safetensors"))
        # Sampling's temporary default routing must restore the training closure.
        forwards={name:module.__dict__.get("forward") for name,module in owner.transformer.named_modules()}
        with attention_backend(owner.transformer,"native"):pass
        assert all(module.__dict__.get("forward") is forwards[name] for name,module in owner.transformer.named_modules())
        owner.cleanup()
        resumed=cls(**dict(args,resume_from_checkpoint=str(saved)))
        try:
            restored=[];original=resumed.load_optimizer_state
            def load(*a,**kw):
                value=original(*a,**kw);restored.append(value);return value
            monkeypatch.setattr(resumed,"load_optimizer_state",load)
            run(resumed,4)
            assert restored==[True] and list(resumed.output_dir.glob("*step_000004.safetensors"))
        finally:resumed.cleanup()
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("strict",[False,True])
def test_public_negative_chunk_refuses(package,strict):
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError):
        TrainingRunCreateRequest(base_model_path=str(package),training_method="lora",
            strict_validation=strict,qwen_full_kv_query_chunk_tokens=-1)


def test_bad_query_mask_refuses():
    with pytest.raises(ValueError,match="query-dependent mask"):
        full_kv_attention(torch.randn(1,2,11,8),torch.randn(1,2,13,8),torch.randn(1,2,13,8),
            backend="native",attn_mask=torch.ones(1,1,10,13,dtype=torch.bool),enable_gqa=False,
            mode=AttentionMode.TRAINING,query_chunk_tokens=4)


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
@pytest.mark.parametrize("training",[False,True])
def test_chunked_external_dispatch_keeps_autocast_and_mode(monkeypatch,dtype,training):
    from core.models.iris_3b.vendor.nn.attention import SelfAttention
    from core.attention.registry import BACKENDS
    model=torch.nn.Sequential(SelfAttention(256,4,qkv_bias=True)).requires_grad_(training)
    native=deepcopy(model);data=torch.randn(2,9,256)
    x=data.clone().requires_grad_(training);y=data.clone().requires_grad_(training)
    seen=[];kernel=BACKENDS["native"].fn
    def external(q,k,v,**kw):
        seen.append((q.shape[1],k.shape[1],q.dtype,k.dtype,v.dtype))
        return kernel(q,k,v,**kw)
    monkeypatch.setitem(BACKENDS,"flash",replace(BACKENDS["flash"],fn=external))
    with torch.set_grad_enabled(training),torch.autocast("cpu",dtype=dtype):
        expected=native(x)
        with attention_backend(model,"flash",query_chunk_tokens=3):actual=model(y)
        torch.testing.assert_close(actual,expected,rtol=.025,atol=.004)
        if training:
            actual.float().square().mean().backward();expected.float().square().mean().backward()
            torch.testing.assert_close(y.grad,x.grad,rtol=.03,atol=.0001)
            for left,right in zip(model.parameters(),native.parameters()):
                torch.testing.assert_close(left.grad,right.grad,rtol=.04,atol=.0001)
    assert seen==[(3,9,dtype,dtype,dtype)]*3
