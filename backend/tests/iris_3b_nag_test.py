"""Iris attention-space NAG math, CFG batches and cleanup."""
import pytest
import torch
from iris_3b_generation_test import manager, request
from iris_3b_full_trainer_test import setup, cpu_threads
from iris_3b_native_test import fixture_model
from core.models.iris_3b.nag import guide_attention, resolve_nag
from core.models.iris_3b.runtime import sample, IrisCancelled
from core.models.iris_3b.vendor.nn.attention import JointAttention
from core.models.iris_3b.vendor.models.blocks.single_stream import SingleStreamBlock

@pytest.mark.parametrize("start",[0,2])
def test_attention_norm_oracle_preserves_text_and_unconditional_branch(start):
    controls=resolve_nag(dict(nag_enable=True,nag_scale=4.,nag_tau=1.3,nag_alpha=.4))
    output=torch.randn(start+4,4,9,8)
    pos=output[start:start+2,:,3:].transpose(1,2).reshape(2,6,32)
    neg=output[-2:,:,3:].transpose(1,2).reshape(2,6,32)
    g=4*pos-3*neg
    ratio=torch.linalg.vector_norm(g,dim=-1,keepdim=True)/(torch.linalg.vector_norm(pos,dim=-1,keepdim=True)+1e-8)
    expected=.4*g*torch.minimum(ratio,torch.full_like(ratio,1.3))/(ratio+1e-8)+.6*pos
    result=guide_attention(output,(2,start,3,controls))
    torch.testing.assert_close(result[start:start+2,:,3:].transpose(1,2).reshape(2,6,32),expected)
    torch.testing.assert_close(result[-2:,:,3:],result[start:start+2,:,3:],rtol=0,atol=0)
    torch.testing.assert_close(result[:,:,:3],output[:,:,:3],rtol=0,atol=0)
    if start:torch.testing.assert_close(result[:start],output[:start],rtol=0,atol=0)

@pytest.mark.parametrize("cfg_scale",[1.,3.])
@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
def test_native_nag_keeps_image_streams_identical_and_restores_attention(cfg_scale,sampler):
    model,cfg,positive,negative=fixture_model()
    from core.models.iris_3b.vendor.models import IrisDiT
    cfg.model.adaln_zero_init=False
    model=IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    saved=[(m,m.__dict__.get("forward")) for m in model.modules()]
    states=[];handles=[]
    def check(module,args):
        x=args[0];b=2;start=0 if cfg_scale==1 else b
        if x.shape[0] in (4,6):
            torch.testing.assert_close(x[start:start+b],x[-b:],rtol=2e-6,atol=2e-7)
            states.append(x.shape[0])
    for m in model.modules():
        if isinstance(m,(JointAttention,SingleStreamBlock)):handles.append(m.register_forward_pre_hook(check))
    kwargs=dict(height=8,width=12,steps=3,cfg_scale=cfg_scale,seed=12,device="cpu",sampler=sampler)
    try:
        result=sample(model,cfg,positive,negative,**kwargs,guidance=dict(nag_enable=True,nag_sigma_end=.5),nag_negative=negative)
        plain=sample(model,cfg,positive,negative,**kwargs)
        assert states and torch.isfinite(result).all() and not torch.equal(result,plain)
        noop=sample(model,cfg,positive,negative,**kwargs,guidance=dict(nag_enable=True,nag_scale=1.))
        torch.testing.assert_close(noop,plain,rtol=0,atol=0)
    finally:
        for h in handles:h.remove()
    assert all(m.__dict__.get("forward") is prior for m,prior in saved)

@pytest.mark.parametrize("key,value",[("nag_enable",1),("nag_tau",0),("nag_alpha",1.1),("nag_sigma_end",-1.),("nag_scale",float("nan")),("nag_negative_prompt",None)])
def test_invalid_nag_controls_are_rejected(key,value):
    with pytest.raises(ValueError):resolve_nag({key:value})

def test_public_generation_nag_and_cancel_restore_devices():
    owner=manager()
    image,_,_=owner._generate_txt2img_iris_3b(request()|dict(nag_enable=True,nag_negative_prompt="bad fox"))
    assert image.size==(8,12)
    with pytest.raises(IrisCancelled):
        owner._generate_txt2img_iris_3b(request()|dict(nag_enable=True),step_callback=lambda *a:setattr(owner,"cancel_requested",True))
    assert owner.iris_3b_components["text_encoder"].moves[-1]=="cpu"

@pytest.mark.parametrize("method",["full","lora"])
def test_actual_training_sample_nag(tmp_path,monkeypatch,method):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    original,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");original.cleanup()
    kind=FullParameterTrainer if method=="full" else LoRATrainer
    owner=kind(model_path=str(root),output_dir=str(tmp_path/"nag-run"),device="cpu",weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,attention_backend="native",train_config=dict(seed=17,text_encoding_mode="pre_encoded_cache"))
    seen=[]
    original_encode=owner.iris_3b_encoder.encode
    def encode(prompts):
        seen.extend(prompts)
        return original_encode(prompts)
    monkeypatch.setattr(owner.iris_3b_encoder,"encode",encode)
    try:
        owner.train([data],num_epochs=1,total_steps=1,batch_size=1,save_every_n_steps=1,sample_every_n_steps=1,sample_prompts=[dict(positive="fox",negative="blue cat")],sample_width=32,sample_height=32,sample_steps=2,sample_sampler="heun",sample_nag_enable=True,sample_nag_negative_prompt="bad fox",enable_bucketing=False,base_resolutions=[32],text_encoding_mode="pre_encoded_cache",latent_encoding_mode="onthefly_gpu")
        assert "bad fox" in seen
        assert list(owner.output_dir.rglob("step_*_sample_*.webp"))
        assert owner.transformer.training
    finally:owner.cleanup()

def test_nag_yaml_and_runner_controls_preserve_zero_cutoff():
    from core.training.training_config import _build_sample_section
    from core.training.train_runner import _resolve_training_sample_config
    values=dict(nag_enable=True,nag_scale=4.,nag_tau=1.3,nag_alpha=.4,nag_sigma_end=0.,nag_negative_prompt="bad fox")
    section=_build_sample_section({"sample_"+key:value for key,value in values.items()},[dict(positive="fox",negative="cat")],"iris_3b")
    resolved=_resolve_training_sample_config({"sample":section},arch="iris_3b")
    assert {key:section[key] for key in values}==values
    assert {key:resolved[key] for key in values}==values

@pytest.mark.parametrize("cutoff",[0.,3.,100000.])
def test_cutoff_uses_noise_to_signal_sigma_and_nested_hooks_restore(cutoff):
    from core.models.iris_3b.attention import attention_backend
    model,cfg,positive,negative=fixture_model()
    seen=[]
    handle=model.register_forward_pre_hook(lambda _,args:seen.append((args[0].shape[0],float(args[1][0]))))
    with attention_backend(model,"native"):
        saved=[(m,m.__dict__.get("forward")) for m in model.modules()]
        sample(model,cfg,positive,negative,height=8,width=12,steps=3,cfg_scale=1.,seed=12,device="cpu",sampler="euler",guidance=dict(nag_enable=True,nag_sigma_end=cutoff),nag_negative=negative)
        assert all(m.__dict__.get("forward") is prior for m,prior in saved)
    handle.remove()
    for batch,time in seen:
        s=time/cfg.flow.num_train_timesteps
        expected=cutoff==0 or s/max(1-s,1e-8)>=cutoff
        assert batch==(4 if expected else 2)

@pytest.mark.parametrize("topology",["residual","hybrid"])
def test_rewired_model_nag_preserves_topology_and_attention_cleanup(topology):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import restore_topology, stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    model,cfg,spec=fixture()
    if topology=="hybrid":spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    restore_topology(model,spec)
    _,_,positive,negative=fixture_model()
    before=model.forward
    kwargs=dict(height=16,width=16,steps=2,cfg_scale=3.,seed=12,device="cpu",sampler="heun")
    plain=sample(model,cfg,positive,negative,**kwargs)
    output=sample(model,cfg,positive,negative,**kwargs,guidance=dict(nag_enable=True,nag_sigma_end=0),nag_negative=negative)
    assert torch.isfinite(output).all() and not torch.equal(output,plain)
    assert model.forward==before


def test_attention_exception_restores_nested_route(monkeypatch):
    from core.models.iris_3b.attention import attention_backend
    model,cfg,positive,negative=fixture_model()
    def fail(*args):raise RuntimeError("injected attention failure")
    monkeypatch.setattr(model.blocks[0].attn.proj_x,"forward",fail)
    with attention_backend(model,"native"):
        saved=[(m,m.__dict__.get("forward")) for m in model.modules()]
        with pytest.raises(RuntimeError,match="injected attention"):
            sample(model,cfg,positive,negative,height=8,width=12,steps=2,cfg_scale=3.,seed=12,device="cpu",sampler="euler",guidance=dict(nag_enable=True),nag_negative=negative)
        assert all(m.__dict__.get("forward") is prior for m,prior in saved)
