"""Controlled native solvers versus independent projection hooks and actual trainer previews."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from api.training_media import _params_from_xmp as sample_metadata
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from PIL import Image
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_control_trainer_test import make
from iris_3b_control_network_test import models
from iris_3b_rewiring_test import fixture
from core.models.iris_3b.vendor.text.base import TextEncoding
from core.models.iris_3b.control_network import IrisLLLiteControl,target_projections
from core.models.iris_3b.runtime import sample,IrisCancelled


class ProjectionOracle(nn.Module):
    def __init__(self,base,network,field,profile,strength):
        super().__init__();self.base=base
        object.__setattr__(self,"control",network)
        self.field=field;self.profile=profile;self.strength=strength;self.batches=[]
    def __getattr__(self,name):
        try:return super().__getattr__(name)
        except AttributeError:return getattr(super().__getattr__("base"),name)
    def forward(self,x,time,text,**kwargs):
        copies=x.shape[0]//self.field.shape[0]
        values=self.field.repeat(copies,1,1,1)
        self.batches.append(x.shape[0]);handles=[]
        full_grid=tuple(v//self.base.cfg.patch_size for v in x.shape[-2:])
        for name,projection in target_projections(self.base).items():
            parts=name.split(".");stream,index=parts[0],int(parts[1])
            coarse=self.profile!="native" and (1<=index<3 if stream=="blocks" else index==1)
            grid=tuple(n//2 for n in full_grid) if coarse else full_grid
            tokens=F.avg_pool2d(values,(values.shape[-2]//grid[0],values.shape[-1]//grid[1])).flatten(2).transpose(1,2)
            prefix=text.shape[1] if stream=="blocks" and len(parts)==3 else 0
            layer=self.control.residuals[name.replace(".","__")]
            def inject(module,args,layer=layer,tokens=tokens,prefix=prefix):
                source=args[0];rows=source[:,prefix:]
                down=F.linear(rows,layer.down.weight,layer.down.bias)
                residual=F.linear(F.linear(torch.cat((tokens,down),dim=-1),layer.mid.weight,layer.mid.bias),layer.up.weight,layer.up.bias)
                return (source+self.strength*torch.cat((torch.zeros_like(source[:,:prefix]),residual),dim=1),)
            handles.append(projection.register_forward_pre_hook(inject))
        try:return self.base(x,time,text,**kwargs)
        finally:
            for handle in handles:handle.remove()


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
@pytest.mark.parametrize("cfg_scale",[1.,2.5])
@pytest.mark.parametrize("nag",[False,True])
@pytest.mark.parametrize("batch",[1,2])
@pytest.mark.parametrize("schedule",["constant","linear"])
def test_runtime_control_matches_independent_projection_sampling(profile,sampler,cfg_scale,nag,batch,schedule):
    model=models(profile,True).eval();_,cfg,_=fixture();cfg.model=model.cfg
    control=IrisLLLiteControl(model,input_channels=4,conditioning_channels=5,rank=3)
    with torch.no_grad():
        for layer in control.residuals.values():layer.up.weight.normal_(std=.05)
    condition=torch.rand(batch,4,16,24)
    # Different image fields detect interleaved or implicit CFG/NAG repetition.
    if batch==2:condition[1].mul_(.2)
    context=control.context(condition,strength=.7)
    positive=TextEncoding(torch.randn(batch,8,2,32),torch.ones(batch,8,dtype=torch.long))
    negative=TextEncoding(torch.randn(1,8,2,32),torch.ones(1,8,dtype=torch.long))
    oracle=ProjectionOracle(deepcopy(model),deepcopy(control),context.field.values.detach().clone(),profile,.7)
    options=dict(height=16,width=24,steps=3,cfg_scale=cfg_scale,seed=17,device="cpu",sampler=sampler,
        guidance=dict(nag_enable=nag,nag_scale=3.,nag_alpha=.4,nag_sigma_end=.1,
            cfg_schedule_type=schedule,cfg_schedule_min=0.,cfg_schedule_max=1.7),
        nag_negative=negative if nag else None,attention_type="native")
    base=deepcopy(model.state_dict());weights=deepcopy(control.state_dict())
    expected=sample(oracle,cfg,positive,negative,**options)
    actual=sample(model,cfg,positive,negative,control_context=context,**options)
    torch.testing.assert_close(actual,expected,rtol=3e-5,atol=3e-7)
    assert oracle.batches and max(oracle.batches)==batch*((2 if cfg_scale>1 or schedule!="constant" else 1)+(1 if nag else 0))
    for k,v in base.items():assert torch.equal(v,model.state_dict()[k]),k
    for k,v in weights.items():assert torch.equal(v,control.state_dict()[k]),k
    assert all(p.grad is None for p in control.parameters())
    assert not any(m._forward_pre_hooks for m in model.modules())


def image_source(path):
    values=np.zeros((24,48,3),dtype=np.uint8)
    values[:,:,0]=np.arange(48,dtype=np.uint8)[None,:]*5
    values[:,:,1]=np.arange(24,dtype=np.uint8)[:,None]*9
    values[:,:,2]=90
    Image.fromarray(values).save(path)


@pytest.mark.parametrize("control_type",["lllite","standard"])
@pytest.mark.parametrize("mode",["paired","outpaint_rgb","outpaint_mask"])
@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
@pytest.mark.parametrize("nag",[False,True])
@pytest.mark.parametrize("explicit",[False,True])
def test_actual_control_preview_native_output_and_known_pixels(tmp_path,monkeypatch,mode,sampler,nag,explicit,control_type):
    from core.training.ops import iris_3b_ops
    from core.models.iris_3b.control_sampling import prepare
    from core.pipeline_backends.iris_3b import pixels_to_image
    from core.training.arch.base_arch import SampleContext
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    path=data.items[0]["image_path"];image_source(path)
    data.items[0].update(width=48,height=24,reference_images=[path])
    owner=make(root,tmp_path/"control/run","preprocessor" if mode=="paired" else "outpaint",
        outpaint_mask_channel=mode!="outpaint_rgb",outpaint_edge_feather_min_px=2,outpaint_edge_feather_max_px=2,controlnet_type=control_type)
    owner._training_datasets=[data]
    with torch.no_grad():
        if control_type=="lllite":
            for layer in owner.controlnet.residuals.values():layer.up.weight.normal_(std=.05)
        else:
            for layer in owner.controlnet.outputs.values():layer.weight.normal_(std=.03)
    options=dict(prompt="red fox",height=32,width=32,num_inference_steps=3,guidance_scale=2.5,
        seed=17,sampler=sampler,negative_prompt="cat",nag_enable=nag,nag_scale=3.,nag_alpha=.4,
        condition_image_path=path if explicit else None)
    ctx=SampleContext(**options)
    base=deepcopy(owner.transformer.state_dict());control=deepcopy(owner.controlnet.state_dict())
    captured=[];original=iris_3b_ops.sample
    def observe(model,cfg,positive,negative,**kwargs):
        assert kwargs["control_context"].field.values.shape[0]==1
        assert not kwargs["control_context"].field.values.requires_grad
        result=original(model,cfg,positive,negative,**kwargs);captured.append(result)
        return result
    monkeypatch.setattr(iris_3b_ops,"sample",observe)
    model_mode=owner.transformer.training;control_mode=owner.controlnet.training
    try:
        result=owner.generate_sample(**options)
        assert result.size==(32,32) and result.mode=="RGB" and len(captured)==1
        if mode!="paired":
            with torch.no_grad():prepared=prepare(owner,ctx)
            known=prepared["mask"]==0
            torch.testing.assert_close(captured[0]*known,prepared["source"]*known,rtol=0,atol=0)
            expected=np.asarray(Image.open(path).resize((32,32),Image.Resampling.LANCZOS))
            assert np.array_equal(np.asarray(result)[known[0,0].numpy()],expected[known[0,0].numpy()])
            assert prepared["control_context"].network.encoder.input_channels==(3 if mode=="outpaint_rgb" else 4)
        for k,v in base.items():assert torch.equal(v,owner.transformer.state_dict()[k]),k
        for k,v in control.items():assert torch.equal(v,owner.controlnet.state_dict()[k]),k
        assert owner.transformer.training==model_mode and owner.controlnet.training==control_mode
        assert not any(m._forward_pre_hooks for m in owner.transformer.modules())
    finally:owner.cleanup()


@pytest.mark.parametrize("bad",["batch","canvas","field","strength","region","network"])
def test_runtime_control_refuses_wrong_context_before_sampling_rng(bad):
    from core.models.iris_3b.control_conditioning import IrisControlField
    from core.training.partition import PartitionBox
    model=models("native",True).eval();_,cfg,_=fixture();cfg.model=model.cfg
    network=IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3)
    context=network.context(torch.rand(1,3,16,24),strength=1.)
    if bad=="batch":context=replace(context,field=IrisControlField(context.field.values.repeat(2,1,1,1),4))
    if bad=="canvas":context=replace(context,field=IrisControlField(context.field.values[...,:16],4))
    if bad=="field":context=replace(context,field=object())
    if bad=="strength":context=replace(context,strength=float("nan"))
    if bad=="region":context=replace(context,box=PartitionBox(0,0,4,6))
    if bad=="network":context=replace(context,network=object())
    encoding=TextEncoding(torch.randn(1,8,2,32),torch.ones(1,8,dtype=torch.long))
    rng=torch.get_rng_state().clone();before=deepcopy(model.state_dict())
    with pytest.raises(ValueError,match="Iris control|Iris sampling"):
        sample(model,cfg,encoding,None,height=16,width=24,steps=2,cfg_scale=1.,seed=17,
            device="cpu",sampler="euler",control_context=context)
    assert torch.equal(rng,torch.get_rng_state())
    for k,v in before.items():assert torch.equal(v,model.state_dict()[k])


@pytest.mark.parametrize("failure",["callback","projection","missing"])
@pytest.mark.parametrize("mode",["preprocessor","outpaint"])
def test_preview_failure_restores_modes_hooks_weights_rng_and_existing_gradients(tmp_path,monkeypatch,failure,mode):
    from core.models.iris_3b.control_sampling import prepare
    from core.training.arch.base_arch import SampleContext
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    path=data.items[0]["image_path"];data.items[0]["reference_images"]=[path]
    owner=make(root,tmp_path/"control/run",mode);owner._training_datasets=[data]
    ctx=SampleContext(prompt="fox",width=32,height=32,num_inference_steps=3,guidance_scale=2.,seed=17,condition_image_path=path)
    prepared=prepare(owner,ctx)
    positive=owner.iris_3b_encoder.encode(["fox"])
    owner.transformer(torch.randn(1,3,32,32),torch.tensor([400.]),positive.embeddings,
        y_mask=positive.mask,control_context=prepared["control_context"]).x.square().mean().backward()
    gradients={k:p.grad.clone() for k,p in owner.controlnet.named_parameters()}
    base=deepcopy(owner.transformer.state_dict());control=deepcopy(owner.controlnet.state_dict())
    options=dict(prompt="fox",width=32,height=32,num_inference_steps=3,guidance_scale=2.,seed=17,
        nag_enable=True,nag_scale=3.,condition_image_path=path)
    if failure=="callback":
        def stop(*a):raise IrisCancelled("sample stop")
        options["step_progress_callback"]=stop
    if failure=="projection":
        projection=next(iter(target_projections(owner.transformer).values()))
        def fail(*a,**kw):
            assert projection._forward_pre_hooks
            raise RuntimeError("projection fault")
        monkeypatch.setattr(projection,"forward",fail)
    if failure=="missing":options["condition_image_path"]=str(tmp_path/"missing.png")
    forwards={id(m):m.__dict__.get("forward") for m in owner.transformer.modules()}
    rng=torch.get_rng_state().clone();model_mode=owner.transformer.training;module_mode=owner.controlnet.training
    try:
        with pytest.raises((IrisCancelled,RuntimeError,ValueError),match="sample stop|projection fault|cannot read"):
            owner.generate_sample(**options)
        assert owner.transformer.training==model_mode and owner.controlnet.training==module_mode
        assert next(owner.transformer.parameters()).device.type==next(owner.controlnet.parameters()).device.type=="cpu"
        assert torch.equal(rng,torch.get_rng_state())
        for k,v in base.items():assert torch.equal(v,owner.transformer.state_dict()[k])
        for k,v in control.items():assert torch.equal(v,owner.controlnet.state_dict()[k])
        for k,p in owner.controlnet.named_parameters():assert torch.equal(p.grad,gradients[k])
        assert not any(m._forward_pre_hooks for m in owner.transformer.modules())
        assert all(m.__dict__.get("forward") is forwards[id(m)] for m in owner.transformer.modules())
    finally:owner.cleanup()


@pytest.mark.parametrize("mode",["preprocessor","outpaint"])
@pytest.mark.parametrize("text_mode",["onthefly_gpu","swap_onthefly","pre_encoded_cache","cpu_prefetch"])
def test_actual_training_loop_saves_conditioned_preview_pngs(tmp_path,monkeypatch,mode,text_mode):
    from core.training.ops import iris_3b_ops
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    path=data.items[0]["image_path"];data.items[0]["reference_images"]=[path]
    owner=make(root,tmp_path/"control/run",mode,train_config=dict(text_encoding_mode=text_mode))
    calls=[];original=iris_3b_ops.sample
    def observe(*args,**kwargs):
        assert kwargs["control_context"].network is owner.controlnet
        calls.append(sum(layer.up.weight.abs().sum().item() for layer in owner.controlnet.residuals.values()))
        return original(*args,**kwargs)
    monkeypatch.setattr(iris_3b_ops,"sample",observe)
    try:
        owner.train([data],num_epochs=1,total_steps=1,batch_size=1,multi_noise_timesteps=1,
            save_every_n_steps=1,sample_every_n_steps=1,sample_width=32,sample_height=32,
            sample_steps=2,sample_sampler="heun",sample_guidance_scale=1.,sample_seed=17,
            sample_cfg_schedule_type="linear",sample_cfg_schedule_min=0.,sample_cfg_schedule_max=1.7,
            sample_prompts=[dict(positive="red fox",negative="cat",condition_image_path=path)],
            enable_bucketing=False,base_resolutions=[32],latent_encoding_mode="onthefly_gpu",text_encoding_mode=text_mode)
        assert calls and calls[-1]>0
        files=list(owner.output_dir.rglob("step_*_sample_*.webp"))
        assert files
        for file in files:
            with Image.open(file) as image:
                assert image.size==(32,32) and sample_metadata(image.info.get("xmp"))["condition_image_path"]==path
                assert sample_metadata(image.info.get("xmp"))["cfg_schedule_type"]=="linear" and sample_metadata(image.info.get("xmp"))["sampler"]=="heun"
        assert (owner.output_dir/"run_step_000001.safetensors").is_file()
        assert not any(p.requires_grad or p.grad is not None for p in owner.transformer.parameters())
    finally:owner.cleanup()


@pytest.mark.parametrize("format",[None,"int8","int8_convrot","fp8","fp8_e5m2"])
@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
def test_packed_control_sampling_noop_and_base_isolation(format,sampler):
    from core.models.iris_3b.quantization import convert_model
    model=models("native",True).eval();_,cfg,_=fixture();cfg.model=model.cfg
    if format:assert convert_model(model,format)["converted"]>0
    network=IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3)
    context=network.context(torch.rand(2,3,16,24),strength=1.)
    encoding=TextEncoding(torch.randn(2,8,2,32),torch.ones(2,8,dtype=torch.long))
    negative=TextEncoding(torch.randn(1,8,2,32),torch.ones(1,8,dtype=torch.long))
    options=dict(height=16,width=24,steps=3,cfg_scale=1.,seed=17,device="cpu",sampler=sampler,
        guidance=dict(cfg_schedule_type="linear",cfg_schedule_min=0.,cfg_schedule_max=1.7,
            nag_enable=True,nag_scale=3.),nag_negative=negative,attention_type="native")
    before=deepcopy(model.state_dict())
    plain=sample(model,cfg,encoding,negative,**options)
    zero=sample(model,cfg,encoding,negative,control_context=context,**options)
    torch.testing.assert_close(zero,plain,rtol=0,atol=0)
    with torch.no_grad():
        for layer in network.residuals.values():layer.up.weight.normal_(std=.1)
    active=sample(model,cfg,encoding,negative,control_context=context,**options)
    assert torch.isfinite(active).all() and not torch.equal(active,plain)
    noop=sample(model,cfg,encoding,negative,control_context=replace(context,strength=0.),**options)
    torch.testing.assert_close(noop,plain,rtol=0,atol=0)
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])
    assert not any(m._forward_pre_hooks for m in model.modules())


def test_outpaint_preview_fixed_geometry_tracks_effective_run_seed(tmp_path,monkeypatch):
    from core.models.iris_3b.control_sampling import prepare
    from core.training.arch.base_arch import SampleContext
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    path=data.items[0]["image_path"];image_source(path)
    owner=make(root,tmp_path/"control/run","outpaint")
    try:
        assert owner.run_seed==17
        first=owner.get_outpaint_planner();assert first.seed==17
        ctx=SampleContext(prompt="fox",width=32,height=32,num_inference_steps=2,guidance_scale=1.,seed=17,condition_image_path=path)
        with torch.no_grad():
            a=prepare(owner,ctx);b=prepare(owner,replace(ctx,current_step=100))
        torch.testing.assert_close(a["mask"],b["mask"],rtol=0,atol=0)
        torch.testing.assert_close(a["control_context"].field.values,b["control_context"].field.values,rtol=0,atol=0)
        owner.run_seed=19
        second=owner.get_outpaint_planner();assert second is not first and second.seed==19
    finally:owner.cleanup()


@pytest.mark.parametrize("control_type",["lllite","standard"])
@pytest.mark.parametrize("mode",["on_the_fly","pre_generate"])
@pytest.mark.parametrize("paired",[False,True])
def test_actual_generated_condition_preview_honors_processing_and_paired_priority(tmp_path,monkeypatch,control_type,mode,paired):
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    path=data.items[0]["image_path"];image_source(path)
    ref=tmp_path/"paired.png";Image.new("RGB",(13,21),(71,92,114)).save(ref)
    data.items[0]["reference_images"]=[str(ref)] if paired else []
    owner=make(root,tmp_path/"preview",controlnet_type=control_type,
        condition_preprocessors=["invert"],condition_cache_mode=mode)
    owner._training_datasets=[data]
    original=owner.adapter.make_context;conditions=[]
    def observe(network,condition):
        conditions.append(condition.detach().clone());return original(network,condition)
    monkeypatch.setattr(owner.adapter,"make_context",observe)
    try:
        result=owner.generate_sample(prompt="bird",height=32,width=32,num_inference_steps=2,
            guidance_scale=2.,seed=17,sampler="euler",negative_prompt="cat")
        assert result.size==(32,32) and len(conditions)==1
        source=Image.open(ref if paired else path).convert("RGB")
        if not paired:source=Image.fromarray(255-np.asarray(source))
        expected=torch.from_numpy(np.asarray(source.resize((32,32),Image.Resampling.LANCZOS)).copy()).permute(2,0,1)[None].float()/255
        torch.testing.assert_close(conditions[0],expected,rtol=0,atol=0)
        entries=list(owner.condition_provider().folder.glob("*.png"))
        assert len(entries)==int(mode=="pre_generate" and not paired)
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()
