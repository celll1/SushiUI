"""Whole-reference banks with actual partitioned model/sampler execution."""
import pytest
import torch

from core.inference.partition_conditioning import bounded_reference_shape, resize_reference
from hybrid_anima_test import native


@pytest.mark.parametrize("shape,budget,multiple,patch,frames",[
    ((96,160),64,4,2,1),((28,44),48,2,1,1),((32,48),128,4,2,3)])
def test_reference_budget_retains_whole_field_and_fixed_noise(shape,budget,multiple,patch,frames):
    target=bounded_reference_shape(shape,budget,multiple=multiple,patch=patch,frames=frames)
    assert target[0]*target[1]*frames<=budget*patch*patch
    assert all(side%multiple==0 for side in target)
    noise=torch.randn(2,4,1,*shape)
    before=torch.get_rng_state().clone()
    sampled=resize_reference(noise,target)
    assert sampled.shape==(2,4,1,*target) and torch.equal(before,torch.get_rng_state())
    assert torch.equal(resize_reference(noise,shape),noise)
    with pytest.raises(ValueError):bounded_reference_shape(shape,multiple*multiple-1,multiple=multiple)


@pytest.mark.parametrize("route",["txt2img","img2img","inpaint"])
@pytest.mark.parametrize("refiner",[False,True])
def test_anima_partition_uses_bounded_global_bank_and_isolates_cfg(route,refiner):
    from anima_local_refiner_test import tiny,equip
    from anima_partition_generation_test import settings
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.inference.reference_style import StyleTransferConfig
    model=tiny().eval()
    if refiner:equip(model)
    cond=dict(prompt_embeds=torch.randn(1,3,12),t5_input_ids=None,t5_attn_mask=None,source_mask=None)
    initial=torch.randn(1,4,1,16,24)
    config=StyleTransferConfig(ref_k_strength=.7,adain_strength=.4,block_range=(0,1))
    seen=[]
    def observe(module,args,kwargs):
        context=getattr(module,"_style_ctx",None)
        seen.append((None if context is None else context.mode,kwargs.get("x",args[0] if args else None).shape[-2:],context))
    hook=model.register_forward_pre_hook(observe,with_kwargs=True)
    options=dict(anima_partition=dict(settings(),max_target_tokens=24))
    args=dict(transformer=model,scheduler=AnimaFlowMatchScheduler(),cond_embeds=cond,
        uncond_embeds=dict(cond,prompt_embeds=torch.zeros_like(cond["prompt_embeds"])),num_inference_steps=2,
        guidance_scale=2.,generator=torch.Generator().manual_seed(17),device="cpu",dtype=torch.float32,
        spectrum_params=options,style_cfg=config,style_ref_x0=initial,style_eps_ref=torch.randn_like(initial))
    if route=="txt2img":args.update(height=256,width=384)
    else:args.update(init_latents=initial,denoising_strength=1.)
    if route=="inpaint":args["mask_latents"]=torch.ones(1,1,1,16,24)
    try:
        result=getattr(ops,"sample_"+route)(**args)
    finally:hook.remove()
    assert result.shape==initial.shape and torch.isfinite(result).all()
    assert [mode for mode,_,_ in seen].count("capture")==2
    assert [mode for mode,_,_ in seen].count("inject")==4
    for mode,shape,ctx in seen:
        if mode=="capture":assert shape[0]*shape[1]//4<=24
    assert model._style_ctx is None


@pytest.mark.parametrize("profile",["generation_edit","layer_decompose"])
@pytest.mark.parametrize("combine",["stack","common_concept"])
def test_ming_partition_style_preserves_native_layer_and_releases_processors(profile,combine):
    from ming_image_01_style_generation_test import sampler,entries
    from ming_image_01_sampling_test import condition
    from core.models.ming_image_01.style_generation import normalize_styles,prepare_styles
    from core.models.ming_image_01.partition_generation import resolve_partition_plan,align_generation_plan
    value=sampler(profile,rewired=True)
    styles=prepare_styles(value.components.vae,normalize_styles(entries()),width=64,height=64,batch=1,seed=19,check_cancel=lambda:None)
    frames=2 if profile=="layer_decompose" else 1
    plan=align_generation_plan(value.components.transformer,resolve_partition_plan(
        dict(mode="manual",halo_tokens=0,layout=dict(axis="x",ratio=.5,first=None,second=None)),4,4,frames))
    args=dict(task="layer-decompose" if frames==2 else "text-to-image",conditioning=condition(),
        width=64,height=64,steps=2,cfg=2.,seed=19,requested_layers=1,output_type="latent",partition_plan=plan)
    if frames==2:args["reference_pixels"]=torch.randn(1,4,64,64)
    result=value.run(**args,styles=styles,style_combine_mode=combine,partition_reference_tokens=64)
    baseline=value.run(**args)
    assert all(torch.isfinite(x).all() for group in result for x in group.values)
    assert any(not torch.equal(a,b) for group,other in zip(result,baseline) for a,b in zip(group.values,other.values))
    assert value.pipe.transformer.style_executor is None and value.pipe.transformer.partition_executor is None
    assert all(not hasattr(block.attention,"_ming_style_info") for block in value.components.transformer.layers)


def test_anima_hybrid_partition_style_failure_releases_bank_and_allows_reuse(native):
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.inference.reference_style import StyleTransferConfig
    from anima_partition_generation_test import settings
    model,_=native
    model.eval()
    cond=dict(prompt_embeds=torch.randn(1,3,12),t5_input_ids=None,t5_attn_mask=None,source_mask=None)
    saved=[]
    def interrupt(module,args):
        context=getattr(module,"_style_ctx",None)
        if context is not None and context.mode=="inject":
            saved.append(context)
            raise RuntimeError("simulated prediction failure")
    args=dict(transformer=model,scheduler=AnimaFlowMatchScheduler(),cond_embeds=cond,uncond_embeds=cond,
        height=128,width=192,num_inference_steps=2,guidance_scale=2.,generator=torch.Generator().manual_seed(23),
        device="cpu",dtype=torch.float32,spectrum_params=dict(anima_partition=dict(settings(),max_target_tokens=24)),
        style_cfg=StyleTransferConfig(block_range=(0,6)),style_ref_x0=torch.randn(1,4,1,16,24),
        style_eps_ref=torch.randn(1,4,1,16,24))
    hook=model.register_forward_pre_hook(interrupt)
    try:
        with pytest.raises(RuntimeError,match="simulated"):ops.sample_txt2img(**args)
    finally:hook.remove()
    assert saved and not saved[0].store and model._style_ctx is None
    assert all(getattr(block.self_attn,"_style_ctx",None) is None for block in model.blocks)
    result=ops.sample_txt2img(**args)
    assert result.shape==(1,4,1,16,24) and torch.isfinite(result).all()


@pytest.mark.parametrize("mix",[0.,.3,1.])
def test_style_values_with_unequal_global_bank_lengths_are_finite_and_keep_legacy_equal_length(mix):
    from core.inference.reference_style import make_ref_value,adain
    target,reference=torch.randn(2,5,3,4),torch.randn(2,11,3,4)
    actual=make_ref_value(target,reference,"target_adain",.6,mix)
    assert actual.shape==reference.shape and torch.isfinite(actual).all()
    equal=torch.randn_like(target)
    expected=(target*.4+adain(target,equal)*.6)*(1-mix)+equal*mix
    torch.testing.assert_close(make_ref_value(target,equal,"target_adain",.6,mix),expected)


def test_public_reference_preparation_limits_resolution_before_vae_encode(monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    from core.inference import custom_sampling
    from core.pipeline_backends.anima import AnimaMixin
    from anima_local_refiner_test import tiny
    image=Image.new('RGB',(32,32),'blue')
    entries=[dict(image=image),dict(image=image)]
    seen=[]
    def encode(image,pipeline,width,height,*args,**kwargs):
        seen.append((width,height))
        value=torch.zeros(1,4,height//16,width//16)
        return value,value
    monkeypatch.setattr(custom_sampling,'prepare_style_reference_latent',encode)
    pipeline=SimpleNamespace(unet=SimpleNamespace(config=SimpleNamespace(block_out_channels=(4,4,4,4))),
        vae=SimpleNamespace(spatial_scale_factor=16))
    custom_sampling.build_style_transfer_all(dict(style_transfers=entries,sd_partition=dict(mode='auto',max_target_tokens=128)),
        pipeline,768,512,'cpu',torch.float32,seed=17)
    assert len(seen)==2 and sum(w*h//(16*16) for w,h in seen)<=128
    value=AnimaMixin();value.anima_components=dict(transformer=tiny())
    seen.clear()
    def triple(style,width,height,*args,**kwargs):
        seen.append((width,height));return None,None,None
    value._anima_style_triple=triple
    value._anima_style_configs(dict(style_transfers=entries,anima_partition=dict(mode='auto',max_target_tokens=24)),768,512,'cpu')
    assert len(seen)==2 and sum(w*h//(16*16*4) for w,h in seen)<=24
