"""Exact crop/resize source alignment through native Control update and resume."""
from copy import deepcopy
import random
import numpy as np
from PIL import Image,ImageOps
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_control_trainer_test import make


def transform(image,size,strategy,crop_box,rng):
    width,height=size;ow,oh=image.size
    if crop_box is not None:
        x,y,w,h=crop_box
        x=max(0,min(x,ow-1));y=max(0,min(y,oh-1))
        w=max(1,min(w,ow-x));h=max(1,min(h,oh-y))
        image=image.crop((x,y,x+w,y+h))
        return image.resize(size,Image.Resampling.LANCZOS) if image.size!=size else image
    if strategy=="resize":return image.resize(size,Image.Resampling.LANCZOS)
    if strategy=="crop" or ow<width or oh<height:
        scale=max(width/ow,height/oh)
        image=image.resize((int(ow*scale),int(oh*scale)),Image.Resampling.LANCZOS)
    if strategy=="crop":x=(image.width-width)//2;y=(image.height-height)//2
    else:
        x=rng.randint(0,image.width-width) if image.width>width else 0
        y=rng.randint(0,image.height-height) if image.height>height else 0
    return image.crop((x,y,x+width,y+height))


@pytest.mark.parametrize("kind",["standard","lllite"])
@pytest.mark.parametrize("recipe",["paired","generated_live","generated_cache","outpaint"])
@pytest.mark.parametrize("geometry",["crop","random_crop","augment"])
def test_native_control_crop_update_sample_save_resume(tmp_path,monkeypatch,kind,recipe,geometry):
    from core.training.base_trainer import BaseTrainer
    from core.training.arch.iris_3b import Iris3BArchHandler
    donor,data,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    y,x=np.mgrid[:64,:96]
    rgba=np.stack(((x*7+y*3)%256,(x*2+y*11)%256,(x*5+y*13)%256,((x+y)%3)*100+55),axis=-1).astype(np.uint8)
    source=Image.fromarray(rgba);source.save(data.items[0]["image_path"])
    source=Image.alpha_composite(Image.new("RGBA",source.size,(255,255,255,255)),source).convert("RGB")
    data.items[0].update(width=96,height=64,reference_images=[data.items[0]["image_path"]] if recipe=="paired" else [])
    strategy="resize" if geometry=="augment" else geometry
    config=dict(bucket_strategy=strategy,latent_encoding_mode="pre_encoded_cache",crop_augment_enable=geometry=="augment",
        crop_full_image_prob=0.,crop_max_bucket_prob=1.,crop_min_area_ratio=.3,crop_min_short_side_px=16)
    mode="outpaint" if recipe=="outpaint" else "preprocessor"
    def trainer(resume=None):
        return make(root,tmp_path/"control/run",mode,resume,controlnet_type=kind,train_config=config,
            condition_preprocessors=[] if recipe in ("paired","outpaint") else ["invert"],
            condition_cache_mode="pre_generate" if recipe=="generated_cache" else "on_the_fly",
            outpaint_edge_feather_min_px=0.,outpaint_edge_feather_max_px=0.,outpaint_known_loss_weight=.2)
    frames=[];seen=[];real_encode=BaseTrainer.encode_image
    def encode(owner,*args,**kwargs):
        rng=random.Random();rng.setstate(random.getstate())
        size=(kwargs["target_width"],kwargs["target_height"])
        crop_box=kwargs.get("crop_box");state=rng.getstate()
        expected=transform(source,size,kwargs["bucket_strategy"],crop_box,rng)
        rng.setstate(state)
        condition_source=ImageOps.invert(source) if recipe.startswith("generated") else source
        condition=transform(condition_source,size,kwargs["bucket_strategy"],crop_box,rng)
        result=real_encode(owner,*args,**kwargs)
        pixels=torch.from_numpy(np.asarray(expected).copy()).permute(2,0,1)[None].float()/255
        torch.testing.assert_close(result.cpu(),(pixels-.5)*2,rtol=0,atol=0)
        frames.append((pixels,torch.from_numpy(np.asarray(condition).copy()).permute(2,0,1)[None].float()/255,crop_box))
        return result
    monkeypatch.setattr(BaseTrainer,"encode_image",encode)
    real_step=Iris3BArchHandler.train_step
    def step(handler,owner,ctx):
        pixels,condition,crop_box=frames[-1]
        torch.testing.assert_close(ctx.latents.cpu(),(pixels-.5)*2,rtol=0,atol=0)
        if recipe=="outpaint":
            known=ctx.condition_images[:,3:4].bool().expand(-1,3,-1,-1)
            assert known.any() and (~known).any()
            torch.testing.assert_close(ctx.condition_images[:,:3].cpu()[known],pixels[known],rtol=0,atol=0)
            torch.testing.assert_close(ctx.condition_loss_weight_map.cpu(),torch.where(ctx.condition_images[:,3:4].cpu().bool(),.2,1.),rtol=0,atol=0)
        else:torch.testing.assert_close(ctx.condition_images.cpu(),condition,rtol=0,atol=0)
        if geometry=="augment":assert crop_box is not None
        assert owner._iris_control_geometry is None and owner._iris_control_bucketed_image is None
        seen.append(ctx.latents.shape)
        return real_step(handler,owner,ctx)
    monkeypatch.setattr(Iris3BArchHandler,"train_step",step)
    owner=trainer();frozen=deepcopy(owner.transformer.state_dict());initial=deepcopy(owner.controlnet.state_dict())
    options=dict(num_epochs=4,batch_size=1,multi_noise_timesteps=1,optimizer_type="adamw",
        save_every_n_steps=1,sample_every_n_steps=1,sample_prompts=[{"positive":"fox"}],
        sample_width=32,sample_height=32,sample_steps=2,sample_sampler="euler",
        enable_bucketing=geometry=="augment",base_resolutions=[32],bucket_strategy=strategy,
        latent_encoding_mode="pre_encoded_cache",text_encoding_mode="cpu_prefetch")
    try:
        owner.train([data],total_steps=1,**options)
        assert seen and (owner.output_dir/"samples/step_000001_sample_0.webp").is_file()
        assert any(not torch.equal(value,owner.controlnet.state_dict()[key]) for key,value in initial.items())
        for key,value in frozen.items():assert torch.equal(value,owner.transformer.state_dict()[key]),key
        resumed=trainer("latest")
        try:
            for key,value in owner.controlnet.state_dict().items():assert torch.equal(value,resumed.controlnet.state_dict()[key]),key
            before=len(seen);resumed.train([data],total_steps=2,resume_from_checkpoint="latest",**options)
            assert len(seen)>before and (resumed.output_dir/"run_step_000002.safetensors").is_file()
            for key,value in frozen.items():assert torch.equal(value,resumed.transformer.state_dict()[key]),key
        finally:resumed.cleanup()
    finally:owner.cleanup()
    if geometry=="augment":assert any(box is not None and (box[2]<96 or box[3]<64) for _,_,box in frames)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("kind",["lllite","standard"])
@pytest.mark.parametrize("mode",["preprocessor","outpaint"])
@pytest.mark.parametrize("geometry",["crop","random_crop","augment"])
def test_public_control_crop_recipe(tmp_path,monkeypatch,kind,mode,geometry):
    import yaml
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import TrainingConfigGenerator
    from core.training.train_runner import _prepare_training_process_config
    from iris_3b_control_runner_test import runner_constructor
    donor,_,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    strategy="resize" if geometry=="augment" else geometry
    request=TrainingRunCreateRequest(training_method="controlnet",base_model_path=str(root),total_steps=2,
        controlnet_type=kind,conditioning_mode=mode,condition_preprocessors=["invert"] if mode=="preprocessor" else None,
        bucket_strategy=strategy,crop_augment_enable=geometry=="augment",enable_bucketing=geometry=="augment",
        train_text_encoder=False,optimizer="adamw",weight_dtype="fp32",training_dtype="fp32",
        mixed_precision=False,attention_backend="native",attention_impl="conduit",latent_encoding_mode="pre_encoded_cache")
    payload=request.model_dump();payload["_explicit_fields"]=sorted(request.model_fields_set)
    output=tmp_path/"public"
    config=yaml.safe_load(TrainingConfigGenerator.generate_controlnet_config(payload,
        run_name="public",base_model_path=str(root),output_dir=str(output)))
    process,train,network,method=_prepare_training_process_config(config,str(root))
    assert method=="controlnet" and train["bucket_strategy"]==strategy and train["crop_augment_enable"]==(geometry=="augment")
    owner,_=runner_constructor(process,train,network,root,output)
    try:
        assert owner.config["bucket_strategy"]==strategy and owner.config["crop_augment_enable"]==(geometry=="augment")
    finally:owner.cleanup()


@pytest.mark.parametrize("size",[(19,13),(47,31)])
@pytest.mark.parametrize("strategy",["resize","crop","random_crop","explicit"])
def test_target_record_replays_exact_geometry_including_upscale_and_clamped_boxes(tmp_path,monkeypatch,size,strategy):
    donor,_,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    owner=make(root,tmp_path/"record")
    y,x=np.mgrid[:size[1],:size[0]]
    source=Image.fromarray(np.stack(((x*17+y*5)%256,(x*3+y*9)%256,(x*11+y*7)%256),axis=-1).astype(np.uint8))
    crop_box=(-4,3,100,100) if strategy=="explicit" else None
    selected="crop" if strategy=="explicit" else strategy
    rng=random.Random();rng.setstate(random.getstate())
    expected=transform(source,(32,32),selected,crop_box,rng)
    try:
        result=owner.encode_image(image=source,target_width=32,target_height=32,bucket_strategy=selected,crop_box=crop_box)
        pixels=torch.from_numpy(np.asarray(expected).copy()).permute(2,0,1)[None].float()/255
        torch.testing.assert_close(result,(pixels-.5)*2,rtol=0,atol=0)
        assert np.array_equal(np.asarray(owner._iris_control_geometry.apply(source)),np.asarray(expected))
    finally:owner.cleanup()


@pytest.mark.parametrize("strategy",["crop","random_crop","explicit"])
def test_paired_smaller_viewport_replays_target_transform_and_keeps_priority(tmp_path,monkeypatch,strategy):
    donor,_,root=setup(tmp_path,monkeypatch,"cpu_prefetch");donor.cleanup()
    owner=make(root,tmp_path/"paired",condition_preprocessors=["invert"])
    y,x=np.mgrid[:64,:96]
    source=Image.fromarray(np.stack(((x*13+y*2)%256,(x*3+y*7)%256,(x*11+y*17)%256),axis=-1).astype(np.uint8))
    reference=ImageOps.invert(source.resize((48,32),Image.Resampling.LANCZOS));path=tmp_path/"reference.png";reference.save(path)
    selected="crop" if strategy=="explicit" else strategy;box=(7,5,55,40) if strategy=="explicit" else None
    rng=random.Random();rng.setstate(random.getstate())
    expected_source=reference if strategy=="crop" else reference.resize(source.size,Image.Resampling.LANCZOS)
    expected=transform(expected_source,(32,32),selected,box,rng)
    try:
        owner.encode_image(image=source,target_width=32,target_height=32,bucket_strategy=selected,crop_box=box)
        geometry=owner._iris_control_geometry
        condition=owner.load_native_condition({"image_path":"unused","reference_images":[str(path)]},32,32,0,geometry=geometry)
        tensor=torch.from_numpy(np.asarray(expected).copy()).permute(2,0,1)[None].float()/255
        torch.testing.assert_close(condition,tensor,rtol=0,atol=0)
        with pytest.raises(ValueError,match="requested target size"):
            owner.load_native_condition({"image_path":"unused","reference_images":[str(path)]},16,32,0,geometry=geometry)
    finally:owner.cleanup()
    assert owner._iris_control_geometry is None and owner._iris_control_bucketed_image is None


@pytest.mark.parametrize("architecture",["sd15","sdxl"])
@pytest.mark.parametrize("patch",[{"bucket_strategy":"crop"},{"bucket_strategy":"random_crop"},{"crop_augment_enable":True}])
def test_legacy_outpaint_keeps_unaligned_crop_refusal(monkeypatch,architecture,patch):
    from core.training.base_trainer import BaseTrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    def loaded_base(owner,**kwargs):
        owner.config=dict(kwargs["train_config"]);owner.is_iris_3b=False;owner.is_sdxl=architecture=="sdxl"
    monkeypatch.setattr(BaseTrainer,"__init__",loaded_base)
    with pytest.raises(ValueError,match="requires.*bucket_strategy='resize'.*crop_augment_enable=False"):
        ControlNetTrainer(controlnet_type="standard",conditioning_mode="outpaint",
            train_config=dict(bucket_strategy="resize",latent_encoding_mode="onthefly_gpu",**{k:v for k,v in patch.items() if k!="bucket_strategy"})|({"bucket_strategy":patch["bucket_strategy"]} if "bucket_strategy" in patch else {}))
