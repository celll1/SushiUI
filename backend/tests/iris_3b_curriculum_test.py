"""Iris resolution phases reach RGB training, caches and resumed inputs."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from iris_3b_full_trainer_test import setup, cpu_threads
from core.models.iris_3b.loader import load_model, save_model
from core.models.iris_3b.vendor.models import IrisDiT
from core.training.full_parameter_trainer import FullParameterTrainer
from core.training.lora_trainer import LoRATrainer
from core.training.ops import iris_3b_ops


@pytest.mark.parametrize("cut", [1,2])
@pytest.mark.parametrize("method", ["full","lora"])
@pytest.mark.parametrize("bucketing", [False,True])
@pytest.mark.parametrize("encoding", ["swap_onthefly","pre_encoded_cache"])
def test_curriculum_inputs_cache_and_resume(tmp_path,monkeypatch,cut,method,bucketing,encoding):
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    _,cfg=load_model(root,dtype=torch.float32)
    cfg.model=replace(cfg.model,patch_size=16)
    model=IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    save_model(model,cfg,root)
    data.items=[];oracles={64:[],128:[]}
    for index in range(2):
        y,x=np.mgrid[:192,:192]
        array=np.stack(((x+index*17)%256,y%256,(x+y)%256),axis=-1).astype(np.uint8)
        image=Image.fromarray(array)
        path=tmp_path/f"source_{index}.png";image.save(path)
        data.items.append(dict(image_path=str(path),caption="red fox",width=192,height=192))
        for size in oracles:
            pixels=np.asarray(image.resize((size,size),Image.Resampling.LANCZOS)).copy().astype(np.float32)/255
            oracles[size].append(torch.from_numpy(pixels).permute(2,0,1).unsqueeze(0)*2-1)
    source_items=deepcopy(data.items)
    cls=FullParameterTrainer if method=="full" else LoRATrainer
    config=dict(seed=23,res_curriculum_enable=True,res_curriculum_warmup_steps=1,res_curriculum_warmup_scale=.5)
    kwargs=dict(model_path=str(root),output_dir=str(tmp_path/"curriculum"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",train_config=config)
    if method=="lora":kwargs.update(lora_rank=4,lora_alpha=6)
    run=dict(num_epochs=2,total_steps=4,batch_size=1,save_every_n_steps=1,
        max_step_saves_to_keep=0,sample_every_n_steps=0,enable_bucketing=bucketing,base_resolutions=[128],
        multi_resolution_mode="max",bucket_strategy="resize",text_encoding_mode="pre_encoded_cache",
        latent_encoding_mode=encoding)
    records={};original=iris_3b_ops.train_step
    def capture(trainer,ctx):
        pixels=ctx.latents.detach().cpu().clone()
        size=pixels.shape[-1]
        assert size in oracles and pixels.shape[-2]==size
        assert any(torch.allclose(pixels,expected,rtol=0,atol=2e-7) for expected in oracles[size])
        records[id(trainer)].append(pixels)
        return original(trainer,ctx)
    monkeypatch.setattr(iris_3b_ops,"train_step",capture)
    trainer=cls(**kwargs);records[id(trainer)]=[]
    try:
        before=deepcopy(trainer.transformer.state_dict())
        trainer.train([data],**run)
        observed=records[id(trainer)]
        assert [value.shape[-1] for value in observed]==[64,64,128,128]
        assert trainer._rc_active and trainer._rc_switch_epoch==1
        assert trainer._rc_warmup_res==[64] and trainer._rc_normal_res==[128]
        assert any(not torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in before.items())
        checkpoint=trainer.output_dir/f"curriculum_step_{cut:06d}.safetensors"
        data.items=deepcopy(source_items)
        resumed=cls(**(kwargs|{"resume_from_checkpoint":str(checkpoint)}));records[id(resumed)]=[]
        try:
            resumed.train([data],**(run|{"resume_from_checkpoint":str(checkpoint)}))
            continuation=records[id(resumed)]
            assert len(continuation)==4-cut
            for actual,expected in zip(continuation,observed[cut:]):
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            assert (resumed.output_dir/"curriculum_step_000004.safetensors").is_file()
        finally:resumed.cleanup()
    finally:trainer.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("explicit", [False,True])
def test_curriculum_defaults_and_api_yaml_roundtrip(explicit):
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from core.training.training_config import _build_train_section
    values=dict(res_curriculum_enable=True,res_curriculum_warmup_steps=23,res_curriculum_warmup_scale=.75)
    params=TrainingRunCreateRequest(training_method="lora",base_model_path="iris.safetensors",**values).model_dump()
    if not explicit:
        for key in values:params.pop(key,None)
    train=_build_train_section(params,total_steps=4,epochs=None,train_unet=True,train_text_encoder=False)
    edited=_extract_request_params_from_yaml({"train":train},job="lora")
    for key in values:
        expected=values[key] if explicit else TRAINING_DEFAULTS[key]
        assert train[key]==edited[key]==expected


@pytest.mark.parametrize("method", ["full","lora"])
@pytest.mark.parametrize("case", ["disabled","zero_steps","snapped","all_warmup","crop"])
def test_curriculum_boundaries_and_crop_precedence(tmp_path,monkeypatch,method,case):
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    _,cfg=load_model(root,dtype=torch.float32)
    cfg.model=replace(cfg.model,patch_size=16)
    save_model(IrisDiT(cfg.model),cfg,root)
    Image.new("RGB",(128,128),(100,80,60)).save(data.items[0]["image_path"])
    data.items[0].update(width=128,height=128)
    config=dict(seed=23,res_curriculum_enable=True,res_curriculum_warmup_steps=1,res_curriculum_warmup_scale=.5)
    if case=="disabled":config["res_curriculum_enable"]=False
    if case=="zero_steps":config["res_curriculum_warmup_steps"]=0
    if case=="snapped":config["res_curriculum_warmup_scale"]=.9
    if case=="all_warmup":config["res_curriculum_warmup_steps"]=10
    if case=="crop":config.update(crop_augment_enable=True,crop_full_image_prob=1.,crop_max_bucket_prob=1.)
    cls=FullParameterTrainer if method=="full" else LoRATrainer
    kwargs=dict(model_path=str(root),output_dir=str(tmp_path/"boundary"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",train_config=config)
    if method=="lora":kwargs.update(lora_rank=4,lora_alpha=6)
    shapes=[];original=iris_3b_ops.train_step
    def capture(trainer,ctx):
        shapes.append(tuple(ctx.latents.shape[-2:]))
        return original(trainer,ctx)
    monkeypatch.setattr(iris_3b_ops,"train_step",capture)
    trainer=cls(**kwargs)
    try:
        trainer.train([data],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=0,
            sample_every_n_steps=0,enable_bucketing=True,base_resolutions=[128],
            bucket_strategy="resize",text_encoding_mode="pre_encoded_cache",latent_encoding_mode="pre_encoded_cache")
        expected=64 if case=="all_warmup" else 128
        assert shapes==[(expected,expected)]*2
        assert trainer._rc_active==(case=="all_warmup")
        if case=="crop":assert trainer.crop_planner is not None
    finally:trainer.cleanup()
    assert not torch.cuda.is_initialized()
