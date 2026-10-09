"""Ordinary Iris buckets preserve RGB geometry and resumed training inputs."""
from copy import deepcopy
from dataclasses import replace
import random

import numpy as np
import pytest
import torch
from PIL import Image

from iris_3b_full_trainer_test import setup, cpu_threads
from core.models.iris_3b.loader import load_model, save_model
from core.models.iris_3b.vendor.models import IrisDiT
from core.training.full_parameter_trainer import FullParameterTrainer
from core.training.lora_trainer import LoRATrainer


@pytest.mark.parametrize("cut", [2,4])
@pytest.mark.parametrize("method", ["full", "lora"])
@pytest.mark.parametrize("strategy", ["resize", "crop", "random_crop"])
@pytest.mark.parametrize("mode", ["max", "random"])
def test_real_buckets_rgb_and_resume(tmp_path,monkeypatch,method,strategy,mode,cut):
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    _,cfg=load_model(root,dtype=torch.float32)
    cfg.model=replace(cfg.model,patch_size=16)
    model=IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    save_model(model,cfg,root)
    data.items=[]
    for index in range(4):
        y,x=np.mgrid[:96,:128]
        array=np.stack(((x*2+index*17)%256,(y*2)%256,(x+y)%256),axis=-1).astype(np.uint8)
        path=tmp_path/f"source_{index}.png";Image.fromarray(array).save(path)
        data.items.append(dict(image_path=str(path),caption="red fox",width=128,height=96))
    source_items=deepcopy(data.items)
    cls=FullParameterTrainer if method=="full" else LoRATrainer
    kwargs=dict(model_path=str(root),output_dir=str(tmp_path/"buckets"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",train_config={"seed":23})
    if method=="lora":kwargs.update(lora_rank=4,lora_alpha=6)
    run=dict(num_epochs=2,total_steps=8,batch_size=1,save_every_n_steps=2,
        max_step_saves_to_keep=0,sample_every_n_steps=0,enable_bucketing=True,base_resolutions=[32,64],
        multi_resolution_mode=mode,bucket_strategy=strategy,text_encoding_mode="pre_encoded_cache",
        latent_encoding_mode="swap_onthefly")
    def instrument(trainer):
        recorded=[];original=trainer.encode_image
        def encode(image,**params):
            assert params.get("crop_box") is None
            width,height=params["target_width"],params["target_height"]
            assert width>0 and height>0 and width%16==height%16==0
            expected=image.convert("RGB")
            if strategy=="resize":
                expected=expected.resize((width,height),Image.Resampling.LANCZOS)
            elif strategy=="crop":
                scale=max(width/image.width,height/image.height)
                expected=expected.resize((int(image.width*scale),int(image.height*scale)),Image.Resampling.LANCZOS)
                left,top=(expected.width-width)//2,(expected.height-height)//2
                expected=expected.crop((left,top,left+width,top+height))
            else:
                if expected.width<width or expected.height<height:
                    scale=max(width/expected.width,height/expected.height)
                    expected=expected.resize((int(expected.width*scale),int(expected.height*scale)),Image.Resampling.LANCZOS)
                state=random.getstate()
                left=random.randint(0,expected.width-width) if expected.width>width else 0
                top=random.randint(0,expected.height-height) if expected.height>height else 0
                random.setstate(state)
                expected=expected.crop((left,top,left+width,top+height))
            pixels=torch.from_numpy(np.asarray(expected).copy().astype(np.float32)/255).permute(2,0,1).unsqueeze(0)*2-1
            actual=original(image,**params)
            torch.testing.assert_close(actual,pixels,rtol=0,atol=2e-7)
            recorded.append(actual.clone())
            return actual
        monkeypatch.setattr(trainer,"encode_image",encode)
        return recorded
    trainer=cls(**kwargs)
    try:
        before=deepcopy(trainer.transformer.state_dict())
        observed=instrument(trainer)
        trainer.train([data],**run)
        assert len(observed)==8 and trainer.crop_planner is None
        assert any(not torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in before.items())
        if mode=="max":assert all(value.shape[-2:]==(48,64) for value in observed)
        else:assert len({tuple(value.shape[-2:]) for value in observed})==2
        checkpoint=trainer.output_dir/f"buckets_step_{cut:06d}.safetensors"
        data.items=deepcopy(source_items)
        resumed=cls(**(kwargs|{"resume_from_checkpoint":str(checkpoint)}))
        try:
            continuation=instrument(resumed)
            resumed.train([data],**(run|{"resume_from_checkpoint":str(checkpoint)}))
            assert len(continuation)==8-cut
            for actual,expected in zip(continuation,observed[cut:]):
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            assert (resumed.output_dir/"buckets_step_000008.safetensors").is_file()
        finally:resumed.cleanup()
    finally:trainer.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("always", [False,True])
@pytest.mark.parametrize("explicit", [False,True])
def test_bucketing_api_yaml_defaults(always,explicit):
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from core.training.training_config import _build_train_section
    keys=["enable_bucketing","base_resolutions","bucket_strategy","multi_resolution_mode"]
    params=TrainingRunCreateRequest(training_method="lora",base_model_path="iris.safetensors",
        enable_bucketing=True,base_resolutions=[32,64],bucket_strategy="random_crop",multi_resolution_mode="random").model_dump()
    if not explicit:
        for key in keys:params.pop(key,None)
    train=_build_train_section(params,total_steps=8,epochs=None,train_unet=True,
        train_text_encoder=False,bucketing_always_emit=always)
    edited=_extract_request_params_from_yaml({"train":train},job="lora")
    for key in keys:
        expected=params[key] if explicit else TRAINING_DEFAULTS[key]
        if key in train:assert train[key]==expected
        if key in edited:assert edited[key]==expected
