"""Iris dynamic crop planning reaches real RGB training inputs and resume."""
from copy import deepcopy
from dataclasses import replace
import json
import random

import numpy as np
import pytest
import torch
from PIL import Image

from iris_3b_full_trainer_test import setup, cpu_threads
from core.models.iris_3b.loader import load_model, save_model
from core.models.iris_3b.vendor.models import IrisDiT
from core.training.crop_planner import CropPlanner
from core.training.full_parameter_trainer import FullParameterTrainer
from core.training.lora_trainer import LoRATrainer


def options(full=.5, maximum=.5):
    return dict(seed=17,crop_augment_enable=True,crop_full_image_prob=full,
        crop_max_bucket_prob=maximum,crop_min_area_ratio=.8,crop_min_short_side_px=64,
        crop_aspect_mode="source",crop_position_mode="random",crop_smaller_bucket_mode="base_res",
        crop_smaller_scale_range=[.5,.75],full_crop_position_mode="random",crop_microcond_mode="kohya",crop_plan_seed=23)


@pytest.mark.parametrize("plan_seed", [0,23])
@pytest.mark.parametrize("method", ["full", "lora"])
@pytest.mark.parametrize("full,maximum", [(0.,0.),(0.,1.),(1.,0.),(1.,1.)])
def test_quadrants_reach_rgb_and_resume_inputs(tmp_path,monkeypatch,method,full,maximum,plan_seed):
    initial,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache");initial.cleanup()
    _,cfg=load_model(root,dtype=torch.float32)
    cfg.model=replace(cfg.model,patch_size=16)
    model=IrisDiT(cfg.model)
    torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    save_model(model,cfg,root)
    data.items=[]
    for index in range(2):
        y,x=np.mgrid[:96,:128]
        array=np.stack(((x*2+index*17)%256,(y*2)%256,(x+y)%256),axis=-1).astype(np.uint8)
        path=tmp_path/f"source_{index}.png";Image.fromarray(array).save(path)
        data.items.append(dict(image_path=str(path),caption="red fox",width=128,height=96))
    source_items=deepcopy(data.items)
    config=options(full,maximum)|{"crop_plan_seed":plan_seed}
    cls=FullParameterTrainer if method=="full" else LoRATrainer
    kwargs=dict(model_path=str(root),output_dir=str(tmp_path/"crop_run"),device="cpu",
        weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
        attention_backend="native",train_config=config)
    if method=="lora":kwargs.update(lora_rank=4,lora_alpha=6)
    run=dict(num_epochs=2,total_steps=4,batch_size=1,save_every_n_steps=2,
        sample_every_n_steps=0,enable_bucketing=True,base_resolutions=[32,64],
        multi_resolution_mode="max",bucket_strategy="resize",text_encoding_mode="pre_encoded_cache",
        latent_encoding_mode="swap_onthefly" if plan_seed==0 else "pre_encoded_cache")
    def instrument(trainer):
        recorded=[];original=trainer.encode_image
        def encode(image,**params):
            cx,cy,cw,ch=params["crop_box"]
            width,height=params["target_width"],params["target_height"]
            assert 0<=cx<=image.width-cw and 0<=cy<=image.height-ch
            assert width%16==height%16==0
            expected=image.convert("RGB").crop((cx,cy,cx+cw,cy+ch)).resize((width,height),Image.Resampling.LANCZOS)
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
        assert len(observed)==4 and trainer.crop_planner.divisibility==16
        assert trainer.crop_planner.seed==(17 if plan_seed==0 else plan_seed)
        assert any(not torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in before.items())
        assert trainer.crop_planner.full_image_prob==full and trainer.crop_planner.max_bucket_prob==maximum
        assert all(min(value.shape[-2:]) >= (32 if maximum else 16) for value in observed)
        checkpoint=trainer.output_dir/"crop_run_step_000002.safetensors"
        state=json.loads(checkpoint.with_name(checkpoint.stem+"_state.json").read_text(encoding="utf-8"))
        assert state["crop_plan_fingerprint"]
        data.items=deepcopy(source_items)
        resumed=cls(**(kwargs|{"resume_from_checkpoint":str(checkpoint)}))
        try:
            continuation=instrument(resumed)
            resumed.train([data],**(run|{"resume_from_checkpoint":str(checkpoint)}))
            assert len(continuation)==2
            for actual,expected in zip(continuation,observed[2:]):
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            assert (resumed.output_dir/"crop_run_step_000004.safetensors").is_file()
        finally:resumed.cleanup()
    finally:trainer.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("aspect", ["source","free"])
@pytest.mark.parametrize("position", ["random","corner"])
@pytest.mark.parametrize("smaller", ["base_res","scale_range"])
@pytest.mark.parametrize("full_position", ["center","fixed_corner","random"])
def test_planner_controls_geometry_and_rng_isolation(aspect,position,smaller,full_position):
    config=options()|dict(crop_aspect_mode=aspect,crop_position_mode=position,
        crop_smaller_bucket_mode=smaller,full_crop_position_mode=full_position)
    planner=CropPlanner(config,[128,256],divisibility=16)
    rng=random.getstate()
    specs=[planner.spec_for(epoch,"source",211,157) for epoch in range(12)]
    assert random.getstate()==rng
    assert specs==[planner.spec_for(epoch,"source",211,157) for epoch in range(12)]
    assert any(spec.is_full for spec in specs) and any(not spec.is_full for spec in specs)
    for spec in specs:
        x,y,w,h=spec.crop_box
        assert 0<=x<=211-w and 0<=y<=157-h
        assert spec.bucket_w>0 and spec.bucket_h>0 and spec.bucket_w%16==spec.bucket_h%16==0
        if not spec.is_full:
            assert w*h>=.8*211*157-211 and min(w,h)>=64
            if position=="corner":assert x in (0,211-w) and y in (0,157-h)
        elif full_position=="center":assert (x,y)==((211-w)//2,(157-h)//2)
        elif full_position=="fixed_corner":assert (x,y)==(0,0)
    other=CropPlanner(config|{"crop_plan_seed":24},[128,256],divisibility=16)
    assert specs!=[other.spec_for(epoch,"source",211,157) for epoch in range(12)]


def test_crop_requires_bucketing(tmp_path,monkeypatch):
    trainer,data,_=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    trainer.config.update(options())
    try:
        with pytest.raises(ValueError,match="requires enable_bucketing"):
            trainer.train([data],num_epochs=1,total_steps=1,batch_size=1,enable_bucketing=False,base_resolutions=[32])
    finally:trainer.cleanup()


@pytest.mark.parametrize("explicit", [False, True])
def test_crop_controls_roundtrip_schema_yaml_and_edit(explicit):
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest, _extract_request_params_from_yaml
    from core.training.training_config import _build_train_section
    keys=[key for key in options() if key.startswith("crop_") or key=="full_crop_position_mode"]
    params=TrainingRunCreateRequest(training_method="lora",base_model_path="iris.safetensors",**options()).model_dump()
    if not explicit:
        for key in keys:params.pop(key,None)
        params["crop_augment_enable"]=True
    train=_build_train_section(params,total_steps=4,epochs=None,train_unet=True,train_text_encoder=False)
    edited=_extract_request_params_from_yaml({"train":train},job="lora")
    for key in keys:
        expected=True if key=="crop_augment_enable" else (params[key] if explicit else TRAINING_DEFAULTS[key])
        assert train[key]==edited[key]==expected


def test_microconditioning_selector_is_not_an_iris_model_input():
    config=options()
    a=CropPlanner(config,[128,256],divisibility=16)
    b=CropPlanner(config|{"crop_microcond_mode":"none"},[128,256],divisibility=16)
    assert [a.spec_for(e,"source",211,157) for e in range(12)] == [b.spec_for(e,"source",211,157) for e in range(12)]
    assert a.fingerprint("dataset",2)!=b.fingerprint("dataset",2)


def test_small_source_fallback_never_selects_zero_size_bucket():
    from core.training.bucketing import get_bucket_sizes
    buckets=get_bucket_sizes(16,16)
    assert buckets and all(bucket.width>0 and bucket.height>0 for bucket in buckets)
    planner=CropPlanner(options(0,0),[32,64],divisibility=16)
    for epoch in range(12):
        spec=planner.spec_for(epoch,"small",32,16)
        assert spec.fallback and spec.is_full
        assert spec.bucket_w>0 and spec.bucket_h>0
        assert spec.bucket_w%16==spec.bucket_h%16==0
    with pytest.raises(ValueError,match="too small"):
        get_bucket_sizes(4,16)
