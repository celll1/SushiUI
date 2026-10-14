"""Schedule math and actual native Iris preview consumers."""
import math
from api.training_media import _params_from_xmp as sample_metadata
import pytest
import torch
from PIL import Image
from iris_3b_full_trainer_test import setup, cpu_threads
from core.models.iris_3b.sampling_schedule import time_grid
from core.models.iris_3b.vendor.flow.solver import FlowDPMSolver


@pytest.mark.parametrize("steps",[1,3,8])
@pytest.mark.parametrize("shift",[1.,4.])
@pytest.mark.parametrize("kind",["uniform","sgm_uniform","karras","exponential"])
def test_grid_against_independent_formula(steps,shift,kind):
    actual=time_grid(steps,shift,1000,kind)
    assert len(actual)==steps+1 and actual[-1]==0
    assert all(a>b for a,b in zip(actual,actual[1:]))
    if kind in ("uniform","sgm_uniform"):
        assert actual==FlowDPMSolver.time_grid(steps,shift)
    else:
        def shifted(x):return shift*x/(1+(shift-1)*x)
        high,low=shifted(.999),shifted(.999/999)
        expected=[]
        for index in range(steps):
            r=index/(steps-1) if steps>1 else 0
            expected.append(((1-r)*high**(1/7)+r*low**(1/7))**7 if kind=="karras"
                else math.exp((1-r)*math.log(high)+r*math.log(low)))
        assert actual==pytest.approx(expected+[0],rel=1e-12,abs=1e-14)


@pytest.mark.parametrize("method",["full","lora"])
@pytest.mark.parametrize("kind",["uniform","karras","exponential"])
def test_actual_training_preview_schedule_and_png(tmp_path,monkeypatch,method,kind):
    from core.training.lora_trainer import LoRATrainer
    from core.models.iris_3b import sampling_schedule
    owner,data,root=setup(tmp_path,monkeypatch,"pre_encoded_cache")
    if method=="lora":
        owner.cleanup()
        owner=LoRATrainer(model_path=str(root),output_dir=str(tmp_path/"adapter"),device="cpu",
            weight_dtype="fp32",training_dtype="fp32",vae_dtype="fp32",mixed_precision=False,
            attention_backend="native",lora_rank=4,lora_alpha=6,
            train_config={"seed":17,"text_encoding_mode":"pre_encoded_cache"})
    calls=[]
    original=sampling_schedule.time_grid
    def grid(steps,shift,train_steps,choice=None):
        result=original(steps,shift,train_steps,choice)
        calls.append((choice,result));return result
    monkeypatch.setattr(sampling_schedule,"time_grid",grid)
    try:
        owner.train([data],num_epochs=1,total_steps=1,batch_size=1,optimizer_type="adamw",
            save_every_n_steps=1,sample_every_n_steps=1,sample_prompts=[{"positive":"fox"}],
            sample_width=32,sample_height=32,sample_steps=3,sample_sampler="heun",
            sample_schedule_type=kind,sample_guidance_scale=1.,sample_seed=17,
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode="pre_encoded_cache",
            latent_encoding_mode="onthefly_gpu")
        assert calls and all(choice==kind and len(values)==4 for choice,values in calls)
        paths=list(owner.output_dir.rglob("step_*_sample_*.webp"));assert paths
        for path in paths:
            with Image.open(path) as image:
                assert sample_metadata(image.info.get("xmp"))["schedule_type"]==kind and image.size==(32,32)
        assert owner.transformer.training
        from core.training.arch.base_arch import SampleContext
        progress=[]
        owner.arch.sample(owner,SampleContext(prompt="fox",width=32,height=32,
            num_inference_steps=3,guidance_scale=1.,seed=17,sampler="heun",schedule_type=kind,
            step_progress_callback=lambda step,total:progress.append((step,total))))
        assert progress==[(1,3),(2,3),(3,3)] and owner.transformer.training
    finally:owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("kind",["uniform","karras","exponential"])
@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
def test_generation_and_masked_source_use_selected_grid(monkeypatch,kind,sampler):
    from iris_3b_generation_test import manager,request
    from core.models.iris_3b import sampling_schedule
    import numpy as np
    instance=manager();calls=[]
    original=sampling_schedule.time_grid
    def grid(steps,shift,train_steps,choice=None):
        values=original(steps,shift,train_steps,choice);calls.append(choice);return values
    monkeypatch.setattr(sampling_schedule,"time_grid",grid)
    params=dict(request(),schedule_type=kind,sampler=sampler,cfg_scale=1.)
    image,_,_=instance._generate_txt2img_iris_3b(params)
    assert image.size==(8,12) and calls==[kind]
    source=Image.new("RGB",(8,12),(64,128,192));mask=Image.new("L",(8,12),0)
    mask.paste(255,(4,0,8,12))
    image,_,_=instance._iris_3b_generate(dict(params,denoising_strength=.7),source,mask)
    assert calls==[kind,kind]
    assert np.max(np.abs(np.asarray(image).astype(int)[:,:4]-np.asarray(source).astype(int)[:,:4]))<=1
    assert np.any(np.asarray(image)[:,4:]!=np.asarray(source)[:,4:])


def test_schedule_config_roundtrip_and_preflight(tmp_path,monkeypatch):
    from core.training.training_config import _build_sample_section
    from core.training.train_runner import _resolve_training_sample_config
    from core.training.arch.base_arch import SampleContext
    from iris_3b_generation_test import manager,request
    for choice in ("uniform","sgm_uniform","karras","exponential"):
        section=_build_sample_section({"sample_schedule_type":choice},[{"positive":"fox"}],"iris_3b")
        assert section["schedule_type"]==choice
        assert _resolve_training_sample_config({"sample":section},arch="iris_3b")["schedule_type"]==choice
    instance=manager()
    monkeypatch.setattr(instance.iris_3b_components["text_encoder"],"encode",
        lambda *a:pytest.fail("invalid schedule reached encoding"))
    with pytest.raises(ValueError,match="schedule_type"):
        instance._generate_txt2img_iris_3b(dict(request(),schedule_type="unknown"))
    owner,_,_=setup(tmp_path,monkeypatch,"cpu_prefetch")
    monkeypatch.setattr(owner.iris_3b_encoder,"encode",
        lambda *a:pytest.fail("invalid schedule reached encoding"))
    try:
        with pytest.raises(ValueError,match="schedule_type"):
            owner.arch.sample(owner,SampleContext(prompt="fox",width=32,height=32,num_inference_steps=3,guidance_scale=1.,seed=17,schedule_type="unknown"))
    finally:owner.cleanup()
