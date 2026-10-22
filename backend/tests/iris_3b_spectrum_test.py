"""Actual Iris Spectrum acceleration, solver branches and trajectory isolation."""
import pytest
import torch
from PIL import Image
import numpy as np
from api.param_defaults import image_defaults_for_arch
from iris_3b_generation_test import manager,request
from iris_3b_full_trainer_test import cpu_threads
from core.models.iris_3b.spectrum import OutputForecast
from core.models.iris_3b.runtime import sample,IrisCancelled
from iris_3b_native_test import fixture_model


def options(**kw):
    return {key:value for key,value in image_defaults_for_arch("iris_3b").items() if key.startswith("spectrum_")}|dict(spectrum_enable=True,spectrum_warmup_steps=2,
        spectrum_window_size=4,spectrum_flex_window=0.,spectrum_tail=.15,spectrum_max_cache=4)|kw


@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
@pytest.mark.parametrize("scale,schedule",[(1.,"constant"),(3.,"constant"),(3.,"linear")])
def test_actual_image_generation_skips_passes_preserves_steps_and_repeats(sampler,scale,schedule):
    instance=manager();model=instance.iris_3b_components["transformer"]
    calls=[];steps=[];phase=[-1]
    handle=model.register_forward_pre_hook(lambda module,args:calls.append((phase[0],args[0].shape[0])))
    params=request()|options(steps=20,sampler=sampler,cfg_scale=scale,cfg_schedule_type=schedule)
    try:
        def before(index,total):phase[0]=index;steps.append((index,total))
        reference=instance._generate_txt2img_iris_3b(params|{"spectrum_enable":False},step_callback=before)[0]
        count=len(calls);calls.clear();steps.clear()
        first=instance._generate_txt2img_iris_3b(params,step_callback=before)[0]
        records=list(calls)
        assert 0<len(calls)<count and len(steps)==20
        assert steps==[(i,20) for i in range(20)]
        assert all(i in {step for step,_ in calls} for i in (0,1,18,19))
        assert first.size==reference.size==(8,12) and np.isfinite(np.asarray(first)).all()
        calls.clear();steps.clear()
        repeat=instance._generate_txt2img_iris_3b(params,step_callback=before)[0]
        assert first.tobytes()==repeat.tobytes() and calls==records
        assert next(model.parameters()).device.type=="cpu"
    finally:handle.remove()


@pytest.mark.parametrize("operation",["img2img","inpaint"])
@pytest.mark.parametrize("fixed",[False,True])
def test_source_geometry_effective_trajectory_and_mask_preservation(operation,fixed):
    instance=manager();params=request()|options(steps=20,denoising_strength=.6,img2img_fix_steps=fixed)
    source=Image.new("RGB",(8,12),(50,80,120));mask=Image.new("L",(8,12),255)
    mask.paste(0,(0,0,4,12))
    calls=[];steps=[];handle=instance.iris_3b_components["transformer"].register_forward_pre_hook(lambda *a:calls.append(1))
    try:
        callback=lambda i,total:steps.append((i,total))
        if operation=="img2img":image=instance._generate_img2img_iris_3b(params,source,step_callback=callback)[0]
        else:image=instance._generate_inpaint_iris_3b(params,source,mask,step_callback=callback)[0]
        total=20 if fixed else 12
        assert len(steps)==total and 0<len(calls)<total
        assert image.size==source.size
        if operation=="inpaint":assert np.array_equal(np.asarray(image)[:,:4],np.asarray(source)[:,:4])
    finally:handle.remove()


def test_independent_phase_banks_and_activation_epoch_use_real_warmup():
    calls=[];notices=[];owner=OutputForecast(options(),20,warn=lambda *a:notices.append(a))
    for index in range(12):
        owner.begin_step(index, index>=6)
        for phase in (0,1):
            def actual():calls.append((index,phase));return torch.full((1,3,2,2),float(index+100*phase))
            result=owner.predict((phase,1,False),actual)
            assert result.shape==(1,3,2,2)
            if phase==1:assert result.mean()>90
            else:assert result.mean()<30
    assert all((i,p) in calls for i in (0,1,6,7) for p in (0,1))
    assert len(calls)<24 and not notices


@pytest.mark.parametrize("guard",["ControlNet","untracked dynamic conditioning"])
def test_guard_uses_actual_passes_with_explanation(guard):
    notices=[];owner=OutputForecast(options(),20,warn=lambda *a:notices.append(a),guard_reason=guard)
    calls=[]
    for index in range(20):
        owner.begin_step(index,None)
        assert owner.predict(0,lambda:calls.append(index) or torch.ones(1)).item()==1
    assert len(calls)==20 and notices[0][1]=="spectrum_guard" and guard in notices[0][0]


def test_short_trajectory_and_block_fallback_warn(monkeypatch):
    from api import generation_status
    notices=[];monkeypatch.setattr(generation_status,"add_warning",lambda message,**kw:notices.append((message,kw)))
    instance=manager()
    reference=instance._generate_txt2img_iris_3b(request())[0]
    assert instance._generate_txt2img_iris_3b(request()|options())[0].tobytes()==reference.tobytes()
    assert notices[-1][1]["code"]=="spectrum_short_trajectory"
    params=request()|options(steps=20,spectrum_feature_mode="block")
    result=instance._generate_txt2img_iris_3b(params)[0]
    assert result.size==(8,12) and notices[-1][1]["code"]=="spectrum_output_mode"


@pytest.mark.parametrize("key,value",[("spectrum_w",float("nan")),("spectrum_lam",-1.),
    ("spectrum_m",0),("spectrum_tail",2.),("spectrum_max_cache",True),("spectrum_feature_mode","bad")])
def test_invalid_controls_refused_before_sampling(key,value):
    with pytest.raises(ValueError,match="Iris"):
        manager()._iris_3b_preflight(request()|options(**{key:value}))


def test_cancellation_on_forecast_step_restores_devices_and_next_request():
    instance=manager();params=request()|options(steps=20)
    expected=instance._generate_txt2img_iris_3b(params)[0]
    def cancel(index,total):
        if index==4:instance.cancel_requested=True
    with pytest.raises(IrisCancelled):instance._generate_txt2img_iris_3b(params,step_callback=cancel)
    assert next(instance.iris_3b_components["transformer"].parameters()).device.type=="cpu"
    instance.cancel_requested=False
    assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==expected.tobytes()


@pytest.mark.parametrize("sampler",["euler","heun"])
def test_nag_threshold_transition_starts_fresh_actual_bank(sampler):
    instance=manager();params=request()|options(steps=20,sampler=sampler,nag_enable=True,
        nag_scale=3.,nag_sigma_end=1.,nag_negative_prompt="bad")
    calls=[];phase=[-1]
    handle=instance.iris_3b_components["transformer"].register_forward_pre_hook(
        lambda module,args:calls.append((phase[0],args[0].shape[0])))
    try:
        image=instance._generate_txt2img_iris_3b(params,step_callback=lambda index,total:phase.__setitem__(0,index))[0]
        assert image.size==(8,12) and {batch for _,batch in calls}=={2,3}
        assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==image.tobytes()
    finally:handle.remove()


def test_actual_scheduled_text_lora_restarts_warmup_at_activation_boundaries(tmp_path):
    from iris_3b_text_adapter_test import trained_adapter
    _,cfg,_,model,encoder,path,_,_=trained_adapter(tmp_path)
    instance=manager();instance.iris_3b_components.update(transformer=model,config=cfg,text_encoder=encoder)
    params=request()|options(steps=20,loras=[dict(path=str(path),strength=1.,step_range=[300,650])])
    calls=[];index=[-1]
    handle=model.register_forward_pre_hook(lambda *args:calls.append(index[0]))
    try:
        image=instance._generate_txt2img_iris_3b(params,step_callback=lambda i,total:index.__setitem__(0,i))[0]
        assert all(i in calls for i in (0,1,6,7,14,15))
        assert len(calls)<20
        assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==image.tobytes()
    finally:handle.remove()


@pytest.mark.parametrize("sampler",["euler","heun"])
def test_actual_controlnet_guard_preserves_unaccelerated_control_output(tmp_path,monkeypatch,sampler):
    from iris_3b_control_generation_test import setup
    from api import generation_status
    instance,control_manager,configs=setup(tmp_path,monkeypatch)
    notices=[];monkeypatch.setattr(generation_status,"add_warning",lambda message,**kw:notices.append((message,kw)))
    params=request()|options(steps=12,sampler=sampler,controlnets=configs)
    expected=instance._generate_txt2img_iris_3b(params|{"spectrum_enable":False})[0]
    actual=instance._generate_txt2img_iris_3b(params)[0]
    assert actual.tobytes()==expected.tobytes()
    assert any(kw.get("code")=="spectrum_guard" and "ControlNet" in message for message,kw in notices)
    assert all(next(control["module"].parameters()).device.type=="cpu" for control in control_manager.loaded_iris_controls.values())


@pytest.mark.parametrize("hybrid",[False,True])
def test_rewired_packed_transformer_still_skips_actual_passes(hybrid):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import restore_topology,stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    model,cfg,spec=fixture()
    if hybrid:spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    restore_topology(model,spec)
    instance=manager();instance.iris_3b_components.update(transformer=model,config=cfg)
    params=request()|options(steps=16,width=16,height=16,unet_quantization="int8")
    calls=[];handle=model.register_forward_pre_hook(lambda *a:calls.append(1))
    try:
        first=instance._generate_txt2img_iris_3b(params)[0]
        assert first.size==(16,16) and 0<len(calls)<16
        assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==first.tobytes()
        assert model._residual_unet_spec==spec
    finally:handle.remove()


def test_shared_outpaint_retains_source_pixels():
    from core.pipeline import DiffusionPipelineManager
    from api.param_defaults import OUTPAINT_DEFAULTS
    instance=manager();instance.is_ming_image_01_model=False
    instance._validate_ming_partition_arch=lambda params:None
    instance.generate_inpaint=instance._generate_inpaint_iris_3b
    source=Image.new("RGB",(16,16),(41,79,123))
    params=OUTPAINT_DEFAULTS|request()|options(steps=16,canvas_width=32,canvas_height=32,
        place_x=8,place_y=8,place_width=16,place_height=16,denoising_strength=1.)
    image,seed,_=DiffusionPipelineManager.generate_outpaint(instance,params,source)
    assert image.size==(32,32) and seed==14
    assert np.array_equal(np.asarray(image.crop((8,8,24,24))),np.asarray(source))


def test_untracked_live_conditioning_uses_actual_native_passes(monkeypatch):
    from api import generation_status
    model,cfg,positive,negative=fixture_model()
    notices=[];monkeypatch.setattr(generation_status,"add_warning",lambda message,**kw:notices.append((message,kw)))
    changed=type(positive)(positive.embeddings*.5,positive.mask)
    provider=lambda index,total:(positive if index<6 else changed,negative,None)
    args=dict(height=8,width=12,steps=12,cfg_scale=3.,seed=14,device="cpu",sampler="euler",conditioning_provider=provider)
    expected=sample(model,cfg,positive,negative,**args)
    calls=[];handle=model.register_forward_pre_hook(lambda *a:calls.append(1))
    try:actual=sample(model,cfg,positive,negative,**args,spectrum_params=options())
    finally:handle.remove()
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert len(calls)==12
    assert any(kw.get("code")=="spectrum_guard" and "untracked" in message for message,kw in notices)
