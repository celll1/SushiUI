"""Public Iris RGB reference style generation, step ownership and cleanup."""
import base64,json
from io import BytesIO
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from api.generation_utils import process_controlnet_configs
from api.error_handlers import APIError
from iris_3b_generation_test import manager,request
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_job_api_test import client,png
from core.models.iris_3b.style_generation import IrisStyleExecutor,generation_styles
from core.models.iris_3b.runtime import IrisCancelled


def entry(**kw):
    return dict(image=Image.new("RGB",(9,13),(70,120,190)),block_range=[0,1],
                ref_k_strength=.9,adain_strength=.4)|kw


def trained(instance):
    with torch.no_grad():
        for value in instance.iris_3b_components["transformer"].parameters():
            if value.ndim==2 and not value.abs().any():torch.nn.init.normal_(value,std=.03)
    return instance


@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
@pytest.mark.parametrize("cfg",[1.,3.])
@pytest.mark.parametrize("combine",["stack","common_concept"])
def test_real_generation_style_effect_determinism_raw_bytes_and_cleanup(sampler,cfg,combine):
    instance=trained(manager());model=instance.iris_3b_components["transformer"]
    params=request()|dict(sampler=sampler,cfg_scale=cfg,steps=4)
    baseline=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    before={key:value.clone() for key,value in model.state_dict().items()}
    params.update(style_transfers=[entry(),entry(image=Image.new("RGB",(11,8),(220,50,30)))],style_combine_mode=combine)
    result=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    assert result!=baseline
    assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==result
    assert all(torch.equal(before[key],value) for key,value in model.state_dict().items())
    assert all(not hasattr(m,"_iris_style_info") and not m._forward_pre_hooks for m in model.modules())


@pytest.mark.parametrize("sampler,expected",[("euler",4),("heun",7),("dpmpp_2m",4)])
def test_reference_captures_use_actual_sigma_and_phase(sampler,expected,monkeypatch):
    instance=trained(manager());records=[];original=IrisStyleExecutor.predict
    def record(self,*args,**kw):
        records.append((self.index,self.total,kw["sigma"],kw["first"],kw["batch"]))
        return original(self,*args,**kw)
    monkeypatch.setattr(IrisStyleExecutor,"predict",record)
    instance._generate_txt2img_iris_3b(request()|dict(sampler=sampler,steps=4,cfg_scale=3.,style_transfer=entry()))
    assert len(records)==expected and all(r[1]==4 and r[3:]==(1,1) for r in records)
    assert all(0<=r[2]<=1 for r in records)
    if sampler=="heun":
        assert records[0][0]==records[1][0]==0 and records[0][2]>records[1][2]


def test_zero_styles_and_out_of_window_are_exact_noops():
    instance=trained(manager());params=request();baseline=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    for style in (entry(ref_k_strength=0,adain_strength=0),entry(start_step=200,end_step=200)):
        assert instance._generate_txt2img_iris_3b(params|dict(style_transfer=style))[0].tobytes()==baseline


def test_style_prepare_owns_rng_and_scope_release_after_cancel(monkeypatch):
    instance=manager();model=instance.iris_3b_components["transformer"]
    state=torch.get_rng_state().clone()
    with generation_styles(model,dict(style_transfer=entry()),width=8,height=12,seed=14,cancelled=lambda:False) as executor:
        assert executor.styles[0].clean.shape==(1,3,12,8)
        assert torch.equal(state,torch.get_rng_state())
    assert executor.closed and not executor.styles
    original=IrisStyleExecutor.predict;captured=[]
    def cancel(self,*args,**kw):
        captured.append(self);instance.cancel_requested=True
        return original(self,*args,**kw)
    monkeypatch.setattr(IrisStyleExecutor,"predict",cancel)
    with pytest.raises(IrisCancelled):instance._generate_txt2img_iris_3b(request()|dict(style_transfer=entry()))
    assert captured[0].closed and not captured[0].styles
    assert all(not hasattr(m,"_iris_style_info") and not m._forward_pre_hooks for m in model.modules())


def test_late_release_scales_knobs_and_drops_terminal_capture(monkeypatch):
    from core.models.iris_3b.style_attention import style_scope as original
    from contextlib import contextmanager
    seen=[]
    @contextmanager
    def spy(model,ctx,**kw):
        if ctx.mode=="capture":seen.append(ctx.config.ref_k_strength)
        with original(model,ctx,**kw):yield
    monkeypatch.setattr("core.models.iris_3b.style_generation.style_scope",spy)
    instance=trained(manager())
    instance._generate_txt2img_iris_3b(request()|dict(steps=5,sampler="euler",style_transfer=entry(late_release=.5)))
    assert seen==pytest.approx([.9,.9,.9,.45])


@pytest.mark.parametrize("damage",[dict(image_base64=None),dict(image_base64="@@@"),dict(style_adain_strength=1.1),
    dict(style_guidance_scale=1),dict(style_rope_offset=1),dict(style_blocks="2-1"),dict(style_blocks=True),
    dict(is_reference_guide=True),dict(use_input_image=True),dict(style_beta=float("nan"))])
def test_public_style_intake_rejects_invalid_entries(damage):
    raw=dict(model_path="__style_transfer__",is_style_transfer=True,image_base64=base64.b64encode(png(entry()["image"])).decode())|damage
    with pytest.raises(APIError) as exc:process_controlnet_configs([raw],strict_native=True)
    assert exc.value.status_code==422


@pytest.mark.parametrize("operation",["txt2img","img2img","inpaint","outpaint"])
def test_actual_public_routes_style_gallery_and_preservation(client,operation):
    connection,sessions,pipeline,controls=client;trained(pipeline)
    raw=dict(model_path="__style_transfer__",is_style_transfer=True,enable_preprocessor=False,
             strength=.9,style_adain_strength=.4,style_blocks="0-1",
             image_base64=base64.b64encode(png(entry()["image"])).decode())
    data=dict(prompt="red fox",width=32,height=32,steps=3,seed=14,attention_type="native",preview_enabled="false",mask_blur=0)
    source=Image.new("RGB",(32,32),(40,60,90));files=[]
    if operation!="txt2img":files=[("image",("source.png",png(source),"image/png"))]
    if operation=="inpaint":
        mask=Image.new("L",(32,32),0);mask.paste(255,(16,0,32,32));files.append(("mask",("mask.png",png(mask),"image/png")))
    if operation=="outpaint":data.update(canvas_width=64,canvas_height=64,place_x=16,place_y=16,place_width=32,place_height=32,denoising_strength=1.,outpaint_paste_feather_px=0)
    baseline=connection.request("POST",f"/api/v1/generate/{operation}",data=data,files=files)
    assert baseline.status_code==200,baseline.text
    from config.settings import settings
    with Image.open(Path(settings.outputs_dir)/baseline.json()["image"]["filename"]) as image:before=np.asarray(image).copy()
    response=connection.request("POST",f"/api/v1/generate/{operation}",data=data|dict(controlnets=json.dumps([raw])),files=files)
    assert response.status_code==200,response.text
    body=response.json();assert body["success"] and body["actual_seed"]==14
    assert not controls.loaded_iris_controls
    with Image.open(Path(settings.outputs_dir)/body["image"]["filename"]) as image:
        after=np.asarray(image).copy()
    assert not np.array_equal(after,before)
    if operation=="inpaint":assert np.array_equal(after[:,:16],np.asarray(source)[:,:16])
    parameters=body["image"]["parameters"]
    assert len(parameters["style_transfers"])==1 and not parameters["controlnet_images"]
    assert isinstance(parameters["style_transfers"][0]["image"],str)
    assert all(not hasattr(m,"_iris_style_info") and not m._forward_pre_hooks for m in pipeline.iris_3b_components["transformer"].modules())

@pytest.mark.parametrize("topology",["native","residual","hybrid"])
@pytest.mark.parametrize("format",[None,"int8","int8_convrot","fp8","fp8_e5m2"])
def test_styles_with_packed_and_rewired_models_preserve_raw_storage(topology,format):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import restore_topology,stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.models.iris_3b.quantization import convert_model
    model,cfg,spec=fixture()
    if topology!="native":
        if topology=="hybrid":spec=default_hybrid_spec(spec,stream_widths(cfg.model))
        restore_topology(model,spec)
    if format is not None:convert_model(model,format)
    instance=manager();instance.iris_3b_components.update(transformer=model,config=cfg)
    before={key:value.view(torch.uint8).clone() for key,value in model.state_dict().items()}
    params=request()|dict(width=16,height=16,style_transfer=entry(block_range=[0,3]))
    actual=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    assert actual==instance._generate_txt2img_iris_3b(params)[0].tobytes()
    assert all(torch.equal(before[key],value.view(torch.uint8)) for key,value in model.state_dict().items())
    assert all(not hasattr(m,"_iris_style_info") for m in model.modules())


@pytest.mark.parametrize("cfg",[1.,3.])
def test_styles_coexist_with_actual_nag_and_guard_forecasts(cfg,monkeypatch):
    from api.param_defaults import image_defaults_for_arch
    instance=trained(manager());notices=[]
    monkeypatch.setattr("api.generation_status.add_warning",lambda message,**kw:notices.append((message,kw)))
    defaults=image_defaults_for_arch("iris_3b")
    params=request()|{key:value for key,value in defaults.items() if key.startswith(("spectrum_","fbcache_"))}
    params.update(steps=4,cfg_scale=cfg,nag_enable=True,nag_scale=4.,nag_tau=1.3,nag_alpha=.4,nag_sigma_end=0.,
                  spectrum_enable=True,fbcache_enable=True,fbcache_threshold=1e6,style_transfer=entry())
    result=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    assert any(kw.get("code")=="spectrum_guard" and "reference style" in text for text,kw in notices)
    assert any(kw.get("code")=="fbcache_guard" and "reference style" in text for text,kw in notices)
    assert result==instance._generate_txt2img_iris_3b(params|dict(spectrum_enable=False,fbcache_enable=False))[0].tobytes()


from iris_3b_generation_memory_test import cpu_transport,settings as swap_settings


def test_style_reference_passes_coexist_with_real_frozen_conductor(cpu_transport):
    instance=trained(manager());params=request()|dict(style_transfer=entry())
    expected=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    model=instance.iris_3b_components["transformer"]
    actual=instance._generate_txt2img_iris_3b(params|swap_settings(blocks_to_swap=2))[0].tobytes()
    assert actual==expected and all(c._closed for c in cpu_transport)
    assert not hasattr(model,"_block_offloader")
    assert all(not hasattr(m,"_iris_style_info") for m in model.modules())


@pytest.mark.parametrize("kind,channels",[("lllite",3),("lllite",4),("standard",3),("standard",4)])
def test_style_and_native_control_entries_are_separated_in_public_route(tmp_path,client,kind,channels):
    from iris_3b_control_job_api_test import artifact
    connection,_,pipeline,controls=client;trained(pipeline)
    path=artifact(tmp_path,pipeline,kind,channels)
    encoded=base64.b64encode(png(entry()["image"])).decode()
    condition=entry()["image"]
    if channels==4:condition=condition.convert("RGBA");condition.putalpha(180)
    condition_encoded=base64.b64encode(png(condition)).decode()
    configs=[dict(model_path="__style_transfer__",is_style_transfer=True,image_base64=encoded,style_blocks="0-1"),
             dict(model_path=path,image_base64=condition_encoded,enable_preprocessor=False)]
    response=connection.request("POST","/api/v1/generate/txt2img",data=dict(prompt="fox",width=32,height=32,
        steps=2,seed=14,preview_enabled="false",attention_type="native",controlnets=json.dumps(configs)))
    assert response.status_code==200,response.text
    params=response.json()["image"]["parameters"]
    assert len(params["style_transfers"])==len(params["controlnet_images"])==1
    assert len(controls.loaded_iris_controls)==1
    assert all(next(v["module"].parameters()).device.type=="cpu" for v in controls.loaded_iris_controls.values())


def test_public_invalid_loaded_style_range_fails_before_generation(client,monkeypatch):
    connection,sessions,pipeline,_=client
    def fail(*a,**kw):raise AssertionError("generation must not run")
    monkeypatch.setattr(pipeline,"_generate_txt2img_iris_3b",fail)
    raw=dict(model_path="__style_transfer__",is_style_transfer=True,style_blocks="0-99",
             image_base64=base64.b64encode(png(entry()["image"])).decode())
    response=connection.request("POST","/api/v1/generate/txt2img",data=dict(prompt="fox",width=32,height=32,
        steps=2,seed=14,preview_enabled="false",controlnets=json.dumps([raw])))
    assert response.status_code==422,response.text
    assert response.json()["code"]=="iris_style_invalid"
    from database.models import GeneratedImage
    with sessions() as db:assert db.query(GeneratedImage).count()==0


def test_cancel_after_partial_reference_capture_clears_stores_and_next_request(monkeypatch):
    import core.models.iris_3b.style_generation as styles
    instance=trained(manager());model=instance.iris_3b_components["transformer"]
    contexts=[];original=styles.StyleContext
    def context(*a,**kw):
        value=original(*a,**kw);contexts.append(value);return value
    monkeypatch.setattr(styles,"StyleContext",context)
    params=request()|dict(style_transfer=entry())
    expected=instance._generate_txt2img_iris_3b(params)[0].tobytes();contexts.clear()
    def cancel(module,args):instance.cancel_requested=True
    handle=model.blocks[0].register_forward_pre_hook(cancel)
    try:
        with pytest.raises(IrisCancelled):instance._generate_txt2img_iris_3b(params)
    finally:handle.remove();instance.cancel_requested=False
    assert contexts and all(not ctx.store for ctx in contexts)
    assert all(not hasattr(m,"_iris_style_info") for m in model.modules())
    assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==expected


def test_actual_adapter_updates_apply_to_reference_and_target_then_restore(tmp_path,monkeypatch):
    from copy import deepcopy
    from iris_3b_training_test import fixture
    from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter
    from core.training.arch.iris_3b import Iris3BArchHandler
    trainer,ctx,_,_=fixture();base=deepcopy(trainer.transformer)
    trainer.output_dtype=torch.float32;trainer.lora_dropout=0.
    trainer.adapter_algorithm="lora";trainer.weight_decompose=False
    adapter=Iris3BLoRAAdapter(trainer,4,6,torch.float32);layers={};adapter.apply_lora_to_unet(layers)
    optimizer=torch.optim.AdamW([p for group in adapter.arch_param_groups(layers) for p in group["params"]],lr=.01)
    Iris3BArchHandler().train_step(trainer,ctx)[0].backward();optimizer.step()
    path=tmp_path/"style-adapter.safetensors";adapter.save_checkpoint(layers,2,1,path)
    instance=manager();instance.iris_3b_components.update(transformer=base,config=trainer.iris_3b_config)
    monkeypatch.setattr("core.extensions.lora_manager.lora_manager._resolve_lora_path",str)
    params=request()|dict(style_transfer=entry());before={k:v.clone() for k,v in base.state_dict().items()}
    plain=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    styled=instance._generate_txt2img_iris_3b(params|dict(loras=[dict(path=str(path),strength=1.)]))[0].tobytes()
    assert styled!=plain
    assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==plain
    assert all(torch.equal(before[k],v) for k,v in base.state_dict().items())


@pytest.mark.parametrize("damage",[dict(image_base64=None),dict(image_base64="@@@"),dict(style_guidance_scale=1),dict(style_adain_strength=2)])
def test_actual_public_invalid_style_does_not_enter_model(client,monkeypatch,damage):
    connection,sessions,pipeline,_=client
    def fail(*a,**kw):raise AssertionError("generation must not run")
    monkeypatch.setattr(pipeline,"_generate_txt2img_iris_3b",fail)
    raw=dict(model_path="__style_transfer__",is_style_transfer=True,
             image_base64=base64.b64encode(png(entry()["image"])).decode())|damage
    response=connection.request("POST","/api/v1/generate/txt2img",data=dict(prompt="fox",width=32,height=32,
        steps=2,seed=14,preview_enabled="false",controlnets=json.dumps([raw])))
    assert response.status_code==422,response.text
    from database.models import GeneratedImage
    with sessions() as db:assert db.query(GeneratedImage).count()==0
