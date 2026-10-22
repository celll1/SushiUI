"""Native RGB guide arithmetic, solver integration and public operation contracts."""
import base64
import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch
from api.error_handlers import APIError
from api.generation_utils import process_controlnet_configs
from core.models.iris_3b.reference_guide import IrisGuideExecutor, generation_guides, normalize_guides
from core.models.iris_3b.control_generation import request_conditions
from core.models.iris_3b.runtime import IrisCancelled
from iris_3b_generation_test import manager, request
from iris_3b_control_job_api_test import client, png
from database.models import GeneratedImage


def guide(image=None, **options):
    return dict(model_path="__reference_guide__", is_reference_guide=True, image=image or Image.new("RGB",(8,12),(30,160,240)),
                strength=.4,start_step=0,end_step=1000,enable_preprocessor=False) | options


def executor(entries):
    return IrisGuideExecutor(entries,width=8,height=12,seed=14,cancelled=lambda:False)


@pytest.mark.parametrize("strength",[-2,-.5,0,.4,1,2])
@pytest.mark.parametrize("sigma",[0.,.3,1.])
def test_blend_matches_independent_next_sigma_oracle(strength,sigma):
    rng=torch.get_rng_state().clone()
    with generation_guides([guide(strength=strength)],width=8,height=12,seed=14,cancelled=lambda:False) as current:
        pixels=torch.linspace(-1,1,288).reshape(1,3,12,8).expand(2,-1,-1,-1)
        generator=torch.Generator().manual_seed(14+17011)
        noise=torch.randn((1,3,12,8),generator=generator)
        clean=torch.tensor([30,160,240]).reshape(1,3,1,1)/127.5-1
        expected=(1-strength)*pixels+strength*((1-sigma)*clean+sigma*noise)
        actual=current.blend(pixels,index=1,total=3,sigma=sigma)
        torch.testing.assert_close(actual,expected)
        if strength==0:assert actual is pixels and not current.enabled
    assert current.closed and not current.guides and torch.equal(rng,torch.get_rng_state())


def test_order_gates_rgb_resize_private_noise_and_cleanup():
    rgba=Image.new("RGBA",(3,5),(40,90,200,0))
    first=guide(rgba,strength=.5,start_step=500,end_step=500)
    second=guide(Image.new("RGB",(7,2),(200,30,80)),strength=1)
    current=executor([first,second]);pixels=torch.zeros((1,3,12,8))
    assert current._active(0,3)==[current.guides[1]]
    assert len(current._active(1,3))==2 and current._active(2,3)==[current.guides[1]]
    expected=current.guides[1].clean.clone()
    torch.testing.assert_close(current.blend(pixels,index=1,total=3,sigma=0),expected)
    reverse=executor([second,first])
    assert not torch.equal(reverse.blend(pixels,index=1,total=3,sigma=0),expected)
    assert torch.equal(current.guides[0].clean[0,:,0,0],torch.tensor([40,90,200])/127.5-1)
    current.close();reverse.close()
    with pytest.raises(RuntimeError):current.active(0,3)


@pytest.mark.parametrize("patch",[dict(strength=True),dict(strength=float("nan")),dict(strength=10**400),dict(strength=2.01),
    dict(start_step=1.),dict(start_step=1001),dict(start_step=600,end_step=500),dict(image="bad"),dict(is_reference_guide=False)])
def test_strict_guide_values(patch):
    with pytest.raises(ValueError):normalize_guides([guide()|patch])


@pytest.mark.parametrize("sigma",[True,float("nan"),-.1,1.1,"0"])
def test_strict_sigma(sigma):
    with pytest.raises(ValueError):executor([guide()]).blend(torch.zeros((1,3,12,8)),index=0,total=3,sigma=sigma)


@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
@pytest.mark.parametrize("cfg_scale",[1.,3.])
def test_real_solver_terminal_reference_and_zero_noop_without_extra_model_calls(sampler,cfg_scale):
    instance=manager();model=instance.iris_3b_components["transformer"];calls=[]
    hook=model.register_forward_hook(lambda *args:calls.append(1))
    params=request()|dict(sampler=sampler,cfg_scale=cfg_scale)
    plain=instance._generate_txt2img_iris_3b(params)[0];expected_calls=len(calls);calls.clear()
    zero=instance._generate_txt2img_iris_3b(params|dict(controlnets=[guide(strength=0)]))[0]
    assert np.array_equal(np.asarray(plain),np.asarray(zero)) and len(calls)==expected_calls;calls.clear()
    previews=[]
    image=instance._generate_txt2img_iris_3b(params|dict(controlnets=[guide(strength=1)]),
        progress_callback=lambda *args:previews.append(args[4].clone()))[0]
    assert len(calls)==expected_calls and np.array_equal(np.asarray(image),np.asarray(guide()["image"]))
    torch.testing.assert_close(previews[-1],executor([guide()]).guides[0].clean)
    hook.remove();assert not torch.cuda.is_initialized()


def test_mask_restored_and_input_reuse_resolves_prepared_canvas():
    instance=manager();source=Image.fromarray(np.arange(288,dtype=np.uint8).reshape(12,8,3))
    mask=Image.new("L",source.size,0);mask.paste(255,(4,0,8,12))
    output=instance._generate_inpaint_iris_3b(request()|dict(controlnets=[guide(strength=1)]),source,mask)[0]
    assert np.array_equal(np.asarray(output)[:,:4],np.asarray(source)[:,:4])
    assert np.array_equal(np.asarray(output)[:,4:],np.asarray(guide()["image"])[:,4:])
    reused=request_conditions(dict(controlnets=[guide(use_input_image=True)]),input_image=source,known_mask=mask)[0]
    assert reused["image"].mode=="RGBA" and np.array_equal(np.asarray(reused["image"].convert("RGB")),np.asarray(source))


def test_mid_blend_cancellation_closes_request_and_next_request_matches(monkeypatch):
    instance=manager();params=request();baseline=instance._generate_txt2img_iris_3b(params)[0]
    original=IrisGuideExecutor.blend;seen=[]
    def cancel(self,*args,**kwargs):
        seen.append(self);instance.cancel_requested=True
        return original(self,*args,**kwargs)
    monkeypatch.setattr(IrisGuideExecutor,"blend",cancel)
    with pytest.raises(IrisCancelled):instance._generate_txt2img_iris_3b(params|dict(controlnets=[guide()]))
    assert seen[0].closed and not seen[0].guides
    instance.cancel_requested=False
    actual=instance._generate_txt2img_iris_3b(params)[0]
    assert np.array_equal(np.asarray(actual),np.asarray(baseline))


@pytest.mark.parametrize("patch",[dict(is_lllite=True),dict(layer_weights={}),dict(prompt="scene"),dict(preprocessor="canny"),dict(style_adain_strength=.2)])
def test_native_guide_rejects_module_and_style_options(patch):
    raw={key:value for key,value in guide().items() if key!="image"}|patch
    raw["image_base64"]=base64.b64encode(png(guide()["image"])).decode()
    with pytest.raises(APIError) as error:process_controlnet_configs([raw],strict_native=True)
    assert error.value.status_code==422


@pytest.mark.parametrize("operation",["txt2img","img2img","inpaint","outpaint"])
@pytest.mark.parametrize("transport",["base64","upload","reuse"])
def test_public_operations_guide_image_transport_gallery_and_no_control_artifact(client,operation,transport):
    connection,sessions,pipeline,controls=client
    source=Image.fromarray(np.arange(32*32*3,dtype=np.uint8).reshape(32,32,3));reference=Image.new("RGB",(13,19),(30,160,240))
    config={key:value for key,value in guide(reference,strength=1).items() if key!="image"}
    data=dict(prompt="red fox",width=32,height=32,steps=2,seed=14,attention_type="native",preview_enabled="false",mask_blur=0,denoising_strength=1.)
    files=[]
    if operation!="txt2img":files.append(("image",("input.png",png(source),"image/png")))
    if operation=="inpaint":
        mask=Image.new("L",(32,32),0);mask.paste(255,(16,0,32,32));files.append(("mask",("mask.png",png(mask),"image/png")))
    if operation=="outpaint":data.update(canvas_width=64,canvas_height=64,place_x=16,place_y=16,place_width=32,place_height=32,outpaint_paste_feather_px=0)
    if transport=="base64":config["image_base64"]=base64.b64encode(png(reference)).decode()
    elif transport=="upload":files.append(("controlnet_images",("reference.png",png(reference),"image/png")))
    else:config["use_input_image"]=True
    response=connection.request("POST",f"/api/v1/generate/{operation}",data=data|dict(controlnets=json.dumps([config])),files=files)
    if operation=="txt2img" and transport=="reuse":
        assert response.status_code==422 and response.json()["code"]=="iris_reference_invalid"
        with sessions() as db:assert db.query(GeneratedImage).count()==0
        return
    assert response.status_code==200,response.text
    record=response.json()["image"]
    from config.settings import settings
    with Image.open(Path(settings.outputs_dir)/record["filename"]) as image:
        pixels=np.asarray(image).copy()
        assert image.size==((64,64) if operation=="outpaint" else (32,32))
        if operation=="inpaint":assert np.array_equal(pixels[:,:16],np.asarray(source)[:,:16])
        if transport!="reuse" and operation in ("txt2img","img2img"):
            assert np.array_equal(pixels,np.asarray(reference.resize((32,32),Image.Resampling.BILINEAR)))
    assert record["parameters"]["controlnets"][0]["is_reference_guide"]
    assert not controls.loaded_iris_controls
    with sessions() as db:assert db.query(GeneratedImage).count()==1
    assert not torch.cuda.is_initialized()


def test_missing_guide_image_is_422_before_publication(client):
    connection,sessions,pipeline,controls=client
    raw={key:value for key,value in guide().items() if key!="image"}
    response=connection.request("POST","/api/v1/generate/txt2img",data=dict(prompt="red fox",width=32,height=32,steps=2,seed=14,attention_type="native",preview_enabled="false",controlnets=json.dumps([raw])))
    assert response.status_code==422 and response.json()["code"]=="iris_reference_invalid"
    with sessions() as db:assert db.query(GeneratedImage).count()==0
    assert not controls.loaded_iris_controls


@pytest.mark.parametrize("topology",["native","residual","hybrid"])
@pytest.mark.parametrize("format",[None,"int8","int8_convrot","fp8","fp8_e5m2"])
def test_guides_preserve_packed_storage_and_rewired_topology(topology,format):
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
    params=request()|dict(width=16,height=16,controlnets=[guide()])
    output=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    assert output==instance._generate_txt2img_iris_3b(params)[0].tobytes()
    assert all(torch.equal(before[key],value.view(torch.uint8)) for key,value in model.state_dict().items())


def test_guides_and_style_nag_guard_forecasts(monkeypatch):
    from iris_3b_style_generation_test import entry,trained
    instance=trained(manager());notices=[]
    monkeypatch.setattr("api.generation_status.add_warning",lambda message,**kw:notices.append((message,kw)))
    params=request()|dict(steps=4,nag_enable=True,nag_scale=4.,nag_tau=1.3,nag_alpha=.4,nag_sigma_end=0.,
        spectrum_enable=True,fbcache_enable=True,fbcache_threshold=1e6,style_transfer=entry(),controlnets=[guide()])
    actual=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    for code in ["spectrum_guard","fbcache_guard"]:
        assert any(kw.get("code")==code and "Reference Guide" in message for message,kw in notices)
    assert actual==instance._generate_txt2img_iris_3b(params|dict(spectrum_enable=False,fbcache_enable=False))[0].tobytes()


from iris_3b_generation_memory_test import cpu_transport,settings as swap_settings


def test_guide_and_style_coexist_with_real_cpu_frozen_conductor(cpu_transport):
    from iris_3b_style_generation_test import entry,trained
    instance=trained(manager());params=request()|dict(style_transfer=entry(),controlnets=[guide()])
    expected=instance._generate_txt2img_iris_3b(params)[0].tobytes()
    actual=instance._generate_txt2img_iris_3b(params|swap_settings(blocks_to_swap=2))[0].tobytes()
    assert actual==expected and all(c._closed for c in cpu_transport)
    assert not hasattr(instance.iris_3b_components["transformer"],"_block_offloader")


@pytest.mark.parametrize("kind,channels",[("lllite",3),("lllite",4),("standard",3),("standard",4)])
def test_public_mixed_guide_style_control_order_and_gallery(tmp_path,client,kind,channels):
    from iris_3b_control_job_api_test import artifact
    from iris_3b_style_generation_test import entry,trained
    connection,_,pipeline,controls=client;trained(pipeline)
    path=artifact(tmp_path,pipeline,kind,channels)
    style=dict(model_path="__style_transfer__",is_style_transfer=True,image_base64=base64.b64encode(png(entry()["image"])).decode(),style_blocks="0-1")
    condition=Image.new("RGB" if channels==3 else "RGBA",(13,19),(80,130,20) if channels==3 else (80,130,20,180))
    control=dict(model_path=path,image_base64=base64.b64encode(png(condition)).decode(),enable_preprocessor=False)
    reference={key:value for key,value in guide().items() if key!="image"}|dict(image_base64=base64.b64encode(png(guide()["image"])).decode())
    response=connection.request("POST","/api/v1/generate/txt2img",data=dict(prompt="fox",width=32,height=32,steps=2,seed=14,preview_enabled="false",attention_type="native",controlnets=json.dumps([style,reference,control])))
    assert response.status_code==200,response.text
    params=response.json()["image"]["parameters"]
    assert len(params["style_transfers"])==1 and len(params["controlnet_images"])==2
    assert params["controlnet_images"][0]["is_reference_guide"] and params["controlnet_images"][1]["model_path"]==path
    assert all(isinstance(entry["image"],str) for entry in params["controlnet_images"])
    assert len(controls.loaded_iris_controls)==1


def test_out_of_window_is_identity_and_invalid_canvas_nonfinite_are_refused():
    pixels=torch.zeros((1,3,12,8));current=executor([guide(start_step=333,end_step=334)])
    assert all(current.blend(pixels,index=index,total=3,sigma=0.) is pixels for index in range(3))
    current=executor([guide()])
    for bad in [torch.zeros((1,4,12,8)),torch.zeros((1,3,8,8)),torch.full((1,3,12,8),float("nan"))]:
        with pytest.raises(ValueError):current.blend(bad,index=0,total=3,sigma=0.)
    for index,total in [(True,3),(0,0),(3,3)]:
        with pytest.raises(ValueError):current.active(index,total)


def test_served_upload_defaults_and_openapi_match_all_four_route_signatures():
    import inspect,yaml
    from api import routes
    from api.param_defaults import GENERATION_DEFAULTS
    document=yaml.safe_load(Path("openapi.yaml").read_text(encoding="utf-8"))
    assert all(path.startswith("/") for path in document["paths"])
    schemas=document["components"]["schemas"]
    for operation,schema in [("txt2img","Txt2ImgRequest"),("img2img","Img2ImgRequest"),("inpaint","InpaintRequest"),("outpaint","OutpaintRequest")]:
        properties=schemas[schema]["allOf"][1]["properties"]
        field=properties["controlnet_images"]
        assert field["default"]==GENERATION_DEFAULTS["controlnet_images"]==[]
        assert field["items"]["format"]=="binary"
        default=inspect.signature(getattr(routes,"generate_"+operation)).parameters["controlnet_images"].default
        assert default.default==GENERATION_DEFAULTS["controlnet_images"]
