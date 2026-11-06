"""Canonical control entry defaults, strict API decoding and real shared processors."""
from pathlib import Path
from io import BytesIO
import asyncio
import base64
import sys
import numpy as np
import pytest
import torch
import yaml
import httpx
from fastapi import FastAPI
from api.error_handlers import APIError
from PIL import Image
from iris_3b_full_trainer_test import cpu_threads
from api.param_defaults import CONTROLNET_ITEM_DEFAULTS
from api.controlnet_inputs import resolve_controlnet_item
from api.generation_utils import process_controlnet_configs
from core.models.iris_3b.control_generation import request_controls
from core.extensions.controlnet_preprocessor import ControlNetPreprocessor


def image(channels=3):
    rgb=np.zeros((16,24,3),dtype=np.uint8);rgb[:,12:]=[200,90,30];rgb[8:,:12]=[10,160,230]
    source=Image.fromarray(rgb)
    if channels==4:
        source=source.convert("RGBA");source.putalpha(Image.fromarray(np.tile(np.array([0,128,255],dtype=np.uint8), (16,8))))
    return source


def encoded(source):
    buffer=BytesIO();source.save(buffer,format="PNG");return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_schema_http_defaults_pydantic_and_openapi_agree():
    from api.routes import ControlNetConfig
    from api.schema_routes import router
    app=FastAPI();app.include_router(router,prefix="/api/v1")
    async def fetch():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            return await client.get("/api/v1/schema/generation-defaults")
    response=asyncio.run(fetch());assert response.status_code==200
    defaults=response.json()["controlnet_item"]
    assert defaults==CONTROLNET_ITEM_DEFAULTS
    values=ControlNetConfig(model_path="iris.safetensors").model_dump()
    assert {key:values[key] for key in defaults}==defaults
    schemas=yaml.safe_load(Path("openapi.yaml").read_text(encoding="utf-8"))["components"]["schemas"]
    declared=schemas["ControlNetItemDefaults"]
    assert set(declared["required"])==set(defaults)
    assert {key:value["default"] for key,value in declared["properties"].items()}==defaults
    assert schemas["ControlNetRequestItem"]["required"]==["model_path"]


def test_minimal_decoded_entry_uses_full_window_without_mutating_input():
    raw=dict(model_path="iris.safetensors",image_base64=encoded(image(4)))
    original=dict(raw);decoded,*_=process_controlnet_configs([raw],strict_native=True)
    assert raw==original and decoded[0]["start_step"]==0 and decoded[0]["end_step"]==1000
    assert decoded[0]["image"].mode=="RGBA"
    actual=request_controls(dict(controlnets=[raw],controlnet_images=decoded))[0]
    assert actual["strength"]==CONTROLNET_ITEM_DEFAULTS["strength"]
    assert actual["end_step"]==CONTROLNET_ITEM_DEFAULTS["end_step"] and actual["image"].mode=="RGBA"


def test_resolver_and_decode_read_central_defaults_at_use_time(monkeypatch):
    monkeypatch.setitem(CONTROLNET_ITEM_DEFAULTS,"strength",.37)
    monkeypatch.setitem(CONTROLNET_ITEM_DEFAULTS,"start_step",123)
    monkeypatch.setitem(CONTROLNET_ITEM_DEFAULTS,"end_step",789)
    raw=dict(model_path="iris.safetensors",image_base64=encoded(image()))
    decoded,*_=process_controlnet_configs([raw],strict_native=True)
    actual=request_controls(dict(controlnets=[raw],controlnet_images=decoded))[0]
    assert (decoded[0]["strength"],actual["start_step"],actual["end_step"])==(.37,123,789)


@pytest.mark.parametrize("patch",[
    dict(strength=True),dict(strength=float("nan")),dict(strength=float("inf")),dict(strength=10**400),
    dict(start_step=-1),dict(start_step=500,end_step=100),dict(start_step=0.),dict(end_step=1001),
    dict(layer_weights={"a":True}),dict(layer_weights={"a":float("nan")}),dict(layer_weights={"a":10**400}),
    dict(strength=1e308,layer_weights={"a":1e308}),dict(layer_weights=[]),dict(layer_weights={1:.2}),
    dict(enable_preprocessor="false"),dict(is_lllite=1),dict(is_reference_guide=True,is_lllite=True),
    dict(prompt="separate control text"),dict(preprocessor=3),dict(model_path=""),dict(image_base64=23),
])
def test_strict_decode_rejects_invalid_items_without_loading_or_rng(patch):
    raw=dict(model_path="iris.safetensors",image_base64=encoded(image()))|patch
    rng=torch.get_rng_state().clone()
    with pytest.raises(APIError) as error:process_controlnet_configs([raw],strict_native=True)
    assert error.value.status_code==422
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()


@pytest.mark.parametrize("raw",[{},"",False,None,[None]])
def test_strict_decode_requires_an_array_of_objects(raw):
    with pytest.raises(APIError) as error:process_controlnet_configs(raw,strict_native=True)
    assert error.value.status_code==422


@pytest.mark.parametrize("payload",["%%%",base64.b64encode(b"not an image").decode("ascii")])
def test_all_architectures_refuse_bad_selected_images(payload):
    config=dict(model_path="iris.safetensors",image_base64=payload)
    with pytest.raises(APIError) as error:process_controlnet_configs([config],strict_native=True)
    assert error.value.status_code==422
    with pytest.raises(APIError) as legacy:process_controlnet_configs([config])
    assert legacy.value.status_code==422


@pytest.mark.parametrize("name",["canny","invert","binary","threshold"])
@pytest.mark.parametrize("channels",[3,4])
def test_real_shared_processor_keeps_condition_geometry_and_known_alpha(name,channels):
    source=image(channels)
    actual=request_controls(dict(controlnets=[dict(model_path="iris.safetensors",image=source,preprocessor=name)]))[0]["image"]
    expected=ControlNetPreprocessor(device="cpu").preprocess(source.convert("RGB"),name,_strict=True)
    assert np.array_equal(np.asarray(actual.convert("RGB")),np.asarray(expected.convert("RGB")))
    assert actual.size==source.size
    if channels==4:assert np.array_equal(np.asarray(actual.getchannel("A")),np.asarray(source.getchannel("A")))
    assert not torch.cuda.is_initialized()


def test_disabled_preprocessor_preserves_supplied_image_and_auto_name_runs_once(monkeypatch):
    source=image(4)
    disabled=request_controls(dict(controlnets=[dict(model_path="iris.safetensors",image=source,preprocessor="unknown",enable_preprocessor=False)]))[0]
    assert disabled["image"] is source
    calls=[];original=ControlNetPreprocessor.preprocess
    def track(self,*a,**k):calls.append(a[1]);return original(self,*a,**k)
    monkeypatch.setattr(ControlNetPreprocessor,"preprocess",track)
    actual=request_controls(dict(controlnets=[dict(model_path="iris_canny.safetensors",image=source)]))[0]
    assert calls==["canny"] and actual["image"].mode=="RGBA"


@pytest.mark.parametrize("name",["depth_midas","openpose","normal_bae","softedge_hed","lineart","segment_ofade20k","mlsd","scribble_hed"])
def test_learned_processor_failure_is_not_pseudo_depth_in_native_generation(monkeypatch,name):
    monkeypatch.setitem(sys.modules,"controlnet_aux",None)
    source=image()
    with pytest.raises(ValueError,match="preprocessor failed") as error:
        request_controls(dict(controlnets=[dict(model_path="iris.safetensors",image=source,preprocessor=name)]))
    assert isinstance(error.value.__cause__,ImportError)
    legacy=ControlNetPreprocessor(device="cpu").preprocess(source,"depth_midas")
    assert legacy.mode=="RGB" and np.array_equal(np.asarray(legacy)[:,:,0],np.asarray(legacy)[:,:,1])


def test_direct_native_base64_and_empty_invalid_config_types():
    raw=dict(model_path="iris.safetensors",image_base64=encoded(image(4)))
    assert request_controls(dict(controlnets=[raw]))[0]["image"].mode=="RGBA"
    for value in [{},False,""]:
        with pytest.raises(ValueError):request_controls(dict(controlnets=value))


@pytest.mark.parametrize("channels",[3,4])
@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
def test_minimal_api_decoding_and_preprocessing_reach_real_generation(tmp_path,monkeypatch,channels,sampler):
    from iris_3b_control_generation_test import setup
    from iris_3b_generation_test import request
    instance,manager,configs=setup(tmp_path,monkeypatch)
    selected=configs[0 if channels==3 else 1]
    raw=dict(model_path=selected["model_path"],image_base64=encoded(image(channels)),preprocessor="canny")
    rng=torch.get_rng_state().clone()
    decoded,*_=process_controlnet_configs([raw],strict_native=True)
    params=request()|dict(sampler=sampler,controlnets=[raw],controlnet_images=decoded)
    active,seed,_=instance._generate_txt2img_iris_3b(params)
    plain,plain_seed,_=instance._generate_txt2img_iris_3b(request()|dict(sampler=sampler))
    assert seed==plain_seed==14 and not np.array_equal(np.asarray(active),np.asarray(plain))
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()
    assert all(next(entry["module"].parameters()).device.type=="cpu" for entry in manager.loaded_iris_controls.values())


def test_learned_runtime_failure_is_not_swallowed_by_strict_dispatch(monkeypatch):
    from types import SimpleNamespace
    class Detector:
        @classmethod
        def from_pretrained(cls,*a,**k):return cls()
        def __call__(self,*a,**k):raise RuntimeError("detector failed")
    monkeypatch.setitem(sys.modules,"controlnet_aux",SimpleNamespace(MidasDetector=Detector,ZoeDetector=Detector,LeresDetector=Detector))
    with pytest.raises(ValueError,match="preprocessor failed") as error:
        request_controls(dict(controlnets=[dict(model_path="iris.safetensors",image=image(),preprocessor="depth_midas")]))
    assert isinstance(error.value.__cause__,RuntimeError) and not torch.cuda.is_initialized()


@pytest.mark.parametrize("name",["generate_txt2img","generate_img2img","generate_inpaint","generate_outpaint"])
def test_actual_image_handler_error_boundary_keeps_422_and_failure_cleanup(name):
    import ast
    import api.routes as routes
    source=Path("backend/api/routes.py").read_text(encoding="utf-8")
    tree=ast.parse(source);function=next(node for node in tree.body if isinstance(node,ast.AsyncFunctionDef) and node.name==name)
    boundary=next(node for node in function.body if isinstance(node,ast.Try) and any(isinstance(h.type,ast.Name) and h.type.id=="APIError" for h in node.handlers))
    bad=dict(model_path="iris.safetensors",strength=float("nan"));calls=[]
    scope=dict(routes.__dict__,_gen_id="control-input-test",bad=bad,
        fail_generation=lambda message,**kw:calls.append((message,kw["generation_id"])),
        attach_error_context=lambda error,identity:setattr(error,"test_identity",identity))
    wrapped=ast.Try(body=ast.parse("process_controlnet_configs([bad],strict_native=True)").body,
        handlers=boundary.handlers,orelse=[],finalbody=[])
    executable=ast.fix_missing_locations(ast.Module(body=[wrapped],type_ignores=[]))
    with pytest.raises(APIError) as error:exec(compile(executable,"native_control_error_boundary","exec"),scope)
    assert error.value.status_code==422 and error.value.code=="iris_control_invalid"
    assert error.value.test_identity=="control-input-test" and len(calls)==1 and calls[0][1]=="control-input-test"
