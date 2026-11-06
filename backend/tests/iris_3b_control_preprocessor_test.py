"""Native preview HTTP and prepared source reuse at the real generation boundary."""
from io import BytesIO
import asyncio
import base64
import numpy as np
import httpx
import pytest
import torch
from PIL import Image, ImageFilter
from fastapi import FastAPI
from api.error_handlers import APIError, api_error_handler
from api.controlnet_preprocessors import resolve_preprocessor_params
from api.param_defaults import CONTROLNET_PREPROCESSOR_DEFAULTS, CONTROLNET_PREPROCESSOR_UI_DEFAULTS
from api.generation_utils import process_controlnet_configs
from core.models.iris_3b.control_generation import preprocess_condition, request_controls
from iris_3b_control_inputs_test import image, encoded
from iris_3b_control_generation_test import setup
from iris_3b_generation_test import request
from iris_3b_full_trainer_test import cpu_threads


def preview(source, name, options=None, native=True):
    from api.routes import router
    app=FastAPI(); app.include_router(router,prefix="/api/v1")
    app.add_exception_handler(APIError,api_error_handler)
    data=dict(preprocessor=name,native_iris=str(native).lower()) | (options or {})
    data={key:str(value) for key,value in data.items() if value is not None}
    payload=base64.b64decode(encoded(source)) if isinstance(source,Image.Image) else source
    async def post():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            return await client.post("/api/v1/controlnet/preprocess-image",data=data,files={"image":("source.png",payload,"image/png")})
    return asyncio.run(post())


@pytest.mark.parametrize("name,options",[("canny",dict(low_threshold=10,high_threshold=80)),
    ("tile_colorfix+sharp",dict(down_sampling_rate=3.5,sharpness=2.)),
    ("blur",dict(blur_strength=8.)),("blur",dict(kernel_size=3)),("invert",{})])
def test_native_http_matches_generation_helper_and_preserves_alpha(name,options):
    source=image(4); response=preview(source,name,options)
    assert response.status_code==200,response.text
    decoded=Image.open(BytesIO(base64.b64decode(response.json()["preprocessed_image"].split(",")[1])))
    expected=preprocess_condition(source,name,options)
    assert decoded.mode=="RGBA" and np.array_equal(np.asarray(decoded),np.asarray(expected))
    assert np.array_equal(np.asarray(decoded.getchannel("A")),np.asarray(source.getchannel("A")))
    raw=dict(model_path="native",image=source,preprocessor=name,preprocessor_params=options)
    assert np.array_equal(np.asarray(request_controls(dict(controlnets=[raw]))[0]["image"]),np.asarray(expected))
    assert not torch.cuda.is_initialized()


def test_legacy_canny_accepts_endpoint_full_kwargs_and_keeps_rgb():
    response=preview(image(),"canny",native=False)
    assert response.status_code==200,response.text
    result=Image.open(BytesIO(base64.b64decode(response.json()["preprocessed_image"].split(",")[1])))
    assert result.mode=="RGB"


@pytest.mark.parametrize("source,name,options",[(b"broken","canny",{}),(image(),"unknown",{}),
    (image(),"canny",dict(low_threshold=200,high_threshold=10)),
    (image(),"blur",dict(blur_strength="nan")),(image(),"tile",dict(down_sampling_rate=.5))])
def test_native_http_refuses_invalid_images_processors_and_options(source,name,options):
    response=preview(source,name,options)
    assert response.status_code==422,response.text
    assert response.json()["code"]=="iris_control_invalid"


def test_native_http_refuses_detector_dependency_error(monkeypatch):
    from core.extensions.controlnet_preprocessor import ControlNetPreprocessor
    def fail(*args,**kwargs):raise ImportError("missing detector dependency")
    monkeypatch.setattr(ControlNetPreprocessor,"_preprocess_depth",fail)
    response=preview(image(),"depth_midas")
    assert response.status_code==422 and response.json()["code"]=="iris_control_invalid"


@pytest.mark.parametrize("options",[{"kernel_size":True},{"unknown":1},{"sharpness":float("inf")},
    {"blur_strength":-1},{"low_threshold":2.5},{"down_sampling_rate":10**400}])
def test_parameter_validation_before_detector(options):
    with pytest.raises(ValueError):resolve_preprocessor_params(options)


def test_source_reuse_bypasses_stale_payload_and_owns_source():
    raw=dict(model_path="native",use_input_image=True,image_base64="broken",enable_preprocessor=False)
    decoded,*_=process_controlnet_configs([raw],strict_native=True)
    source=image(); mask=Image.new("L",source.size,120)
    prepared=request_controls(dict(controlnets=[raw],controlnet_images=decoded),input_image=source,known_mask=mask)[0]["image"]
    assert prepared.mode=="RGBA" and np.array_equal(np.asarray(prepared.getchannel("A")),np.asarray(mask))
    prepared.putpixel((0,0),(1,2,3,4));assert source.mode=="RGB" and source.getpixel((0,0))!=(1,2,3)
    with pytest.raises(ValueError,match="requires an input image"):request_controls(dict(controlnets=[raw]))


@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
def test_real_inpaint_reuse_gets_resized_source_and_inverse_processed_mask(tmp_path,monkeypatch,sampler):
    instance,cn_manager,configs=setup(tmp_path,monkeypatch)
    for cn in configs:cn.update(use_input_image=True,image_base64="broken",preprocessor="invert",preprocessor_params=dict(sharpness=1.8))
    source=image(); mask=Image.new("L",source.size,0);mask.paste(255,(12,0,24,16))
    seen=[]
    import core.models.iris_3b.control_generation as control
    original=control.request_conditions
    def capture(*args,**kwargs):
        result=original(*args,**kwargs);seen.extend(result);return result
    monkeypatch.setattr(control,"request_conditions",capture)
    params=request()|dict(sampler=sampler,controlnets=configs,mask_blur=1.2)
    output,seed,_=instance._generate_inpaint_iris_3b(params,source,mask)
    prepared_mask=mask.resize((8,12),Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(1.2))
    alpha=255-np.asarray(prepared_mask)
    expected_rgb=255-np.asarray(source.resize((8,12),Image.Resampling.LANCZOS))
    assert output.size==(8,12) and seed==14 and len(seen)==2
    for cn in seen:
        assert np.array_equal(np.asarray(cn["image"].getchannel("A")),alpha)
        assert np.array_equal(np.asarray(cn["image"].convert("RGB")),expected_rgb)
    assert not torch.cuda.is_initialized()


def test_schema_exposes_separate_api_and_ui_blur_defaults():
    assert resolve_preprocessor_params(None)==CONTROLNET_PREPROCESSOR_DEFAULTS
    assert CONTROLNET_PREPROCESSOR_DEFAULTS["blur_strength"] is None
    assert CONTROLNET_PREPROCESSOR_UI_DEFAULTS["blur_strength"]==1.5
