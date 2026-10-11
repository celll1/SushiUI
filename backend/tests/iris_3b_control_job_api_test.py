"""Real multipart routes, PipelineManager dispatch and native control publication."""
import asyncio
import base64
from contextlib import asynccontextmanager
import io
import json
from pathlib import Path
import httpx
import numpy as np
from PIL import Image
import pytest
from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_generation_test import manager
from api import routes
from api.generation_status import get_snapshot
from api.error_handlers import register_error_handlers
from database import get_gallery_db
from database.models import GeneratedImage
from core.extensions.controlnet_manager import ControlNetManager
from core.models.iris_3b.control_network import IrisLLLiteControl
from core.models.iris_3b.standard_control import IrisStandardControl
from core.models.iris_3b.control_artifacts import save_control


def png(image):
    stream=io.BytesIO();image.save(stream,format="PNG");return stream.getvalue()


@pytest.fixture
def client(tmp_path,monkeypatch):
    from config.settings import settings
    from core.gpu_coordinator import gpu_coordinator
    for name in ("outputs_dir","thumbnails_dir"):
        directory=tmp_path/name;directory.mkdir();monkeypatch.setattr(settings,name,str(directory))
    from core.pipeline import DiffusionPipelineManager
    pipeline=DiffusionPipelineManager()
    pipeline._original_te=[]
    monkeypatch.setattr(routes,"pipeline_manager",pipeline)
    tiny=manager()
    monkeypatch.setattr(pipeline,"iris_3b_components",tiny.iris_3b_components)
    monkeypatch.setattr(pipeline,"is_iris_3b_model",True)
    monkeypatch.setattr(pipeline,"device","cpu")
    monkeypatch.setattr(pipeline,"current_model_info",dict(type="iris_3b",source="iris-fixture",model_hash="fixture"))
    monkeypatch.setattr(routes.manager,"send_progress_sync",lambda *a,**k:None)
    controls=ControlNetManager(str(tmp_path/"controlnet"))
    monkeypatch.setattr("core.extensions.controlnet_manager.controlnet_manager",controls)
    @asynccontextmanager
    async def slot(**kwargs):yield
    monkeypatch.setattr(gpu_coordinator,"generation_slot",slot)
    engine=create_engine("sqlite://",poolclass=StaticPool,connect_args={"check_same_thread":False})
    GeneratedImage.__table__.create(engine);sessions=sessionmaker(bind=engine)
    def session():
        with sessions() as db:yield db
    app=FastAPI();app.include_router(routes.router,prefix="/api/v1")
    from api.schema_routes import router as schemas
    app.include_router(schemas,prefix="/api/v1");register_error_handlers(app)
    app.dependency_overrides[get_gallery_db]=session
    class Client:
        def request(self,method,path,**kwargs):
            async def run():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as connection:
                    return await connection.request(method,path,**kwargs)
            return asyncio.run(run())
    yield Client(),sessions,pipeline,controls
    controls.unload_all();engine.dispose()
    assert not torch.cuda.is_initialized()


def artifact(tmp_path,pipeline,kind,channels):
    model=pipeline.iris_3b_components["transformer"]
    if kind=="standard":
        network=IrisStandardControl(model,input_channels=channels,conditioning_channels=5,init_from_base=True)
        with torch.no_grad():
            for layer in network.outputs.values():layer.weight.normal_(std=.1)
    else:
        network=IrisLLLiteControl(model,input_channels=channels,conditioning_channels=5,rank=3)
        with torch.no_grad():
            for layer in network.residuals.values():layer.up.weight.normal_(std=.1)
    path=tmp_path/"controlnet"/f"{kind}-{channels}.safetensors"
    save_control(network,model,path,step=3,epoch=1)
    return path.name


@pytest.mark.parametrize("kind",["standard","lllite"])
@pytest.mark.parametrize("channels",[3,4])
@pytest.mark.parametrize("operation,transport",[("txt2img","base64"),("txt2img","multipart"),("img2img","base64"),("img2img","multipart"),("inpaint","base64"),("inpaint","multipart"),("outpaint","base64"),("outpaint","multipart")])
def test_native_control_real_http_png_gallery_and_cleanup(tmp_path,client,kind,channels,operation,transport):
    connection,sessions,pipeline,controls=client
    path=artifact(tmp_path,pipeline,kind,channels)
    condition=Image.new("RGB" if channels==3 else "RGBA",(13,19),(20,110,230) if channels==3 else (20,110,230,180))
    config=dict(model_path=path,strength=.8,start_step=0,end_step=1000)
    data=dict(prompt="red fox",width=32,height=32,steps=2,seed=14,attention_type="native",preview_enabled="false",mask_blur=0)
    source=Image.fromarray(np.arange(32*32*3,dtype=np.uint8).reshape(32,32,3))
    files=[]
    if operation!="txt2img":files.append(("image",("input.png",png(source),"image/png")))
    if operation=="inpaint":
        mask=Image.new("L",(32,32),0);mask.paste(255,(16,0,32,32))
        files.append(("mask",("mask.png",png(mask),"image/png")))
    if operation=="outpaint":
        data.update(canvas_width=64,canvas_height=64,place_x=16,place_y=16,place_width=32,place_height=32,denoising_strength=1.,outpaint_paste_feather_px=0)
    plain=connection.request("POST",f"/api/v1/generate/{operation}",data=data,files=files)
    assert plain.status_code==200,plain.text
    from config.settings import settings
    with Image.open(Path(settings.outputs_dir)/plain.json()["image"]["filename"]) as saved:baseline=np.asarray(saved).copy()
    if transport=="base64":config["image_base64"]=base64.b64encode(png(condition)).decode()
    else:files.append(("controlnet_images",("condition.png",png(condition),"image/png")))
    before={name:value.clone() for name,value in pipeline.iris_3b_components["transformer"].state_dict().items()}
    response=connection.request("POST",f"/api/v1/generate/{operation}",data=data|dict(controlnets=json.dumps([config])),files=files)
    assert response.status_code==200,response.text
    body=response.json();record=body["image"]
    assert body["success"] and body["actual_seed"]==14
    assert not any("controlnet" in warning.get("message","").lower() for warning in body["warnings"])
    with Image.open(Path(settings.outputs_dir)/record["filename"]) as saved:
        assert saved.size==((64,64) if operation=="outpaint" else (32,32))
        assert not np.array_equal(np.asarray(saved),baseline)
        if operation=="inpaint":assert np.array_equal(np.asarray(saved)[:,:16],np.asarray(source)[:,:16])
    assert (Path(settings.thumbnails_dir)/record["filename"]).is_file()
    assert record["generation_type"]==operation
    assert record["parameters"]["controlnets"][0]["model_path"]==path
    assert isinstance(record["parameters"]["controlnet_images"][0]["image"],str)
    with sessions() as db:assert db.query(GeneratedImage).count()==2
    assert get_snapshot()["status"]=="idle"
    for name,value in before.items():assert torch.equal(value,pipeline.iris_3b_components["transformer"].state_dict()[name])
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in pipeline.iris_3b_components["transformer"].modules())
    assert all(next(entry["module"].parameters()).device.type=="cpu" for entry in controls.loaded_iris_controls.values())


@pytest.mark.parametrize("damage",["no_config","count","base64_and_upload","reuse_and_upload","bad_image"])
def test_native_upload_refusal_publishes_no_image_or_gallery(tmp_path,client,damage):
    connection,sessions,pipeline,controls=client
    path=artifact(tmp_path,pipeline,"standard",4)
    config=dict(model_path=path)
    condition=png(Image.new("RGBA",(13,19),(20,110,230,180)))
    if damage=="base64_and_upload":config["image_base64"]=base64.b64encode(condition).decode()
    if damage=="reuse_and_upload":config["use_input_image"]=True
    configs=[] if damage=="no_config" else [config,config] if damage=="count" else [config]
    response=connection.request("POST","/api/v1/generate/txt2img",
        data=dict(prompt="red fox",width=32,height=32,steps=2,seed=14,attention_type="native",preview_enabled="false",controlnets=json.dumps(configs)),
        files=[("controlnet_images",("condition.png",b"broken" if damage=="bad_image" else condition,"image/png"))])
    assert response.status_code==422,response.text
    from config.settings import settings
    assert not list(Path(settings.outputs_dir).iterdir())
    with sessions() as db:assert db.query(GeneratedImage).count()==0
    assert not controls.loaded_iris_controls


@pytest.mark.parametrize("kind",["standard","lllite"])
@pytest.mark.parametrize("failure",["cancel","forward_error"])
def test_native_http_failure_cleanup_and_next_request(tmp_path,client,kind,failure):
    connection,sessions,pipeline,controls=client
    path=artifact(tmp_path,pipeline,kind,4)
    model=pipeline.iris_3b_components["transformer"]
    before={name:value.clone() for name,value in model.state_dict().items()}
    def fail(*args):
        if failure=="cancel":pipeline.cancel_requested=True
        else:raise RuntimeError("injected native base failure")
    handle=model.register_forward_pre_hook(fail)
    config=dict(model_path=path,image_base64=base64.b64encode(png(Image.new("RGBA",(13,19),(20,110,230,180)))).decode())
    data=dict(prompt="red fox",width=32,height=32,steps=2,seed=14,attention_type="native",preview_enabled="false")
    try:response=connection.request("POST","/api/v1/generate/txt2img",data=data|dict(controlnets=json.dumps([config])))
    finally:handle.remove()
    assert response.status_code==500,response.text
    assert get_snapshot()["status"]=="error"
    from config.settings import settings
    assert not list(Path(settings.outputs_dir).iterdir())
    with sessions() as db:assert db.query(GeneratedImage).count()==0
    for name,value in before.items():assert torch.equal(value,model.state_dict()[name])
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in model.modules())
    assert controls.loaded_iris_controls
    assert all(next(entry["module"].parameters()).device.type=="cpu" for entry in controls.loaded_iris_controls.values())
    assert pipeline.iris_3b_components["text_encoder"].moves[-1]=="cpu"
    recovered=connection.request("POST","/api/v1/generate/txt2img",data=data)
    assert recovered.status_code==200,recovered.text
    assert get_snapshot()["status"]=="idle"
    with sessions() as db:assert db.query(GeneratedImage).count()==1


def test_shared_multipart_decoder_retains_condition_alpha_and_config():
    from api.generation_utils import process_controlnet_configs
    image=Image.new("RGBA",(13,19),(20,110,230,180))
    decoded,style,styles,_=process_controlnet_configs([dict(model_path="control.safetensors",strength=.7)],uploaded_images=[png(image)])
    assert style is None and not styles and len(decoded)==1
    assert decoded[0]["model_path"]=="control.safetensors" and decoded[0]["strength"]==.7
    assert np.array_equal(np.asarray(decoded[0]["image"]),np.asarray(image))



def test_native_generation_capability_matches_http_execution(client):
    connection,*_=client
    response=connection.request("GET","/api/v1/schema/arch-capabilities")
    assert response.status_code==200,response.text
    unsupported=response.json()["unsupported"]["iris_3b"]
    assert "controlnets" not in unsupported and "style_transfer" not in unsupported
