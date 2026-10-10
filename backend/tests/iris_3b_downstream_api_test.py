"""Real ASGI Iris downstream inference and gallery/depth publication on CPU."""
import asyncio
from contextlib import asynccontextmanager
import io

from fastapi import FastAPI
import httpx
import numpy as np
from PIL import Image
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
import torch

from iris_3b_downstream_test import package,image
from iris_3b_full_trainer_test import cpu_threads
from api import routes as shared
from api.iris_downstream_routes import router
from api.param_defaults import IRIS_DOWNSTREAM_DEFAULTS
from api.generation_status import get_snapshot as snapshot
from database import get_gallery_db
from database.models import GeneratedImage


@pytest.fixture
def client(tmp_path,monkeypatch):
    from config.settings import settings
    from core.gpu_coordinator import gpu_coordinator
    monkeypatch.setattr(settings,"outputs_dir",str(tmp_path/"outputs"))
    monkeypatch.setattr(shared.pipeline_manager,"device","cpu")
    monkeypatch.setattr(shared.manager,"send_progress_sync",lambda *a,**k:None)
    @asynccontextmanager
    async def slot(**kwargs):yield
    monkeypatch.setattr(gpu_coordinator,"generation_slot",slot)
    engine=create_engine("sqlite://",poolclass=StaticPool,connect_args={"check_same_thread":False})
    GeneratedImage.__table__.create(engine)
    sessions=sessionmaker(bind=engine)
    def session():
        with sessions() as db:yield db
    app=FastAPI();app.include_router(router,prefix="/api/v1")
    from api.error_handlers import register_error_handlers
    register_error_handlers(app)
    app.dependency_overrides[get_gallery_db]=session
    class Client:
        def request(self,method,path,**kwargs):
            async def run():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as connection:
                    return await connection.request(method,path,**kwargs)
            return asyncio.run(run())
    yield Client(),sessions
    assert not torch.cuda.is_initialized()
    engine.dispose()


def send(client,root,task,**params):
    stream=io.BytesIO();image(13,9).save(stream,format="PNG")
    return client.request("POST","/api/v1/generate/iris-downstream",
        data=dict(model_path=str(root),task=task,**params),files={"image":("input.png",stream.getvalue(),"image/png")})


@pytest.mark.parametrize("task", ["depth","restoration"])
def test_real_http_native_output_gallery_and_depth(tmp_path,client,task):
    connection,sessions=client;root=package(tmp_path,task)
    response=send(connection,root,task)
    assert response.status_code==200,response.text
    body=response.json();record=body["image"]
    assert record["generation_type"]==f"iris_{task}" and record["parameters"]["model_path"]==str(root)
    from config.settings import settings
    with Image.open(__import__("pathlib").Path(settings.outputs_dir)/record["filename"]) as saved:
        expected=(13,9) if task=="depth" else (52,36)
        assert saved.size==expected
    raw=connection.request("GET",f"/api/v1/images/{record['id']}/iris-depth")
    if task=="depth":
        assert body["depth_image_id"]==record["id"] and raw.status_code==200
        depth=np.load(io.BytesIO(raw.content),allow_pickle=False)
        assert depth.dtype==np.float32 and depth.shape==(9,13) and np.isfinite(depth).all()
    else:assert raw.status_code==404 and body["depth_image_id"] is None
    assert snapshot()["status"]=="idle"
    with sessions() as db:assert db.query(GeneratedImage).count()==1


def test_defaults_match_form_and_openapi(client):
    import yaml
    from pathlib import Path
    connection,_=client
    assert connection.request("GET","/api/v1/schema/iris-downstream-defaults").json()==IRIS_DOWNSTREAM_DEFAULTS
    spec=yaml.safe_load(Path("openapi.yaml").read_text(encoding="utf-8"))
    props=spec["components"]["schemas"]["IrisDownstreamRequest"]["properties"]
    for key,value in IRIS_DOWNSTREAM_DEFAULTS.items():assert props[key]["default"]==value


@pytest.mark.parametrize("params", [{"task":"other"},{"scale":"nan"},{"scale":5},{"max_side":-1},{"input_short_side":1}])
def test_invalid_form_values_precede_model_load(client,params):
    connection,_=client
    stream=io.BytesIO();image(4,4).save(stream,format="PNG")
    response=connection.request("POST","/api/v1/generate/iris-downstream",data={"model_path":"missing",**params},
        files={"image":("input.png",stream.getvalue(),"image/png")})
    assert response.status_code==422


def test_invalid_image_and_missing_package_release_lifecycle(tmp_path,client):
    connection,sessions=client
    response=connection.request("POST","/api/v1/generate/iris-downstream",data={"model_path":"missing"},
        files={"image":("bad.png",b"not an image","image/png")})
    assert response.status_code==400
    response=send(connection,tmp_path/"missing","depth")
    assert response.status_code==400
    with sessions() as db:assert db.query(GeneratedImage).count()==0
    assert snapshot()["status"]=="error"


def test_commit_failure_removes_owned_artifacts(tmp_path,client,monkeypatch):
    connection,sessions=client
    from sqlalchemy.orm import Session
    from config.settings import settings
    from pathlib import Path
    monkeypatch.setattr(Session,"commit",lambda self:(_ for _ in ()).throw(OSError("disk failure")))
    response=send(connection,package(tmp_path,"depth"),"depth")
    assert response.status_code==500
    assert not list(Path(settings.outputs_dir).glob("iris_*"))
    with sessions() as db:assert db.query(GeneratedImage).count()==0


def test_cancel_before_model_load(tmp_path,client,monkeypatch):
    connection,_=client
    from core.gpu_coordinator import gpu_coordinator
    @asynccontextmanager
    async def cancelled_slot(**kwargs):
        shared.pipeline_manager.cancel_generation()
        yield
    monkeypatch.setattr(gpu_coordinator,"generation_slot",cancelled_slot)
    response=send(connection,tmp_path/"missing","depth")
    assert response.status_code==409 and "cancelled" in response.text


@pytest.mark.parametrize("filename", ["../outside.png", "C:/outside.png"])
def test_depth_download_refuses_outside_gallery_paths(client,filename):
    connection,sessions=client
    with sessions() as db:
        record=GeneratedImage(filename=filename,generation_type="iris_depth",parameters={})
        db.add(record);db.commit();identity=record.id
    response=connection.request("GET",f"/api/v1/images/{identity}/iris-depth")
    assert response.status_code==403


def test_budget_resize_is_reported_and_persisted(tmp_path,client):
    connection,_=client;root=package(tmp_path,"restoration")
    stream=io.BytesIO();image(100,100).save(stream,format="PNG")
    response=connection.request("POST","/api/v1/generate/iris-downstream",data=dict(model_path=str(root),task="restoration",
        input_short_side=64,input_long_side=64,scale=.25),files={"image":("input.png",stream.getvalue(),"image/png")})
    assert response.status_code==200,response.text
    body=response.json();params=body["image"]["parameters"]
    assert (params["source_width"],params["input_width"],params["width"])==(100,64,16)
    assert any(warning["code"]=="iris_input_budget" for warning in body["warnings"])


def test_cancel_during_restoration_tiles_creates_no_gallery_artifact(tmp_path,client,monkeypatch):
    connection,sessions=client
    from config.settings import settings
    from pathlib import Path
    monkeypatch.setattr(shared.manager,"send_progress_sync",lambda *a,**k:shared.pipeline_manager.cancel_generation())
    response=send(connection,package(tmp_path,"restoration"),"restoration",scale=1)
    assert response.status_code==409,response.text
    with sessions() as db:assert db.query(GeneratedImage).count()==0
    assert not list(Path(settings.outputs_dir).glob("iris_*"))



def test_awaiting_task_cancel_drains_worker_before_slot_release(client,monkeypatch):
    import threading
    from types import SimpleNamespace
    from starlette.datastructures import UploadFile
    from core.models.iris_3b import downstream
    from core.models.iris_3b.runtime import IrisCancelled
    from core.gpu_coordinator import gpu_coordinator
    from core.model_state_coordinator import model_state_coordinator
    from api.iris_downstream_routes import generate_downstream
    _,sessions=client
    started,release=threading.Event(),threading.Event();events=[]
    class Runner:
        def __init__(self,*args,**kwargs):self.predictor=SimpleNamespace(to=lambda *a:None)
        def depth(self,*args,**kwargs):
            started.set()
            assert release.wait(5)
            if kwargs["cancelled"]():raise IrisCancelled("cancelled")
            pytest.fail("Cancellation did not reach worker")
    monkeypatch.setattr(downstream,"DownstreamModel",Runner)
    @asynccontextmanager
    async def slot(**kwargs):
        events.append("enter")
        try:yield
        finally:events.append("exit")
    monkeypatch.setattr(gpu_coordinator,"generation_slot",slot)
    async def run():
        stream=io.BytesIO();image(4,4).save(stream,format="PNG");stream.seek(0)
        with sessions() as db:
            pending=asyncio.create_task(generate_downstream(model_path="fake",image=UploadFile(stream,filename="input.png"),db=db,**IRIS_DOWNSTREAM_DEFAULTS))
            try:
                assert await asyncio.to_thread(started.wait,2)
                pending.cancel()
                await asyncio.sleep(.05)
                assert events==["enter"] and not pending.done()
                assert model_state_coordinator.snapshot()["active_generations"]==1
            finally:release.set()
            with pytest.raises(asyncio.CancelledError):await pending
        assert events==["enter","exit"]
        assert model_state_coordinator.snapshot()["active_generations"]==0
    asyncio.run(run())


@pytest.mark.parametrize("backend",["unknown","sla"])
def test_attention_selection_refused_before_downstream_load(client,monkeypatch,backend):
    connection,_=client
    def forbidden(*args,**kwargs):pytest.fail("invalid attention reached model loading")
    monkeypatch.setattr("core.models.iris_3b.downstream.DownstreamModel",forbidden)
    stream=io.BytesIO();image(4,4).save(stream,format="PNG")
    response=connection.request("POST","/api/v1/generate/iris-downstream",
        data={"model_path":"missing","attention_type":backend},
        files={"image":("input.png",stream.getvalue(),"image/png")})
    assert response.status_code==400
