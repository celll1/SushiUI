"""Queued identity is checked inside the live model gate, without model tensors."""
import asyncio
import json
import threading
from types import SimpleNamespace
from urllib.parse import quote

import httpx
import pytest
import yaml
from fastapi import Depends, FastAPI

from api import generation_identity as identity, generation_status as status
from api.error_handlers import register_error_handlers
from core import model_state_coordinator as lifecycle


@pytest.fixture
def live(monkeypatch):
    from core import pipeline
    coordinator=lifecycle.ModelStateCoordinator()
    monkeypatch.setattr(lifecycle,"model_state_coordinator",coordinator)
    monkeypatch.setattr(identity,"model_state_coordinator",coordinator)
    monkeypatch.setattr(identity,"SERVER_ID","a"*32)
    manager=SimpleNamespace(current_model_info={"type":"anima","source":"fixture/モデル%v1.safetensors"},
        model_revision=3,component_revision=7,component_health="ready",consume_load_warnings=lambda:[])
    monkeypatch.setattr(pipeline,"pipeline_manager",manager)
    return manager,coordinator


def header(value):
    return {"X-SushiUI-Expected-Model":quote(json.dumps(value,ensure_ascii=False),safe="")}


def application(before=None):
    app=FastAPI();register_error_handlers(app)
    @app.post("/generate",dependencies=[Depends(identity.generation_identity_dependency)])
    async def generate():
        if before:await before()
        generation=status.start_generation("identity-fixture")
        try:return {"success":True}
        finally:status.complete_generation({},generation_id=generation)
    return app


def request(app,headers=None):
    async def call():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            return await client.post("/generate",headers=headers)
    return asyncio.run(call())


def test_unicode_identity_and_legacy_omission(live):
    manager,coordinator=live
    app=application()
    assert request(app,header(identity.capture_model_identity(manager))).status_code==200
    assert request(app).status_code==200
    assert coordinator.snapshot()["active_generations"]==0


@pytest.mark.parametrize("field,value",[("server_id","b"*32),("type","sdxl"),("source","other"),
    ("model_revision",4),("component_revision",8)])
def test_mismatch_refuses_without_bucket_or_leaked_generation(live,field,value):
    manager,coordinator=live
    expected=identity.capture_model_identity(manager);expected[field]=value
    next_id=status._next_id
    response=request(application(),header(expected))
    assert response.status_code==409
    assert response.json()["code"]=="generation_identity_mismatch"
    assert status._next_id==next_id
    assert coordinator.snapshot()["active_generations"]==0


@pytest.mark.parametrize("field,value",[("schema_version",True),("schema_version",2),("model_revision",True),
    ("component_revision",-1),("server_id","bad"),("source",[]),("extra","unrecognized")])
def test_malformed_header_is_explicit_400(live,field,value):
    expected=identity.capture_model_identity(live[0]);expected[field]=value
    response=request(application(),header(expected))
    assert response.status_code==400 and response.json()["code"]=="generation_identity_invalid"
    assert live[1].snapshot()["active_generations"]==0


def test_invalid_json_and_oversized_header(live):
    app=application()
    assert request(app,{"X-SushiUI-Expected-Model":"%7Bbad"}).status_code==400
    assert request(app,{"X-SushiUI-Expected-Model":"x"*8193}).status_code==422
    assert live[1].snapshot()["active_generations"]==0


def test_preflight_to_start_component_change_is_rejected(live):
    manager,coordinator=live
    expected=identity.capture_model_identity(manager)
    async def switch():manager.component_revision+=1
    response=request(application(switch),header(expected))
    assert response.status_code==409 and response.json()["code"]=="generation_identity_mismatch"
    assert coordinator.snapshot()["active_generations"]==0


def test_parallel_http_contexts_do_not_share_expectations(live):
    manager,coordinator=live
    async def run():
        arrived=0;ready=asyncio.Event()
        async def barrier():
            nonlocal arrived
            arrived+=1
            if arrived==2:ready.set()
            await asyncio.wait_for(ready.wait(),5)
        app=application(barrier)
        good=identity.capture_model_identity(manager);bad={**good,"component_revision":99}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            responses=await asyncio.gather(client.post("/generate",headers=header(good)),client.post("/generate",headers=header(bad)))
        assert [item.status_code for item in responses]==[200,409]
        assert coordinator.snapshot()["active_generations"]==0
    asyncio.run(run())
    assert request(application()).status_code==200


def test_live_generation_lease_prevents_switch_after_comparison(live):
    manager,coordinator=live
    async def run():
        dependency=identity.generation_identity_dependency(next(iter(header(identity.capture_model_identity(manager)).values())))
        await anext(dependency)
        generation=status.start_generation("fixture")
        try:
            with pytest.raises(lifecycle.ModelStateBusyError):
                with coordinator.mutation("component switch"):pass
        finally:
            status.complete_generation({},generation_id=generation)
            await dependency.aclose()
    asyncio.run(run())
    assert coordinator.snapshot()["active_generations"]==0


def test_mutating_or_degraded_profile_has_no_usable_snapshot(live):
    manager,coordinator=live
    with coordinator.mutation("fixture load"):
        assert identity.capture_model_identity(manager) is None
        assert request(application()).status_code==409
    manager.component_health="degraded"
    assert identity.capture_model_identity(manager) is None


def test_load_commits_revisions_before_releasing_mutation_gate(live,monkeypatch):
    from core.pipeline import DiffusionPipelineManager
    from core.extensions import lora_manager
    coordinator=live[1]
    manager=DiffusionPipelineManager.__new__(DiffusionPipelineManager)
    manager.current_model_info={"type":"anima","source":"before"}
    manager.model_revision=3;manager.component_revision=7;manager.component_health="ready"
    entered=threading.Event();release=threading.Event();observed=[];errors=[]
    class CheckedLock:
        def __enter__(self):return self
        def __exit__(self,*args):
            observed.append((manager.model_revision,manager.component_revision,coordinator.snapshot()["mutation"]))
    manager._load_model_lock=CheckedLock()
    def load(*args,**kwargs):
        manager.current_model_info={"type":"anima","source":"after"}
        entered.set();assert release.wait(5)
        return "loaded"
    manager._load_model_locked=load
    monkeypatch.setattr(lora_manager,"lora_manager",SimpleNamespace(register_model_sibling_loras=lambda source:None))
    def run():
        try:assert manager.load_model("safetensors","after")=="loaded"
        except BaseException as exc:errors.append(exc)
    thread=threading.Thread(target=run);thread.start()
    try:
        assert entered.wait(5)
        assert identity.capture_model_identity(manager) is None
        with pytest.raises(lifecycle.ModelStateBusyError):coordinator.begin_generation()
    finally:release.set();thread.join(5)
    assert not thread.is_alive() and not errors
    assert observed==[(4,8,"model load")]
    assert identity.capture_model_identity(manager)["model_revision"]==4


def test_noop_and_failed_load_preserve_existing_revision_policy(live,monkeypatch):
    from core.pipeline import DiffusionPipelineManager
    from core.extensions import lora_manager
    monkeypatch.setattr(lora_manager,"lora_manager",SimpleNamespace(register_model_sibling_loras=lambda source:None))
    manager=DiffusionPipelineManager.__new__(DiffusionPipelineManager)
    manager.current_model_info={"type":"anima","source":"fixture"}
    manager.model_revision=3;manager.component_revision=7;manager.component_health="ready"
    manager._load_model_lock=threading.Lock()
    manager._load_model_locked=lambda *a,**k:None
    manager.load_model("safetensors","fixture")
    assert (manager.model_revision,manager.component_revision)==(3,7)
    def fail(*a,**k):manager.current_model_info=None;raise ValueError("fixture failure")
    manager._load_model_locked=fail
    with pytest.raises(ValueError):manager.load_model("safetensors","fixture")
    assert manager.component_health=="unloaded" and live[1].snapshot()["mutation"] is None


def test_public_route_dependency_and_documented_paths_match(live):
    from pathlib import Path
    from api import routes,schema_routes
    from api.param_defaults import GENERATION_TRANSPORT_DEFAULTS
    root=Path(__file__).resolve().parents[2]
    document=yaml.safe_load((root/"openapi.yaml").read_text(encoding="utf-8"))
    declared=[];actual=[]
    for path,item in document["paths"].items():
        if any(value.get("$ref","").endswith("/ExpectedGenerationModel") for value in item.get("post",{}).get("parameters",[])):declared.append(path)
    for route in routes.router.routes:
        if any(dep.call is identity.generation_identity_dependency for dep in route.dependant.dependencies):actual.append(route.path)
    assert set(declared)==set(actual) and len(actual)==13
    assert asyncio.run(schema_routes.get_generation_defaults())["request_identity"]==GENERATION_TRANSPORT_DEFAULTS


def test_current_model_publishes_the_same_admission_identity(live,monkeypatch):
    from api import routes
    manager,_=live
    monkeypatch.setattr(routes,"pipeline_manager",manager)
    monkeypatch.setattr(routes,"loaded_video_codec_contract",lambda *a,**k:None)
    result=asyncio.run(routes.get_current_model())
    assert result["loaded"]
    assert identity.GenerationModelIdentity.model_validate(result["model_info"]["generation_identity"]).model_dump()==identity.capture_model_identity(manager)


def test_model_info_enrichment_does_not_publish_a_mixed_identity(live,monkeypatch):
    from api import routes
    manager,_=live
    monkeypatch.setattr(routes,"pipeline_manager",manager)
    def changed(*a,**k):manager.component_revision+=1;return None
    monkeypatch.setattr(routes,"loaded_video_codec_contract",changed)
    assert asyncio.run(routes.get_current_model())["model_info"]["generation_identity"] is None



def test_deeply_nested_header_is_400_without_allocating_a_generation(live):
    raw = quote("[" * 1100 + "0" + "]" * 1100, safe="")
    assert len(raw) <= 8192
    app = application()
    next_id = status._next_id
    response = request(app, {"X-SushiUI-Expected-Model": raw})
    assert response.status_code == 400
    assert response.json()["code"] == "generation_identity_invalid"
    assert status._next_id == next_id
    assert live[1].snapshot()["active_generations"] == 0
    assert request(app, header(identity.capture_model_identity(live[0]))).status_code == 200
