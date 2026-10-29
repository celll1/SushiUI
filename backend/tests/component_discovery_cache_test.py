"""Metadata-only discovery, cancellation and fresh-switch contracts."""
import asyncio
import inspect
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from sqlalchemy import create_engine
from sqlalchemy.orm import Session as OrmSession

from api.component_discovery_cache import DiscoveryCache
from api import routes
from api.param_defaults import COMPONENT_DISCOVERY_DEFAULTS
from core.models.components import component_catalog, component_switcher
from database.models import GalleryBase, UserSettings


def test_snapshot_copies_ttl_and_bounded_keys():
    now=[0];calls=[]
    cache=DiscoveryCache(ttl_seconds=1,max_entries=2,clock=lambda:now[0])
    def build():calls.append(1);return {"items":[]}
    async def scenario():
        value=await cache.get("one",build);value["items"].append("changed")
        assert await cache.get("one",build)=={"items":[]}
        assert len(calls)==1
        now[0]=2;await cache.get("one",build);assert len(calls)==2
        for key in ["two","three","four"]:await cache.get(key,build)
        assert len(cache._states)<=2
    asyncio.run(scenario())


def test_cancelled_reader_does_not_cancel_shared_work():
    entered=threading.Event();release=threading.Event();calls=[]
    cache=DiscoveryCache(ttl_seconds=1,max_entries=2)
    def build():
        calls.append(1);entered.set();assert release.wait(5);return {"items":[1]}
    async def scenario():
        first=asyncio.create_task(cache.get("key",build))
        assert await asyncio.to_thread(entered.wait,5)
        second=asyncio.create_task(cache.get("key",build));await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):await first
        release.set();assert await second=={"items":[1]}
        assert len(calls)==1
    asyncio.run(scenario())


def test_forced_scan_supersedes_older_inflight_and_coalesces_forced_readers():
    entered=threading.Event();release=threading.Event();calls=[]
    cache=DiscoveryCache(ttl_seconds=1,max_entries=2)
    def old():entered.set();assert release.wait(5);return {"version":"old"}
    def fresh():calls.append(1);return {"version":"new"}
    async def scenario():
        first=asyncio.create_task(cache.get("key",old))
        assert await asyncio.to_thread(entered.wait,5)
        forced=await asyncio.gather(cache.get("key",fresh,force=True),cache.get("key",fresh,force=True))
        assert forced==[{"version":"new"}]*2 and len(calls)==1
        release.set();assert await first=={"version":"old"}
        assert await cache.get("key",old)=={"version":"new"}
    asyncio.run(scenario())


def test_discovery_failure_is_not_cached_and_force_failure_retires_old_value():
    cache=DiscoveryCache(ttl_seconds=1,max_entries=2)
    def fail():raise OSError("synthetic scan failure")
    async def scenario():
        assert await cache.get("key",lambda:1)==1
        with pytest.raises(OSError):await cache.get("key",fail,force=True)
        assert await cache.get("key",lambda:2)==2
    asyncio.run(scenario())


@pytest.fixture
def env(tmp_path,monkeypatch):
    root=tmp_path/"models";root.mkdir()
    engine=create_engine("sqlite:///"+str(tmp_path/"gallery.sqlite"),connect_args={"check_same_thread":False})
    GalleryBase.metadata.create_all(engine)
    db=OrmSession(bind=engine);db.add(UserSettings(model_dirs=[],training_dir=None));db.commit()
    manager=SimpleNamespace(current_model_info={"type":"sdxl","source":str(root/"model")},
        model_revision=4,component_revision=7,component_health="ready",txt2img_pipeline=None,
        vision_encoder=None,_vision_encoder_path=None)
    monkeypatch.setattr(routes,"pipeline_manager",manager)
    monkeypatch.setattr(routes,"settings",SimpleNamespace(models_dir=str(root),root_dir=str(tmp_path)))
    now=[0]
    cache=DiscoveryCache(ttl_seconds=1,max_entries=4,clock=lambda:now[0])
    monkeypatch.setattr(routes,"_component_discovery_cache",cache)
    yield SimpleNamespace(root=root,engine=engine,db=db,manager=manager,clock=now,cache=cache)
    db.close();engine.dispose()


def test_route_discovery_reuses_scans_and_sees_nested_replacements_force_and_config(env,monkeypatch):
    nested=env.root/"nested";nested.mkdir();source=nested/"component";source.write_text("one")
    calls=[]
    def build(db,*,force_rescan=False):
        assert db is not env.db
        assert db.query(UserSettings.model_dirs).first().model_dirs==[]
        calls.append(force_rescan)
        return {"text_encoder":[{"payload":source.read_text()}]}
    monkeypatch.setattr(routes,"_build_component_catalog",build)
    async def scenario():
        assert (await routes._current_component_catalog(env.db))["text_encoder"][0]["payload"]=="one"
        await routes._current_component_catalog(env.db);assert calls==[False]
        source.write_text("two")
        assert (await routes._current_component_catalog(env.db,force_rescan=True))["text_encoder"][0]["payload"]=="two"
        source.write_text("three");env.clock[0]=2
        assert (await routes._current_component_catalog(env.db))["text_encoder"][0]["payload"]=="three"
        source.unlink();env.clock[0]=4
        with pytest.raises(FileNotFoundError):await routes._current_component_catalog(env.db)
        source.write_text("restored")
        await routes._current_component_catalog(env.db)
        record=env.db.query(UserSettings).first();record.training_dir=str(nested);env.db.commit()
        await routes._current_component_catalog(env.db)
        assert len(calls)==6
    asyncio.run(scenario())


def test_request_session_can_close_while_cancelled_scan_owns_its_session(env,monkeypatch):
    entered=threading.Event();release=threading.Event();closed=[];seen=[]
    class TrackingSession(OrmSession):
        def close(self):closed.append(self);super().close()
    def build(db,*,force_rescan=False):
        seen.append(db);entered.set();assert release.wait(5)
        return {"count":db.query(UserSettings).count()}
    monkeypatch.setattr(routes,"Session",TrackingSession)
    monkeypatch.setattr(routes,"_build_component_catalog",build)
    async def scenario():
        first=asyncio.create_task(routes._current_component_catalog(env.db))
        assert await asyncio.to_thread(entered.wait,5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):await first
        env.db.close()
        with OrmSession(bind=env.engine) as second:
            waiting=asyncio.create_task(routes._current_component_catalog(second));await asyncio.sleep(0)
            release.set();assert await waiting=={"count":1}
        assert len(seen)==1 and seen[0] in closed
    asyncio.run(scenario())


def test_revision_change_during_discovery_returns_conflict(env,monkeypatch):
    def build(db,*,force_rescan=False):env.manager.component_revision+=1;return {}
    monkeypatch.setattr(routes,"_build_component_catalog",build)
    with pytest.raises(routes.HTTPException) as failure:
        asyncio.run(routes._current_component_catalog(env.db))
    assert failure.value.status_code==409


def test_switch_never_uses_completed_catalog_and_refreshes_after_switch(env,monkeypatch):
    calls=[]
    candidate={"candidate_id":"vision_encoder:fixture","slot":"vision_encoder","_path":"fixture"}
    def build(db,*,force_rescan=False):calls.append(force_rescan);return {"vision_encoder":[candidate]}
    monkeypatch.setattr(routes,"_build_component_catalog",build)
    def switch(manager,slot,value,model_revision,component_revision,**kwargs):
        assert (model_revision,component_revision)==(4,7)
        manager.component_revision+=1
        return {"state":"succeeded"}
    monkeypatch.setattr(component_switcher,"switch_component",switch)
    monkeypatch.setattr(component_switcher,"current_operation",lambda:None)
    async def scenario():
        await routes._current_component_catalog(env.db)
        result=await routes.switch_current_model_component(routes.ComponentSwitchRequest(
            slot="vision_encoder",candidate_id=candidate["candidate_id"],expected_model_revision=4,
            expected_component_revision=7),env.db)
        assert result["success"] is True and result["components"]["component_revision"]==8
        assert calls==[False,True,True]
    asyncio.run(scenario())


def test_live_residency_is_not_frozen_in_catalog_snapshot(env,monkeypatch):
    calls=[]
    def build(db,*,force_rescan=False):calls.append(1);return {}
    monkeypatch.setattr(routes,"_build_component_catalog",build)
    env.manager._vision_encoder_path=str(env.root/"vision")
    env.manager.vision_encoder=object()
    async def scenario():
        first=await routes.get_current_model_components(env.db)
        env.manager.vision_encoder=None
        second=await routes.get_current_model_components(env.db)
        slot=lambda response:next(row for row in response["slots"] if row["slot"]=="vision_encoder")
        assert slot(first)["current"]["residency"]=="resident"
        assert slot(second)["current"]["residency"]=="configured"
        assert len(calls)==1
    asyncio.run(scenario())


def test_candidate_serialization_and_unknown_size_are_evaluated_once(monkeypatch):
    calls=[]
    monkeypatch.setattr(component_catalog,"_path_size",lambda path:(calls.append(path),None)[1])
    value=component_catalog._candidate("vae","sdxl","id","fixture",origin="selected_external",
        compatibility="unknown",compatibility_reason="fixture",switchable=False,switch_reason="fixture",path="fixture")
    assert calls==["fixture"]
    public=component_catalog.public_candidates({"vae":[value]},"vae")
    assert all(not key.startswith("_") for key in public[0])


def test_force_rescan_api_default_matches_openapi():
    spec=yaml.safe_load((Path(__file__).resolve().parents[2]/"openapi.yaml").read_text(encoding="utf-8"))
    for function,path in [(routes.get_models,"/models"),
                          (routes.get_current_model_components,"/models/current/components"),
                          (routes.list_current_model_component_candidates,"/models/current/components/candidates")]:
        assert inspect.signature(function).parameters["force_rescan"].default is COMPONENT_DISCOVERY_DEFAULTS["force_rescan"]
        schema=next(p["schema"] for p in spec["paths"][path]["get"]["parameters"] if p["name"]=="force_rescan")
        assert schema["default"] is False


def test_base_model_cache_invalidates_for_root_changes_and_separate_engines(env,monkeypatch):
    from core.model_loader import ModelLoader
    import core.models.component_registry as registry
    monkeypatch.setattr(routes,"_models_cache",None)
    monkeypatch.setattr(routes,"_expand_minimax_h3_tree",lambda *args:[])
    monkeypatch.setattr(routes,"_expand_qwen_image_21_tree",lambda *args:[])
    monkeypatch.setattr(ModelLoader,"detect_model_type",lambda path:"sdxl")
    monkeypatch.setattr(registry,"get_or_scan",lambda *args:{})
    import os
    stamp = env.root.stat()
    assert routes.get_models(env.db)["models"]==[]
    (env.root/"added.safetensors").write_bytes(b"synthetic")
    os.utime(env.root, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000))
    assert len(routes.get_models(env.db)["models"])==1
    (env.root/"added.safetensors").unlink()
    os.utime(env.root, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000))
    assert routes.get_models(env.db)["models"]==[]


def test_revision_context_survives_async_response_formatting(env,monkeypatch):
    monkeypatch.setattr(routes,"_build_component_catalog",lambda db,**kwargs:{})
    async def scenario():
        catalog=await routes._current_component_catalog(env.db)
        def changed(*args,**kwargs):env.manager.model_revision+=1;return {}
        monkeypatch.setattr(component_catalog,"build_response",changed)
        with pytest.raises(routes.HTTPException) as failure:await routes._format_component_response(catalog)
        assert failure.value.status_code==409
        def must_not_run(*args,**kwargs):raise AssertionError("Stale catalog must be rejected before formatting")
        monkeypatch.setattr(component_catalog,"build_response",must_not_run)
        with pytest.raises(routes.HTTPException) as failure:await routes._format_component_response(catalog)
        assert failure.value.status_code==409
    asyncio.run(scenario())


def test_configured_model_root_change_invalidates_without_waiting_for_ttl(env,monkeypatch):
    calls=[]
    def build(db,**kwargs):
        value=db.query(UserSettings.model_dirs).first().model_dirs
        calls.append(value);return {"roots":value}
    monkeypatch.setattr(routes,"_build_component_catalog",build)
    alternate=env.root.parent/"alternate";alternate.mkdir()
    async def scenario():
        assert (await routes._current_component_catalog(env.db))["roots"]==[]
        record=env.db.query(UserSettings).first();record.model_dirs=[str(alternate)];env.db.commit()
        assert (await routes._current_component_catalog(env.db))["roots"]==[str(alternate)]
        assert len(calls)==2
    asyncio.run(scenario())


def test_models_cache_does_not_reuse_another_database_context(env,monkeypatch):
    monkeypatch.setattr(routes,"_models_cache",None)
    first=routes.get_models(env.db)
    other=create_engine("sqlite:///"+str(env.root.parent/"other.sqlite"))
    GalleryBase.metadata.create_all(other)
    try:
        with OrmSession(other) as db:
            db.add(UserSettings(model_dirs=[]));db.commit()
            second=routes.get_models(db)
            assert second==first and second is not first
    finally:other.dispose()



def test_models_cache_expires_even_when_directory_stamps_collide(env, monkeypatch):
    import time
    from core.model_loader import ModelLoader
    import core.models.component_registry as registry
    from api.param_defaults import COMPONENT_DISCOVERY_CACHE
    monkeypatch.setattr(routes, "_models_cache", None)
    monkeypatch.setattr(routes, "directory_stamps", lambda roots: ("unchanged stamp",))
    monkeypatch.setattr(routes, "_expand_minimax_h3_tree", lambda *args: [])
    monkeypatch.setattr(routes, "_expand_qwen_image_21_tree", lambda *args: [])
    monkeypatch.setattr(ModelLoader, "detect_model_type", lambda path: "sdxl")
    monkeypatch.setattr(registry, "get_or_scan", lambda *args: {})
    monkeypatch.setattr(time, "monotonic", lambda: env.clock[0])
    assert routes.get_models(env.db)["models"] == []
    source = env.root / "added.safetensors"
    source.write_bytes(b"synthetic")
    assert routes.get_models(env.db)["models"] == []
    env.clock[0] += COMPONENT_DISCOVERY_CACHE["ttl_seconds"]
    assert len(routes.get_models(env.db)["models"]) == 1
    source.unlink()
    env.clock[0] += COMPONENT_DISCOVERY_CACHE["ttl_seconds"]
    assert routes.get_models(env.db)["models"] == []
    source.write_bytes(b"synthetic")
    assert len(routes.get_models(env.db, force_rescan=True)["models"]) == 1
