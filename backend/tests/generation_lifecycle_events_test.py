"""Lifecycle events and per-generation identity on the progress channel."""
import asyncio
import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
import yaml
from fastapi import Depends, FastAPI

from api import generation_status as status
from api import websocket as ws
from api.error_handlers import register_error_handlers
from core import model_state_coordinator as lifecycle

HEADER = "X-SushiUI-Client-Request-Id"
SERVER = "5" * 32


class Abort(BaseException):
    pass


@pytest.fixture
def channel(monkeypatch):
    from core import pipeline
    from api import generation_identity as identity
    coordinator = lifecycle.ModelStateCoordinator()
    monkeypatch.setattr(lifecycle, "model_state_coordinator", coordinator)
    monkeypatch.setattr(identity, "model_state_coordinator", coordinator)
    monkeypatch.setattr(identity, "SERVER_ID", SERVER)
    monkeypatch.setattr(pipeline, "pipeline_manager", SimpleNamespace(
        current_model_info={"type": "anima", "source": "fixture"}, model_revision=1, component_revision=1,
        component_health="ready", consume_load_warnings=lambda: []))
    manager = ws.ConnectionManager()
    manager._notify_sender = lambda: None
    monkeypatch.setattr(ws, "manager", manager)
    manager.coordinator = coordinator
    return manager


def drain(manager):
    out = []
    while not manager.message_queue.empty():
        out.append(manager.message_queue.get_nowait())
    return out


def application(manager, *, fail=False, abort=False, before=None, generation_type="txt2img"):
    app = FastAPI()
    register_error_handlers(app)
    executor = ThreadPoolExecutor(max_workers=2)

    @app.post("/generate", dependencies=[Depends(status.client_request_dependency)])
    async def generate():
        gen_id = status.start_generation(generation_type)
        try:
            if before:
                await before()

            def in_context():
                manager.send_progress_sync(1, 2, "Step 1/2")
                status.update_progress(1, 2, "Step 1/2")

            ctx = contextvars.copy_context()
            await asyncio.get_running_loop().run_in_executor(executor, lambda: ctx.run(in_context))
            hop = threading.Thread(target=lambda: manager.send_progress_sync(2, 2, "Step 2/2", generation_id=gen_id))
            hop.start()
            hop.join()
            if fail:
                raise RuntimeError("fixture failure")
            if abort:
                raise Abort()
            status.complete_generation({"image_id": 7, "filename": "out.png", "seed": 11, "groups": []},
                                       generation_id=gen_id)
            return {"success": True}
        except RuntimeError as exc:
            status.fail_generation(str(exc), generation_id=gen_id)
            return {"success": False}

    return app


async def post(client, headers=None):
    return await client.post("/generate", headers=headers)


def run(app, *header_sets):
    async def call():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await asyncio.gather(*(post(client, headers) for headers in header_sets))
    return asyncio.run(call())


def test_events_and_progress_carry_the_request_identity_across_thread_hops(channel):
    (response,) = run(application(channel), {HEADER: "tab-item-1"})
    assert response.status_code == 200
    started, step1, step2, completed = drain(channel)
    gen_id = started["generation_id"]
    identity = {"server_id": SERVER, "generation_id": gen_id, "generation_type": "txt2img",
                "client_request_id": "tab-item-1"}
    assert started["type"] == "generation_started" and started.items() >= identity.items()
    assert step1["type"] == "progress" and step1.items() >= identity.items()
    assert step2["type"] == "progress" and step2.items() >= identity.items()
    assert completed == {"type": "generation_completed", **identity, "media_kind": "image",
                         "result": {"image_id": 7, "filename": "out.png", "seed": 11}, "warnings": []}
    snapshot = status.get_snapshot()
    assert snapshot["client_request_id"] == "tab-item-1" and snapshot["active_generations"] == []
    assert snapshot["server_id"] == SERVER


def test_request_without_header_is_null_and_failure_is_broadcast(channel):
    (response,) = run(application(channel, fail=True, generation_type="txt2aud"), None)
    assert response.status_code == 200
    started, step1, step2, failed = drain(channel)
    assert started["client_request_id"] is None and step1["client_request_id"] is None
    assert step2["generation_type"] == "txt2aud"
    assert failed == {"type": "generation_failed", "server_id": SERVER, "generation_id": started["generation_id"],
                      "generation_type": "txt2aud", "client_request_id": None, "error": "fixture failure"}


def test_overlapping_requests_never_share_identity(channel):
    arrived = 0
    ready = asyncio.Event()

    async def barrier():
        nonlocal arrived
        arrived += 1
        if arrived == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), 5)
        assert sorted(item["client_request_id"] for item in status.get_snapshot()["active_generations"]) == ["a", "b"]

    responses = run(application(channel, before=barrier), {HEADER: "a"}, {HEADER: "b"})
    assert [item.status_code for item in responses] == [200, 200]
    by_id = {}
    for message in drain(channel):
        by_id.setdefault(message["generation_id"], set()).add(message["client_request_id"])
    assert sorted(map(sorted, by_id.values())) == [["a"], ["b"]]


def test_progress_outside_a_generation_context_is_not_guessed(channel):
    def body():
        gen_id = status.start_generation("txt2img")
        try:
            thread = threading.Thread(target=lambda: channel.send_progress_sync(1, 3, "scan"))
            thread.start()
            thread.join()
        finally:
            status.complete_generation(None, generation_id=gen_id)

    # start_generation binds the id to the calling context; keep it out of later tests.
    contextvars.copy_context().run(body)
    assert status.context_generation_id() is None
    messages = drain(channel)
    progress = next(item for item in messages if item["type"] == "progress")
    assert {"generation_id", "generation_type", "client_request_id"}.isdisjoint(progress)
    assert messages[-1]["type"] == "generation_completed" and messages[-1]["result"] == {}


def test_base_exception_after_start_ends_the_generation_exactly_once(channel):
    with pytest.raises(Abort):
        run(application(channel, abort=True), {HEADER: "aborted"})
    messages = drain(channel)
    ends = [item for item in messages if item["type"] in ("generation_completed", "generation_failed")]
    assert [(item["type"], item["client_request_id"]) for item in ends] == [("generation_failed", "aborted")]
    assert ends[0]["error"] == "Generation ended without a result (Abort)"
    assert status.get_snapshot()["active_generations"] == []
    assert channel.coordinator.snapshot()["active_generations"] == 0


def test_malformed_header_is_rejected_before_a_generation_starts(channel):
    next_id = status._next_id
    responses = run(application(channel), {HEADER: "x" * 129}, {HEADER: "has space"})
    assert [item.status_code for item in responses] == [422, 422]
    assert status._next_id == next_id and drain(channel) == []


def test_every_generation_route_and_its_openapi_entry_accept_the_header():
    from pathlib import Path
    from api import iris_downstream_routes, routes
    from api.generation_identity import generation_identity_dependency
    root = Path(__file__).resolve().parents[2]
    document = yaml.safe_load((root / "openapi.yaml").read_text(encoding="utf-8"))
    declared = {path for path, item in document["paths"].items()
                if any(value.get("$ref", "").endswith("/GenerationClientRequestId")
                       for value in item.get("post", {}).get("parameters", []))}
    actual, identity_routes = set(), set()
    for route in [*routes.router.routes, *iris_downstream_routes.router.routes]:
        calls = {dep.call for dep in getattr(route, "dependant", SimpleNamespace(dependencies=[])).dependencies}
        if status.client_request_dependency in calls:
            actual.add(route.path)
        if generation_identity_dependency in calls:
            identity_routes.add(route.path)
    assert identity_routes < actual
    assert actual == identity_routes | {"/generate/upscale", "/generate/iris-downstream"}
    assert declared == actual
