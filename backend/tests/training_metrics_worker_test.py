"""Synthetic owned-session/off-loop API contracts; no model or CUDA work."""
import asyncio
from contextlib import suppress
from datetime import datetime
import json
from pathlib import Path
import threading

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from api.routes import get_training_metrics_db
import api.training_metrics_service as service
import api.training_metrics_reader as reader
from database.models import TrainingBase, TrainingMetrics, TrainingRun
import database.training_detail_store as details


def seed_metrics(root, kind="legacy"):
    root.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{root / 'catalog.db'}")
    TrainingBase.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    v2 = kind in {"v2", "missing", "empty_detail"}
    run = TrainingRun(run_id="synthetic", run_name="synthetic", training_method="lora",
        base_model_path="synthetic", output_dir=str(root / "run"), current_step=12, total_steps=20,
        detail_store=details.RUN_DB_V2 if v2 else None, detail_state="ready" if v2 else None,
        detail_schema_version=2 if v2 else None, detail_db_name="training_run.db" if v2 else None,
        resumed_from_step=5, last_resumed_at=datetime(2026, 1, 2))
    db.add(run)
    db.flush()
    if kind != "empty":
        db.add(TrainingMetrics(run_id=run.id, step=1, loss=.1, epoch=0, timestamp=datetime(2026, 1, 1)))
    db.commit()
    if v2 and kind != "missing":
        details.initialize_run_detail_database(run)
    target = details.open_run_detail_session(run) if kind == "v2" else db
    if kind in {"legacy", "v2"}:
        for step, resume, epoch in [(4, 0, 0), (7, 0, 1), (5, 1, 0), (6, 1, 0), (9, 1, 1)]:
            target.add(TrainingMetrics(run_id=run.id, step=step, resume_seq=resume, epoch=epoch,
                timestamp=datetime(2026, 1, 2, 0, 0, step), loss=step / 10,
                grad_norm_unet=0 if step == 4 else None, param_update_norm_te1=.02 if step == 9 else None,
                extra_metrics={"lr_unregistered": .001, "custom_zero": False, "bad": "ignored"}))
        target.commit()
    if target is not db:
        target.close()
    run_id = run.id
    db.rollback()
    return db, run_id, engine


@pytest.fixture
def store(tmp_path):
    db, run_id, engine = seed_metrics(tmp_path)
    yield db, run_id, engine
    db.close()
    engine.dispose()


@pytest.mark.parametrize("kind", ["legacy", "v2", "missing", "empty_detail", "empty"])
def test_old_complete_response_golden(tmp_path, kind):
    db, run_id, engine = seed_metrics(tmp_path, kind)
    try:
        actual = asyncio.run(get_training_metrics_db(run_id, 10, db))
        expected = json.loads((Path(__file__).parent / "fixtures/metrics_payload_golden.json").read_text(encoding="utf-8"))
        assert actual == expected["payloads"][kind]
    finally:
        db.close()
        engine.dispose()


def track_sessions(monkeypatch):
    events = []
    class TrackingSession(Session):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            events.append(("open", self, threading.get_ident()))
        def close(self):
            try:
                super().close()
            finally:
                events.append(("close", self, threading.get_ident()))
    monkeypatch.setattr(service, "Session", TrackingSession)
    return events


def test_worker_never_queries_request_session_and_closes_its_own(store, monkeypatch):
    db, run_id, engine = store
    events = track_sessions(monkeypatch)
    monkeypatch.setattr(db, "query", lambda *_: (_ for _ in ()).throw(AssertionError("request Session crossed worker boundary")))
    result = asyncio.run(get_training_metrics_db(run_id, 10, db))
    assert result["loss"] and len(events) == 2
    assert events[0][1] is events[1][1] and events[0][1] is not db
    assert events[0][2] == events[1][2] != threading.get_ident()
    assert engine.pool.checkedout() == 0


def test_missing_run_404_still_closes_worker_session(store, monkeypatch):
    events = track_sessions(monkeypatch)
    with pytest.raises(HTTPException) as raised:
        asyncio.run(get_training_metrics_db(9999, 10, store[0]))
    assert raised.value.status_code == 404 and raised.value.detail == "Training run not found"
    assert [kind for kind, *_ in events] == ["open", "close"]


def test_reader_failure_closes_detail_and_catalog_and_keeps_500_contract(tmp_path, monkeypatch):
    db, run_id, engine = seed_metrics(tmp_path, "v2")
    events = track_sessions(monkeypatch)
    closed = []
    original = details.open_run_detail_session
    def detail(*args):
        session = original(*args)
        close = session.close
        def finish():
            closed.append(threading.get_ident())
            close()
        session.close = finish
        return session
    monkeypatch.setattr(details, "open_run_detail_session", detail)
    monkeypatch.setattr(reader, "read_metric_series", lambda *_: (_ for _ in ()).throw(RuntimeError("synthetic read failure")))
    try:
        with pytest.raises(HTTPException) as raised:
            asyncio.run(get_training_metrics_db(run_id, 10, db))
        assert raised.value.status_code == 500
        assert raised.value.detail == "Failed to read metrics from DB: synthetic read failure"
        assert len(events) == 2 and closed == [events[0][2]]
    finally:
        db.close()
        engine.dispose()


def test_cancellation_cannot_close_a_session_used_by_worker(store, monkeypatch):
    started, release, closed = threading.Event(), threading.Event(), threading.Event()
    events = track_sessions(monkeypatch)
    tracked = service.Session
    class SignallingSession(tracked):
        def close(self):
            super().close()
            closed.set()
    monkeypatch.setattr(service, "Session", SignallingSession)
    original = service.read_metrics_payload
    def blocking(db, *args):
        started.set()
        assert release.wait(5)
        return original(db, *args)
    monkeypatch.setattr(service, "read_metrics_payload", blocking)
    async def scenario():
        task = asyncio.create_task(get_training_metrics_db(store[1], 10, store[0]))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        release.set()
        with suppress(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(closed.wait, 5)
    asyncio.run(scenario())
    assert len(events) == 2 and events[0][1] is events[1][1] and events[0][1] is not store[0]
    assert store[2].pool.checkedout() == 0


def test_parallel_calls_have_distinct_owned_sessions(store, monkeypatch):
    events = track_sessions(monkeypatch)
    barrier = threading.Barrier(2)
    original = service.read_metrics_payload
    def blocking(*args):
        barrier.wait(timeout=5)
        return original(*args)
    monkeypatch.setattr(service, "read_metrics_payload", blocking)
    async def scenario():
        return await asyncio.gather(*(get_training_metrics_db(store[1], 10, store[0]) for _ in range(2)))
    left, right = asyncio.run(scenario())
    assert left == right
    opened = [row[1] for row in events if row[0] == "open"]
    assert len(opened) == len({id(session) for session in opened}) == 2
    assert len([row for row in events if row[0] == "close"]) == 2
    assert store[2].pool.checkedout() == 0
