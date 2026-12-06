"""Trainer status documents in the run history DB."""

import json
import os
import sys
import time
from contextlib import contextmanager

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.training import concept_supplement, status_store, training_control_rpc
from database.models import TrainingStatusDoc


@pytest.fixture
def history_db(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'training_run.db'}")
    TrainingStatusDoc.__table__.create(bind=engine)
    factory = sessionmaker(bind=engine)

    @contextmanager
    def session(run_id):
        db = factory()
        try:
            yield db
        finally:
            db.close()
    monkeypatch.setattr(status_store, "history_session", session)


def test_docs_merge_by_default_and_stay_per_run(history_db):
    status_store.write_doc(1, "k", {"a": 1})
    assert status_store.write_doc(1, "k", {"b": 2}) == {"a": 1, "b": 2}
    status_store.write_doc(1, "k", {"c": 3}, merge=False)
    assert status_store.read_doc(1, "k") == {"c": 3}
    assert status_store.read_doc(2, "k") is None


def test_publisher_coalesces_to_the_latest_document(history_db):
    publisher = status_store.Publisher(1, interval=60)
    for step in range(5):
        publisher.publish("t", {"step": step})
    publisher.publish("t", {"step": 9}, urgent=True)
    deadline = time.time() + 5
    while status_store.read_doc(1, "t") is None and time.time() < deadline:
        time.sleep(0.02)
    assert status_store.read_doc(1, "t") == {"step": 9}


def test_stream_position_moves_from_the_file_into_the_db(tmp_path, history_db):
    concept_supplement.store_dir(tmp_path).mkdir(parents=True)
    (concept_supplement.store_dir(tmp_path) / "stream.json").write_text(
        json.dumps({"consumed": 5, "epoch_start": 2}), encoding="utf-8")
    assert concept_supplement.read_stream(tmp_path, 1)["consumed"] == 5
    concept_supplement.write_stream(tmp_path, 1, consumed=7)
    assert concept_supplement.read_stream(tmp_path, 1) == {"consumed": 7, "epoch_start": 2}


def test_timestep_status_reads_the_db_then_an_older_trainer_file(tmp_path, history_db):
    training_control_rpc.write_timestep_status(tmp_path, {"distribution": "file"})
    assert training_control_rpc.read_timestep_status(tmp_path, 1) == {"distribution": "file"}
    status_store.write_doc(1, training_control_rpc.TIMESTEP_STATUS_DOC, {"distribution": "db"})
    assert training_control_rpc.read_timestep_status(tmp_path, 1) == {"distribution": "db"}
