"""Shared test isolation."""

import os
import sys
from contextlib import contextmanager

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def isolated_status_store(tmp_path_factory, monkeypatch):
    """Trainer status documents go to a per-test DB, written at once; never to the real training DB."""
    from core.training import status_store
    state = {}

    def factory():
        if "factory" not in state:
            from sqlalchemy import create_engine
            from sqlalchemy.orm import sessionmaker
            from database.models import TrainingStatusDoc
            engine = create_engine(f"sqlite:///{tmp_path_factory.mktemp('status') / 'history.db'}")
            TrainingStatusDoc.__table__.create(bind=engine)
            state["factory"] = sessionmaker(bind=engine)
        return state["factory"]

    @contextmanager
    def history_session(run_id):
        db = factory()()
        try:
            yield db
        finally:
            db.close()

    class SyncPublisher:
        def __init__(self, run_id):
            self.run_id = run_id

        def publish(self, key, doc, *, urgent=False):
            if self.run_id is not None:
                status_store.write_doc(self.run_id, key, doc, merge=False)

    monkeypatch.setattr(status_store, "history_session", history_session)
    monkeypatch.setattr(status_store, "publisher", SyncPublisher)
