"""Trainer state the API reads, kept in the run's history DB instead of files.

The history DB (the per-run training_run.db, or the central DB for older runs) runs in
WAL mode with a busy timeout, so the trainer can write while the API reads. Files the
trainer replaced while the API polled them made Windows refuse the replace.

Each document is one JSON value per (run_id, key). ``write_doc`` is synchronous for
state a resume depends on; ``Publisher`` coalesces frequently refreshed documents on a
background thread so training never waits on the DB and disk writes stay bounded.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Optional


@contextmanager
def history_session(run_id: int):
    """The run's history DB session."""
    from database import TrainingSessionLocal
    from database.training_detail_store import open_training_history_session
    catalog = TrainingSessionLocal()
    history, owned = None, False
    try:
        history, owned, _ = open_training_history_session(catalog, int(run_id))
        yield history
    finally:
        if owned and history is not None:
            history.close()
        catalog.close()


def _upsert(db, run_id: int, key: str, doc: Dict[str, Any], now: float) -> None:
    from database.models import TrainingStatusDoc
    row = db.get(TrainingStatusDoc, (int(run_id), key)) or TrainingStatusDoc(run_id=int(run_id), key=key)
    row.doc = doc
    row.updated_at = now
    db.add(row)


def write_doc(run_id: int, key: str, fields: Dict[str, Any], *, merge: bool = True) -> Dict[str, Any]:
    """Store ``fields`` as the document (merged into the stored one by default); returns it."""
    from database.models import TrainingStatusDoc
    with history_session(run_id) as db:
        row = db.get(TrainingStatusDoc, (int(run_id), key))
        doc = {**(row.doc if row is not None and merge else {}), **fields}
        _upsert(db, run_id, key, doc, time.time())
        db.commit()
    return doc


def read_doc(run_id: int, key: str) -> Optional[Dict[str, Any]]:
    from database.models import TrainingStatusDoc
    with history_session(run_id) as db:
        row = db.get(TrainingStatusDoc, (int(run_id), key))
        return None if row is None else dict(row.doc)


class Publisher:
    """Latest document per key, written by one background thread.

    ``publish`` only stores the value; the thread writes every key that changed at most
    once per ``interval`` seconds, at once when ``urgent``. A failed write is retried on
    the next round, so a publish never raises into training.
    """

    def __init__(self, run_id: Optional[int], interval: float = 5.0):
        self.run_id = run_id
        self.interval = float(interval)
        self._lock = threading.Lock()
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._wake = threading.Event()
        threading.Thread(target=self._loop, name="status-publisher", daemon=True).start()

    def publish(self, key: str, doc: Dict[str, Any], *, urgent: bool = False) -> None:
        with self._lock:
            self._pending[key] = doc
        if urgent:
            self._wake.set()

    def _loop(self) -> None:
        while True:
            self._wake.wait(self.interval)
            self._wake.clear()
            with self._lock:
                batch, self._pending = self._pending, {}
            if not batch or self.run_id is None:
                continue
            try:
                now = time.time()
                with history_session(self.run_id) as db:
                    for key, doc in batch.items():
                        _upsert(db, self.run_id, key, doc, now)
                    db.commit()
            except Exception as exc:  # noqa: BLE001 - status never stops training
                print(f"[StatusStore] Write failed, retrying: {exc}")
                with self._lock:
                    for key, doc in batch.items():
                        self._pending.setdefault(key, doc)


_publishers: Dict[int, Publisher] = {}


def publisher(run_id: Optional[int]) -> Publisher:
    """The process-wide publisher of a run."""
    key = -1 if run_id is None else int(run_id)
    if key not in _publishers:
        _publishers[key] = Publisher(run_id)
    return _publishers[key]
