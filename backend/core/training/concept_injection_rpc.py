"""Concept injection requests (API main process -> trainer subprocess).

docs/plans/CONCEPT_INJECTION_DESIGN_2026-12.md. Requests use the file queue of
``training_control_rpc`` (``training_file_rpc``); statuses live in the run's history
DB (``training_concept_injections``), which arbitrates the trainer writing while the
API reads:

  API side:
    1. write ``<output_dir>/.inject_request_<id>.json``
    2. return 202
    3. read the statuses through ``GET /training/runs/{id}/inject``

  Trainer side:
    4. claim every pending request at the head of a batch
    5. upsert the request's status as it moves through
       accepted -> collecting -> ready -> injected -> done (or rejected)

A run that stops drops whatever it had not trained; the next spawn marks those
statuses ``dropped`` and deletes unclaimed requests.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.training.training_file_rpc import (
    atomic_write_json,
    clear_prefixes,
    list_request_paths,
    make_request_id,
    owns,
    parse_records,
    read_json,
    request_path as _request_path,
)

REQUEST_PREFIX = ".inject_request_"
MAX_PENDING_REQUESTS = 8
MAX_KEPT_STATUSES = 50

STATES = ("queued", "accepted", "collecting", "ready", "injected", "done", "rejected", "dropped")
FINAL_STATES = ("done", "rejected", "dropped")


class InjectionQueueFullError(RuntimeError):
    """Raised by :func:`queue_request` when the pending cap is already reached."""


def list_pending_requests(output_dir: str | Path, run_id: Optional[int] = None) -> List[Path]:
    return list_request_paths(output_dir, REQUEST_PREFIX, run_id)


def queue_request(output_dir: str | Path, request: Dict[str, Any], *, run_id: Optional[int] = None,
                  max_pending: int = MAX_PENDING_REQUESTS) -> Dict[str, Any]:
    out = Path(output_dir)
    pending = list_pending_requests(out, run_id)
    if len(pending) >= max_pending:
        raise InjectionQueueFullError(
            f"{len(pending)} injection request(s) are already waiting for this run (maximum {max_pending})")
    rid = make_request_id()
    payload = {"request_id": rid, "run_id": None if run_id is None else int(run_id),
               "queued_at": time.time(), "request": dict(request)}
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(_request_path(out, REQUEST_PREFIX, rid), payload)
    return payload


def claim_all(output_dir: str | Path, run_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Claim every pending request for ``run_id``, oldest first (deleted before returning)."""
    claimed = []
    for path in list_pending_requests(output_dir):
        record = read_json(path)
        if record is not None and not owns(record, run_id):
            continue
        try:
            path.unlink()
        except OSError:
            continue
        if record is not None:
            claimed.append(record)
    return claimed


@contextmanager
def _history_session(run_id: int):
    """The run's history DB session (the per-run training_run.db, or the central DB for older runs)."""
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


def write_statuses(run_id: int, records: Dict[str, Dict[str, Any]]) -> None:
    """Upsert the status of each request in one transaction."""
    from database.models import TrainingConceptInjection
    now = time.time()
    with _history_session(run_id) as db:
        for rid, record in records.items():
            row = db.get(TrainingConceptInjection, rid) or TrainingConceptInjection(request_id=rid, run_id=int(run_id))
            row.state = str(record.get("state", "accepted"))
            row.record = {**record, "request_id": rid, "run_id": int(run_id), "updated_at": now}
            row.updated_at = now
            db.add(row)
        db.commit()


def statuses(output_dir: str | Path, run_id: int) -> List[Dict[str, Any]]:
    """Pending requests (as ``queued``) and recorded statuses, newest first."""
    from database.models import TrainingConceptInjection
    queued = [{**record, "state": "queued"}
              for record in reversed(parse_records(list_pending_requests(output_dir, run_id)))]
    with _history_session(run_id) as db:
        rows = (db.query(TrainingConceptInjection.record)
                .filter(TrainingConceptInjection.run_id == int(run_id))
                .order_by(TrainingConceptInjection.updated_at.desc())
                .limit(MAX_KEPT_STATUSES).all())
    return queued + [row.record for row in rows]


def drop_unfinished(output_dir: str | Path, run_id: int) -> int:
    """Before a spawn: delete unclaimed requests and mark unfinished statuses ``dropped``."""
    from database.models import TrainingConceptInjection
    dropped = clear_prefixes(output_dir, (REQUEST_PREFIX,))
    with _history_session(run_id) as db:
        rows = (db.query(TrainingConceptInjection)
                .filter(TrainingConceptInjection.run_id == int(run_id),
                        TrainingConceptInjection.state.notin_(FINAL_STATES)).all())
        now = time.time()
        for row in rows:
            row.state = "dropped"
            row.record = {**row.record, "state": "dropped", "updated_at": now,
                          "reason": "training stopped before it was trained"}
            row.updated_at = now
        db.commit()
    return dropped + len(rows)
