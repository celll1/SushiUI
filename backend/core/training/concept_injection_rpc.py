"""Concept injection requests (API main process -> trainer subprocess).

docs/plans/CONCEPT_INJECTION_DESIGN_2026-12.md. Same file transport as
``training_control_rpc`` (``training_file_rpc``), its own queue:

  API side:
    1. write ``<output_dir>/.inject_request_<id>.json``
    2. return 202
    3. read ``.inject_status_<id>.json`` through ``GET /training/runs/{id}/inject``

  Trainer side:
    4. claim every pending request at the head of a batch
    5. rewrite the request's status as it moves through
       accepted -> collecting -> ready -> injected -> done (or rejected)

A run that stops drops whatever it had not trained; the next spawn marks those
statuses ``dropped`` and deletes unclaimed requests.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.training.training_file_rpc import (
    atomic_write_json,
    clear_prefixes,
    list_records,
    list_request_paths,
    make_request_id,
    owns,
    parse_records,
    read_json,
    request_path as _request_path,
    write_record,
)

REQUEST_PREFIX = ".inject_request_"
STATUS_PREFIX = ".inject_status_"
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


def write_status(output_dir: str | Path, request_id: str, status: Dict[str, Any]) -> None:
    write_record(output_dir, STATUS_PREFIX, request_id,
                 {**status, "request_id": request_id, "updated_at": time.time()}, keep=MAX_KEPT_STATUSES)


def statuses(output_dir: str | Path, run_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Pending requests (as ``queued``) and recorded statuses, newest first."""
    queued = [{**record, "state": "queued"}
              for record in reversed(parse_records(list_pending_requests(output_dir, run_id)))]
    return queued + list_records(output_dir, STATUS_PREFIX, run_id)


def drop_unfinished(output_dir: str | Path) -> int:
    """Before a spawn: delete unclaimed requests and mark unfinished statuses ``dropped``."""
    dropped = clear_prefixes(output_dir, (REQUEST_PREFIX,))
    for record in list_records(output_dir, STATUS_PREFIX):
        if record.get("state") not in FINAL_STATES and record.get("request_id"):
            write_status(output_dir, record["request_id"], {**record, "state": "dropped",
                                                            "reason": "training stopped before it was trained"})
            dropped += 1
    return dropped
