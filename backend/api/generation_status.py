"""In-memory generation status store and generation lifecycle.

Backs ``GET /generation/status`` (a polling alternative to the WebSocket
``/api/v1/ws/progress`` channel, see ``backend/api/WS_PROTOCOL.md``) and emits
that channel's ``generation_started`` / ``generation_completed`` /
``generation_failed`` events, so a client can follow generations either way.

Single-process, single FastAPI worker assumption — same as
``ConnectionManager`` (the WS manager this mirrors). Not persisted across
backend restarts, and not multi-worker safe (this project runs one worker).

Hooked from (additive only, no change to WS behavior or generation logic):
  - ``create_progress_callback_factory()`` in ``backend/api/generation_utils.py``
    (per-step callback) -> ``update_progress()``
  - ``generate_txt2img`` / ``generate_img2img`` / ``generate_inpaint`` in
    ``backend/api/routes.py`` -> ``start_generation()`` at the top of the
    ``try:`` block, ``complete_generation()`` right before the success
    ``return``, and ``fail_generation()`` in the ``except`` blocks.
  - ``client_request_dependency`` (on every generation route) ends a generation
    its handler left open, e.g. after a ``BaseException``.
"""
import contextvars
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import Header

from api import generation_identity as _generation_identity
from api.param_defaults import GENERATION_TRANSPORT_DEFAULTS

_lock = threading.Lock()

# --- Warning buckets -------------------------------------------------------
# ``warnings`` used to be a single list on ``_state``, cleared by every
# ``start_generation()``. That made the accumulator a module GLOBAL with no
# per-request identity: a second request entering ``start_generation()`` wiped
# the first request's warnings and mis-attributed every later one. Warnings now
# live in per-generation buckets keyed by a monotonic id that
# ``start_generation()`` returns and every route reads back with.
#
# ATTRIBUTION — what is actually guaranteed:
#
# Requests do NOT serialize at the handler. ``start_generation()`` runs at the
# top of the handler; the GPU slot is not acquired until the executor call much
# further down. A queued second request therefore sits INSIDE its own
# ``start_generation()``..``complete_generation()`` window, blocked on the slot,
# for the whole of the first request's denoise. "Newest started" is thus the
# WRONG generation for the entire time that matters — under a queue (the normal
# path, not a race) it would file the running generation's
# ``attention_kernel_fallback`` onto the request that is still waiting.
#
# So the emitter, not the reader, carries the identity: ``start_generation()``
# sets ``_current_generation`` (a ``contextvars.ContextVar``), which follows the
# handler's own task, and the routes wrap their ``run_in_executor`` call in
# ``contextvars.copy_context().run`` so the sampling thread inherits it. Bare
# ``run_in_executor`` does NOT propagate context (unlike ``asyncio.to_thread``),
# which is why that wrapping is deliberate and load-bearing.
#
# Guarantees:
#   * Anything raised on the handler's task or in its context-wrapped executor
#     work is attributed EXACTLY, regardless of overlap.
#   * A warning raised on a thread the emitter spawned itself (no inherited
#     context) falls back to the OLDEST still-active generation — the one
#     holding the GPU slot — which is the best available guess, not a guarantee.
#   * Nothing is attributed to a generation that has finished, and no
#     generation's bucket is ever cleared by another's.
_MAX_BUCKETS = 8
_buckets: "OrderedDict[int, List[Dict[str, Any]]]" = OrderedDict()
# Same keys and retention as ``_buckets``: who started each generation, and its
# own latest step (``_state`` only tracks the newest one).
_records: Dict[int, Dict[str, Any]] = {}
_active_ids: List[int] = []   # ids of generations that started and have not finished
_next_id: int = 0

# Set by start_generation() on the handler's context; read by add_warning().
_current_generation: "contextvars.ContextVar[int]" = contextvars.ContextVar(
    "sushiui_current_generation", default=0
)

# Set per request by ``client_request_dependency``; read once by start_generation().
_client_request_id: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "sushiui_client_request_id", default=None
)
# Ids started by the current request, so the dependency can end what its handler left open.
_request_generations: "contextvars.ContextVar[Optional[List[int]]]" = contextvars.ContextVar(
    "sushiui_request_generations", default=None
)

_MEDIA_KIND_BY_TYPE = {
    "img2txt": "text",
    "txt2vid": "video", "img2vid": "video", "ref2vid": "video",
    "outpaint_vid": "video", "inpaint_vid": "video",
    "txt2aud": "audio", "aud2aud": "audio", "outpaint_aud": "audio",
}
_RESULT_IDENTITY_KEYS = ("image_id", "filename", "seed", "latent_id")


async def client_request_dependency(raw: Optional[str] = Header(
    GENERATION_TRANSPORT_DEFAULTS["client_request_id"], alias="X-SushiUI-Client-Request-Id",
    min_length=1, max_length=128, pattern=r"^[\x21-\x7e]+$",
)):
    """Bind the caller's opaque request id to this request for start_generation(),
    and fail any generation the handler started but did not end (e.g. on a
    ``BaseException`` its ``except Exception`` handlers do not see)."""
    started: List[int] = []
    token = _client_request_id.set(raw)
    started_token = _request_generations.set(started)
    try:
        yield
    except BaseException as exc:
        _fail_unfinished(started, f"Generation ended without a result ({type(exc).__name__})")
        raise
    finally:
        _fail_unfinished(started, "Generation ended without a result")
        _request_generations.reset(started_token)
        _client_request_id.reset(token)


def _fail_unfinished(generation_ids: List[int], message: str) -> None:
    for gen_id in generation_ids:
        with _lock:
            unfinished = gen_id in _active_ids
        if unfinished:
            fail_generation(message, generation_id=gen_id)


def _server_id() -> str:
    return _generation_identity.SERVER_ID


def _broadcast(event: Dict[str, Any]) -> None:
    # Never called under ``_lock``; a failed broadcast must not fail the generation.
    try:
        import json
        from api.websocket import manager
        # Round-trip so a non-JSON scalar (e.g. a numpy seed) cannot fail the WS sender.
        manager.send_generation_event(json.loads(json.dumps(event, default=str)))
    except Exception as e:
        print(f"[GenerationStatus] lifecycle broadcast failed: {e}")


def _identity_locked(gen_id: int) -> Dict[str, Any]:
    record = _records.get(gen_id) or {}
    return {
        # Ids restart with the process; the per-process server id tells them apart.
        "server_id": _server_id(),
        "generation_id": gen_id,
        "generation_type": record.get("generation_type"),
        "client_request_id": record.get("client_request_id"),
    }


def context_generation_id() -> Optional[int]:
    """Id bound to the calling context by start_generation(), with no fallback guess."""
    return _current_generation.get() or None


def progress_identity(generation_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """``generation_id``/``generation_type``/``client_request_id`` for a progress message.

    Resolved from the explicit id, else the calling context only. None when the
    emitter belongs to no generation (dataset scans, previews outside a
    generation), so it is never attributed by a guess.
    """
    gen_id = generation_id or _current_generation.get()
    if not gen_id:
        return None
    with _lock:
        if gen_id not in _records:
            return None
        return _identity_locked(gen_id)

_state: Dict[str, Any] = {
    "status": "idle",  # "idle" | "running" | "error"
    "generation_type": None,  # "txt2img" | "img2img" | "inpaint"
    "current_step": None,
    "total_steps": None,
    "phase": None,  # human-readable status text, e.g. "Step 3/28"
    "started_at": None,
    "updated_at": None,
    "last_error": None,
    "last_result": None,  # {"image_id", "filename", "seed"} of the last successful generation
    "warnings": [],  # [{"code", "message"}] feature-degradation notices for the current generation
    "generation_id": None,  # id of the newest generation (see the bucket note above)
    "client_request_id": None,  # X-SushiUI-Client-Request-Id of the newest generation
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def start_generation(generation_type: str) -> int:
    """Call at the very start of a generation request (top of the try: block).

    Returns the generation id, which the route must hand back to
    ``get_warnings()``, ``complete_generation()`` and ``fail_generation()``.
    Also binds the id to the calling context so emitters deep in the call stack
    need no id — see the attribution note at the top of this module.
    """
    from core.pipeline import pipeline_manager
    if getattr(pipeline_manager, "component_health", None) == "degraded":
        from fastapi import HTTPException
        raise HTTPException(
            status_code=503,
            detail="The loaded model is degraded after a component switch failure; reload the model before generating.",
        )

    from core.model_state_coordinator import (
        ModelStateBusyError,
        model_state_coordinator,
    )
    try:
        model_state_coordinator.begin_generation()
    except ModelStateBusyError as exc:
        from fastapi import HTTPException
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    from api.generation_identity import validate_expected_model
    try:
        validate_expected_model(pipeline_manager)
    except BaseException:
        model_state_coordinator.end_generation()
        raise

    global _next_id
    client_request_id = _client_request_id.get()
    with _lock:
        now = _now()
        _next_id += 1
        gen_id = _next_id
        _buckets[gen_id] = []
        _records[gen_id] = {
            "generation_type": generation_type,
            "client_request_id": client_request_id,
            "started_at": now,
            "current_step": None,
            "total_steps": None,
            "phase": None,
        }
        _active_ids.append(gen_id)
        _evict_locked()
        _state["status"] = "running"
        _state["generation_type"] = generation_type
        _state["current_step"] = None
        _state["total_steps"] = None
        _state["phase"] = None
        _state["started_at"] = now
        _state["updated_at"] = now
        _state["last_error"] = None
        _state["generation_id"] = gen_id
        _state["client_request_id"] = client_request_id
        # Same list object as the bucket, so ``get_snapshot()`` keeps reporting
        # the live warnings of the newest generation.
        _state["warnings"] = _buckets[gen_id]
        started = {"type": "generation_started", **_identity_locked(gen_id), "started_at": now}
    _current_generation.set(gen_id)
    request_generations = _request_generations.get()
    if request_generations is not None:
        request_generations.append(gen_id)
    _broadcast(started)
    # Replay what the MODEL LOAD had to say. A loader runs outside any
    # generation, so its own add_warning() calls land nowhere; the manager
    # queues them instead and this is the first moment there is a bucket.
    # Drained, not copied: they describe the load, not this generation.
    try:
        for entry in pipeline_manager.consume_load_warnings():
            add_warning(entry.get("message", ""), code=entry.get("code"))
    except Exception:
        pass
    # Start recording which attention backend(s) this generation actually runs
    # (see core/attention/observed.py). Best-effort and lazily imported: the
    # status store must not hard-depend on the attention conduit, and a build
    # without it still generates.
    try:
        from core.attention.observed import begin_generation as _begin_attention
        _begin_attention(gen_id)
    except Exception:
        pass
    return gen_id


def _evict_locked() -> None:
    """Trim ``_buckets`` to ``_MAX_BUCKETS``, never dropping a LIVE bucket.

    ``popitem(last=False)`` alone took the strictly-oldest entry whether or not
    it was still being written to, which silently emptied a running
    generation's warnings — the exact failure mode this module exists to
    remove. Only INACTIVE (finished) buckets are evictable; when every retained
    bucket is still active the cap is allowed to overshoot, loudly.
    """
    while len(_buckets) > _MAX_BUCKETS:
        victim = next((gid for gid in _buckets if gid not in _active_ids), None)
        if victim is None:
            print(f"[GenerationStatus] {len(_buckets)} generations still active "
                  f"(> retention cap {_MAX_BUCKETS}); keeping every live warning "
                  f"bucket rather than dropping one.")
            return
        _buckets.pop(victim, None)
        _records.pop(victim, None)


def _bucket_for_emitter() -> Optional[list]:
    """Bucket a context-less ``add_warning()`` should target (holds ``_lock``).

    The context var is authoritative; this is only reached when an emitter runs
    on a thread that inherited no context. It picks the OLDEST active
    generation — the one that owns the GPU slot and is actually computing —
    rather than the newest, which under a queue is a request still blocked
    before its first denoise step.
    """
    for gen_id in _active_ids:
        bucket = _buckets.get(gen_id)
        if bucket is not None:
            return bucket
    return None


def current_generation_id() -> int:
    """Id of the generation the CALLER belongs to, or 0 when there is none.

    Exposed for hot-path emitters that dedup their own warnings and must
    re-arm that dedup for each generation (see
    ``core/attention/backends._warn_kernel_fallback``). Resolves through the
    same context var / oldest-active fallback that ``add_warning()`` uses, so a
    dedup key built from it can never name a different generation than the one
    the warning lands on.
    """
    ctx_id = _current_generation.get()
    with _lock:
        if ctx_id:
            return ctx_id if ctx_id in _active_ids else 0
        for candidate in _active_ids:
            if candidate in _buckets:
                return candidate
        return 0


def add_warning(message: str, code: Optional[str] = None) -> None:
    """Record a feature-degradation notice for the calling generation.

    Only appends while that generation is running so stray warnings from
    background work don't leak into an idle/next snapshot. Pure dict ops under
    the lock — cannot raise for normal string/None inputs.
    """
    ctx_id = _current_generation.get()
    with _lock:
        if ctx_id:
            # The caller's identity is known: file it there, or nowhere. Never
            # spill a finished generation's late warning onto a live one.
            bucket = _buckets.get(ctx_id) if ctx_id in _active_ids else None
        else:
            bucket = _bucket_for_emitter()
        if bucket is None:
            return
        # Warnings are idempotent per generation; attention downgrades fire per
        # attention call (hundreds-thousands per run), so dedup here bounds the
        # list for every emitter.
        entry = {"code": code, "message": message}
        if entry in bucket:
            return
        bucket.append(entry)


def get_warnings(generation_id: Optional[int] = None) -> list:
    """Return a copy of the warnings recorded for a generation.

    ``generation_id`` is the value returned by ``start_generation()`` and every
    caller that has one MUST pass it. Without it the calling context is
    consulted, then the oldest active generation, then the most recent bucket —
    a best effort for callers with no id in hand, not an attribution guarantee.
    """
    with _lock:
        if generation_id is None:
            ctx_id = _current_generation.get()
            if ctx_id and ctx_id in _buckets:
                generation_id = ctx_id
        if generation_id is not None:
            return list(_buckets.get(generation_id) or [])
        bucket = _bucket_for_emitter()
        if bucket is None:
            bucket = next(reversed(_buckets.values())) if _buckets else []
        return list(bucket)


def error_context(exc: BaseException, generation_id: Optional[int] = None) -> Dict[str, Any]:
    """The ``code``/``warnings`` an error response should carry for a failure.

    ``code`` is whatever the raiser tagged onto ``exc``
    (`api.error_handlers.with_error_code`, or the `code=` argument of an
    `APIError`) -- never inferred from the bucket, because a refusal's warned
    text and its exception text deliberately differ on several architectures.
    ``warnings`` is this generation's own bucket, so a refusal that recorded
    several codes reports all of them.

    Returned as kwargs for the `APIError` the route raises in place of ``exc``.
    """
    return {"code": getattr(exc, "code", None), "warnings": get_warnings(generation_id)}


def attach_error_context(exc: BaseException, generation_id: Optional[int] = None) -> None:
    """Same, for an `APIError` that is re-raised rather than replaced.

    Its ``code`` already came from the raiser; only the warnings are missing.
    """
    if getattr(exc, "warnings", None) is None:
        exc.warnings = get_warnings(generation_id)
    from api.error_handlers import is_lora_refusal_code
    if is_lora_refusal_code(getattr(exc, "code", None)):
        exc.status_code = 400


def update_progress(current_step: int, total_steps: int, phase: Optional[str] = None,
                    generation_id: Optional[int] = None) -> None:
    """Call from the per-step progress callback (same callback that feeds the WS broadcast)."""
    gen_id = generation_id or _current_generation.get()
    with _lock:
        record = _records.get(gen_id) if gen_id in _active_ids else None
        if record is not None:
            record["current_step"] = current_step
            record["total_steps"] = total_steps
            if phase is not None:
                record["phase"] = phase
        if _state["status"] != "running":
            # A stray callback firing after completion/failure should not
            # resurrect a "running" snapshot.
            return
        _state["current_step"] = current_step
        _state["total_steps"] = total_steps
        if phase is not None:
            _state["phase"] = phase
        _state["updated_at"] = _now()


def _finish(generation_id: Optional[int]):
    """Retire a generation; return its bucket and, when this call retired it, its
    identity for the lifecycle event (caller holds ``_lock``).

    The bucket itself is KEPT (bounded by ``_MAX_BUCKETS``, and never evicted
    while active) so a route can still read its own warnings after calling
    ``complete_generation()``.

    ``generation_id`` should always be the caller's own id. When it is omitted
    the CALLING CONTEXT is consulted before any global guess, so a finishing
    route can never retire an overlapping generation that is still running.
    """
    if generation_id is None:
        ctx_id = _current_generation.get()
        if ctx_id and ctx_id in _buckets:
            generation_id = ctx_id
        else:
            # No identity at all: retire the OLDEST active generation (the one
            # holding the GPU slot), matching _bucket_for_emitter().
            generation_id = _active_ids[0] if _active_ids else None
    retired = generation_id is not None and generation_id in _active_ids
    identity = _identity_locked(generation_id) if retired else None
    if retired:
        _active_ids.remove(generation_id)
        _evict_locked()
        from core.model_state_coordinator import model_state_coordinator
        model_state_coordinator.end_generation()
    if generation_id is None:
        return None, None
    return _buckets.get(generation_id), identity


def complete_generation(last_result: Optional[Dict[str, Any]] = None,
                        generation_id: Optional[int] = None) -> None:
    """Call right before the success return of a generation endpoint."""
    with _lock:
        bucket, identity = _finish(generation_id)
        if not _active_ids:
            _state["status"] = "idle"
            _state["current_step"] = None
            _state["total_steps"] = None
            _state["phase"] = None
            _state["last_error"] = None
        _state["updated_at"] = _now()
        if last_result is not None:
            result = dict(last_result)
            result["warnings"] = list(bucket or [])
            _state["last_result"] = result
    if identity is not None:
        _broadcast({
            "type": "generation_completed",
            **identity,
            "media_kind": _MEDIA_KIND_BY_TYPE.get(identity["generation_type"], "image"),
            "result": {key: last_result[key] for key in _RESULT_IDENTITY_KEYS
                       if last_result and last_result.get(key) is not None},
            "warnings": list(bucket or []),
        })


def fail_generation(error_message: str, generation_id: Optional[int] = None) -> None:
    """Call from a generation endpoint's exception handler."""
    with _lock:
        _, identity = _finish(generation_id)
        # Only claim the global lifecycle state once nothing is running:
        # flipping to "error" while an overlapping generation is still
        # sampling would report a failure the poller cannot attribute (and
        # would silence update_progress for the survivor).
        if not _active_ids:
            _state["status"] = "error"
            _state["current_step"] = None
            _state["total_steps"] = None
            _state["phase"] = None
        _state["updated_at"] = _now()
        _state["last_error"] = error_message
    if identity is not None:
        _broadcast({"type": "generation_failed", **identity, "error": error_message})


def get_snapshot() -> Dict[str, Any]:
    """Return a shallow copy of the current status snapshot."""
    with _lock:
        snapshot = dict(_state)
        snapshot["server_id"] = _server_id()
        snapshot["active_generations"] = [
            {**_identity_locked(gen_id), **{key: _records[gen_id][key] for key in
                                            ("started_at", "current_step", "total_steps", "phase")}}
            for gen_id in _active_ids if gen_id in _records
        ]
        return snapshot
