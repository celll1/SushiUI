# WebSocket Progress Protocol — `/api/v1/ws/progress`

This document describes the actual behavior of the `/api/v1/ws/progress` WebSocket
endpoint, as implemented in `backend/main.py` and `backend/api/websocket.py`. It is
written for API-only clients that do not use the bundled Next.js frontend.

**Polling alternative**: a client that does not want to hold a WebSocket connection
open can instead poll `GET /generation/status` (see `openapi.yaml`,
`GenerationStatusResponse`). It reports the same per-step state
(`current_step`/`total_steps`/`phase`) as the `progress` message here, plus an
explicit `status` field (`idle` / `running` / `error`), a `last_result` /
`last_error` populated when the generation ends, and `active_generations` (every
running generation with its own id, `client_request_id` and step). It is backed by
an in-memory, single-process snapshot (`backend/api/generation_status.py`) updated
from the same progress callback that feeds this WebSocket; it only tracks
generation endpoints, not training/tagger/dataset-scan progress. A WebSocket client
that connects mid-generation reads it once to pick up what is already running,
since nothing is replayed on connect.

## Endpoint

```
ws://<host>:<port>/api/v1/ws/progress
```

- Registered directly on the FastAPI app (`backend/main.py:153-155`), before the CORS
  middleware, so it is reachable regardless of `Origin` header.
- No query parameters, headers, or authentication are read or required by the route
  handler. `websocket_endpoint()` (`backend/api/websocket.py:241-250`) calls
  `websocket.accept()` unconditionally.
- No subprotocol negotiation.

## Connection model: single global broadcast channel

There is **no per-request / per-task subscription model**. Every connected client is
appended to `ConnectionManager.active_connections`
(`backend/api/websocket.py:8-23`), and every message the server produces —
image-generation progress, LoRA/Full-FT training metrics, training notices,
tagger-training metrics, style-training metrics,
and dataset-scan progress — is broadcast (`ConnectionManager.broadcast`,
`backend/api/websocket.py:232-237`) to **all** currently connected clients, with no
job id, request id, or client id filtering.

Consequences for a client:
- To start a generation, POST to the REST endpoint (e.g. `/generate/txt2img`,
  `/generate/img2img`, `/generate/inpaint`) on a separate HTTP connection. The
  WebSocket connection only receives server-pushed progress; it never receives a
  request/response pairing with the POST that triggered generation.
- Generation messages (`progress` of a generation, `generation_started`,
  `generation_completed`, `generation_failed`) carry `server_id`,
  `generation_id`, `generation_type` and `client_request_id`. Generation ids
  restart at 1 when the backend process restarts; `server_id` (per process,
  also in `GET /generation/status` and `GET /models/current`) changes with it,
  so key generations by (`server_id`, `generation_id`) and drop what was
  tracked under an earlier `server_id`. `client_request_id` echoes the
  optional `X-SushiUI-Client-Request-Id` header of the POST that started the
  generation (null when the POST sent none), so a client that sets it can tell
  its own generations from every other one. `progress` messages from
  non-generation operations (dataset scans, thumbnail regeneration, training
  previews) carry none of these fields. Training/tagger-training messages
  carry a `run_id` instead.
- The connection is not closed by the server when a generation or training run
  finishes; it stays open indefinitely for subsequent requests until the client
  disconnects or the network drops it.

## Lifecycle

1. **Connect**: client opens the WebSocket. Server calls `accept()` and registers
   the connection — no message is sent back to the client on connect (the `type:
   "connected"` message some clients may show is produced by the frontend's own
   Next.js SSE proxy at `frontend/src/app/api/progress/route.ts`, not by the
   backend itself).
2. **Receive**: server pushes JSON text frames (see message types below) whenever
   generation/training code calls into `ConnectionManager`.
3. **Client-to-server messages**: the server loop calls
   `websocket.receive_text()` in a `while True` loop (`backend/api/websocket.py:246-248`)
   but the received text is discarded (`# Handle incoming messages if needed`,
   never implemented). Sending anything from the client has no effect. A client
   that never sends anything is fine; the `receive_text()` call is only there so
   the server can detect disconnects via `WebSocketDisconnect`.
4. **Keepalive**: there **is** a server-side heartbeat. `ConnectionManager.start_sender()`
   (`backend/api/websocket.py:206-230`) waits on an internal event with a 30-second
   timeout; if no real message was queued within that window, it broadcasts
   `{"type": "ping"}` to all active connections. There is no `pong` reply expected
   or read by the server — this is a one-way keepalive, not a WebSocket-protocol
   ping/pong frame. Clients should tolerate/ignore `{"type": "ping"}` frames.
5. **Disconnect**: on `WebSocketDisconnect`, the server removes the connection from
   `active_connections` (`ConnectionManager.disconnect`,
   `backend/api/websocket.py:25-26`) and takes no other action. `broadcast()`
   swallows send exceptions per-connection (bare `except: pass`,
   `backend/api/websocket.py:234-237`), so a dead/slow connection does not raise
   or affect other connections.

## Error behavior

Every generation endpoint that enters the shared lifecycle (`start_generation()`
in `backend/api/generation_status.py`) ends with exactly one
`generation_completed` or `generation_failed` message (see below), sent from
`complete_generation()` / `fail_generation()` before the REST response returns.
A request refused before `start_generation()` (validation 4xx, model-state 409)
produces neither event nor a `generation_started`. A generation its handler left
open (for example after a `BaseException` such as task cancellation, which the
routes' `except Exception` handlers do not see) is failed by the request's
`client_request_dependency` teardown, so the end event is still sent exactly
once. The REST response remains the
authoritative result for the client that POSTed. Training pipelines have no
error message type on this channel (`training_log` carries notices only).

## Message types

All messages are JSON-encoded text frames. Every message has a `type` field. The
exact set of types actually constructed and sent, with file:line evidence:

### `ping`

Heartbeat, sent when the queue has been idle for 30s.

Source: `backend/api/websocket.py:220`

| field | type | description |
|-------|------|-------------|
| `type` | string | always `"ping"` |

```json
{"type": "ping"}
```

### `progress`

Image-generation step progress, optionally carrying a base64 preview image and
CFG metrics. Sent from `ConnectionManager.send_progress_sync()`
(`backend/api/websocket.py:39-53`), called from the per-step callback built by
`create_progress_callback_factory()` (`backend/api/generation_utils.py:217-380`,
dispatch at line 355; the per-architecture decoder flags it is given come from
`preview_arch_kwargs()` at `:170-214`, shared by all four generation routes), and directly from several routes for non-generation
long-running operations such as dataset tag-statistics scans and thumbnail
regeneration (e.g. `backend/api/routes.py:806`, `:4864`, `:5182`, `:5650`,
`:5700`, `:5771`, `:9040`, `:9065`, `:9090`, `:9114`). There is also an
`async def send_progress()` variant (`backend/api/websocket.py:28-37`) with the
same payload shape, defined but not called from any current call site — only the
synchronous `send_progress_sync` path is actually exercised.

| field | type | description |
|-------|------|-------------|
| `type` | string | always `"progress"` |
| `step` | int | current step (1-indexed display step for image generation; the underlying denoise loop's step `-1`, the initial-noise state, is remapped to display step `0`) |
| `total_steps` | int | total step count for this run/operation |
| `progress` | float | `(step / total_steps) * 100`; `0` if `total_steps` is falsy |
| `message` | string | human-readable status text, e.g. `"Step 3/28"` |
| `preview_image` | string (optional) | base64-encoded JPEG (quality 75) of a TAESD-decoded latent preview; only present when a preview was generated for this step |
| `anima_partition_actual` | object or null (optional) | Actual Anima partition geometry, independent of preview/CFG-metric cadence. `patch_height`, `patch_width` and `regions[].core.{top,left,bottom,right}` use patch coordinates. Null clears the previous layout (full-canvas fallback). Absence preserves the layout for the same queue item. Boundaries are display overlays, never part of image pixels or downloads. Completed images retain this object in `parameters`. |
| `partition_actual` | object or null (optional) | Architecture-neutral executed partition geometry with the same core/patch coordinates and null-clearing semantics. Used by SD1.5/SDXL, Anima, Qwen and Ming. Anima also emits its legacy field. |
| `cfg_metrics` | object (optional) | passthrough of whatever `cfg_metrics` dict the sampling loop supplied for this step (shape defined by the caller, e.g. `custom_sampling.py`, not fixed by the WS layer); only present alongside a preview |
| `server_id` | string (generation progress only) | id of the backend process; see the connection model above. Absent on non-generation progress |
| `generation_id` | int (generation progress only) | id of the generation this step belongs to, the same value as in its lifecycle events and `GET /generation/status`. Resolved from the generation that created the callback, not from whichever generation is newest, so overlapping generations never share it. Absent on non-generation progress |
| `generation_type` | string (generation progress only) | the generating endpoint, e.g. `txt2img`, `outpaint_vid`, `txt2aud`, `iris_depth`; same values as `GenerationStatusResponse.generation_type`. Absent on non-generation progress |
| `client_request_id` | string or null (generation progress only) | the `X-SushiUI-Client-Request-Id` header of the request that started the generation; null when it sent none. Absent on non-generation progress |
| `sub_progress` | float (optional) | 0..1, the fraction completed of the step *currently running* (`step` still counts completed steps, `progress` is still `step / total_steps`). Emitted from block-level forward hooks (`backend/core/inference/substep_progress.py`) on architectures whose single denoise step takes minutes — MiniMax-H3 only today — and throttled to at most ~8 ticks per step. Absent on every other path |

```json
{
  "type": "progress",
  "step": 15,
  "total_steps": 28,
  "progress": 53.57,
  "message": "Step 15/28",
  "preview_image": "<base64-jpeg>",
  "cfg_metrics": {}
}
```

### `generation_started`

Sent once by `start_generation()` after the request passed model-state
admission, before it waits for the GPU slot. A request queued behind another
generation therefore starts (and appears in `active_generations`) before its
first `progress` message.

| field | type | description |
|-------|------|-------------|
| `type` | string | always `"generation_started"` |
| `server_id` | string | id of the backend process |
| `generation_id` | int | id of this generation, unique within `server_id` |
| `generation_type` | string | generating endpoint (see `progress`) |
| `client_request_id` | string or null | see `progress` |
| `started_at` | string | ISO 8601 UTC timestamp |

```json
{"type": "generation_started", "server_id": "0f3c9a1e5b7d4c2a8e6f1b3d5a7c9e0f", "generation_id": 42, "generation_type": "txt2img",
 "client_request_id": "1765780000000-k3j9x0abc", "started_at": "2026-12-15T10:00:00+00:00"}
```

### `generation_completed`

Sent once by `complete_generation()`, after the result is saved and before the
REST response returns. It identifies the result; fetch the gallery record with
`GET /images/{image_id}` for its content.

| field | type | description |
|-------|------|-------------|
| `type` | string | always `"generation_completed"` |
| `server_id`, `generation_id`, `generation_type`, `client_request_id` | | as in `generation_started` |
| `media_kind` | string | `"image"`, `"video"`, `"audio"` or `"text"`, from `generation_type` (`img2txt` is `text`; `*vid` types are `video`; `txt2aud`/`aud2aud`/`outpaint_aud` are `audio`; everything else is `image`) |
| `result` | object | the identity subset of the status store's `last_result`: `image_id` (gallery id; absent when no gallery record was kept, e.g. `skip_gallery` or a latent-only loop step), `filename` (under `/outputs/`), `seed`, `latent_id` (latent-only loop steps). `img2txt` results carry an empty object; the text is in the REST response |
| `warnings` | array | this generation's `GenerationWarning` list |

```json
{"type": "generation_completed", "server_id": "0f3c9a1e5b7d4c2a8e6f1b3d5a7c9e0f", "generation_id": 42, "generation_type": "txt2img",
 "client_request_id": null, "media_kind": "image",
 "result": {"image_id": 1201, "filename": "txt2img_20261215_100012_1234.png", "seed": 1234},
 "warnings": []}
```

### `generation_failed`

Sent once by `fail_generation()` from the route's exception handler, before the
error response returns. Cancellation ends a generation this way too.

| field | type | description |
|-------|------|-------------|
| `type` | string | always `"generation_failed"` |
| `server_id`, `generation_id`, `generation_type`, `client_request_id` | | as in `generation_started` |
| `error` | string | the error text recorded as the status store's `last_error` |

```json
{"type": "generation_failed", "server_id": "0f3c9a1e5b7d4c2a8e6f1b3d5a7c9e0f", "generation_id": 43, "generation_type": "img2vid",
 "client_request_id": null, "error": "Generation cancelled"}
```

### `training_metrics`

LoRA/Full-FT training step metrics. Sent from
`ConnectionManager.send_training_metrics()` (`backend/api/websocket.py:55-109`),
called from the training loop in `backend/core/training/base_trainer.py` (the
`_flush_metrics_to_db` broadcast site).

| field | type | description |
|-------|------|-------------|
| `type` | string | always `"training_metrics"` |
| `run_id` | int | training run id |
| `step` | int | global training step |
| `loss` | float | training loss |
| `resume_seq` | int | 0 for the initial run, incremented per resume, so a resumed run's metrics can be charted as a separate curve |
| `epoch` | int (optional) | current epoch, if known |
| `recon_loss` | float (optional) | reconstruction loss component, if computed |
| `extra_metrics` | object (optional) | `{name: float}` bespoke arch/method-specific per-step scalars (REPA `repa_loss`, outpaint ControlNet `gen_loss`, …). Display metadata comes from `core.training.metric_registry.EXTRA_METRIC_DEFS`; replaces the former dedicated `repa_loss` field |
| `learning_rate` | float (optional) | current LR |
| `grad_norm` | float (optional) | overall gradient norm |
| `grad_norm_text_encoder` | float (optional) | gradient norm, single/shared text encoder |
| `grad_norm_text_encoder_1` | float (optional) | gradient norm, text encoder 1 (dual-encoder archs) |
| `grad_norm_text_encoder_2` | float (optional) | gradient norm, text encoder 2 (dual-encoder archs) |
| `grad_norm_unet` | float (optional) | gradient norm, U-Net/DiT backbone |
| `grad_norm_vision_encoder` | float (optional) | gradient norm, vision encoder (if trained) |

```json
{
  "type": "training_metrics",
  "run_id": 42,
  "step": 500,
  "loss": 0.0231,
  "resume_seq": 0,
  "epoch": 3,
  "learning_rate": 0.0001,
  "grad_norm_unet": 1.42
}
```

### `training_log`

One structured notice from a LoRA/Full-FT training run: a setting that was
overridden, ignored, or is not implementable on the path the run chose. Sent
from `ConnectionManager.send_training_log()` (`backend/api/websocket.py`),
called from the `event_callback` the `/training/runs/{run_id}/start` handler
passes to `TrainingProcess.start()` (`backend/api/routes.py`).

**This is not a log tail.** The training subprocess writes a lot to stdout and
none of it reaches this channel. Only a call through
`backend/core/training/training_events.py` (`emit_training_warning` /
`emit_training_event`) produces an event: that helper writes the ordinary human
line *and* a sentinel-prefixed JSON line, and `TrainingProcess._monitor_logs`
lifts the sentinel line off the stream. Everything else stays on the backend
console, as before.

Bounds a client can rely on:
- Identical `(level, code, message)` triples are forwarded **once** per run.
- At most `TrainingProcess.MAX_EVENTS_PER_RUN` (200) distinct events per run;
  on reaching it one final event with `code: "training_event_cap_reached"` is
  sent and the rest are dropped.
- `message` is truncated to 2000 characters, `code` to 64.

**Backlog on connect**: this channel replays nothing, like every other type
here. `warning`/`error` events are persisted on the run row instead and are
returned by `GET /training/runs/{run_id}/status` (and in the detail payload of
`GET /training/runs/{run_id}`) as a `warnings` array of the same shape. A client
that connects mid-run, reloads, or opens a finished run should read that array
and merge live events into it by `(level, code, message)`. The persisted list is
capped at 50 entries per run and is cleared when the run is (re)started. The
last of those 50 slots is reserved: a run that overflows it gets a final entry
with `code: "warnings_truncated"` rather than a list that looks complete. That
code appears only in the persisted array, never as a broadcast message.

| field | type | description |
|-------|------|-------------|
| `type` | string | always `"training_log"` |
| `run_id` | int | training run id (same id space as `training_metrics`) |
| `level` | string | `"info"`, `"warning"` or `"error"`. Only `warning`/`error` are persisted |
| `message` | string | human-readable text; the same text the trainer wrote to its console |
| `code` | string (optional) | stable identifier for the notice, for clients matching on something other than text. Absent when the emitter supplied none. Current codes: `sensenova_stochastic_rounding_forced`, `sensenova_save_format_degenerate`, `sensenova_save_format_not_resumable`, `sensenova_save_format_resume_needs_base`, `sensenova_resume_base_accepted`, `sensenova_resume_state_incomplete`, `fp8_base_dtype_ignored`, `fused_gradient_accumulation_ignored`, `fused_grad_clipping_ignored`, `fused_grad_clip_ignored`, `grad_spike` (level `info` — broadcast, never persisted, because it is the one notice that repeats), `interrupted_checkpoint_save`, `component_lr_mismatch`, `component_lr_zero`, `component_lr_flattened`, `component_lr_resume_unavailable`, `training_event_cap_reached` |
| `resources` | array (optional) | Local files relevant to the notice. Each item has `kind`, `label`, and `path`. Grad-spike notices use this for the batch image and derived caption-sidecar paths; clients should offer both a local-file link and a copyable path. |

```json
{
  "type": "training_log",
  "run_id": 42,
  "level": "warning",
  "code": "fused_gradient_accumulation_ignored",
  "message": "gradient_accumulation_steps=4 is IGNORED under the fused backward pass. ..."
}
```

### `tagger_metrics`

Tagger-training progress/metrics. Sent from
`ConnectionManager.send_tagger_metrics()` (`backend/api/websocket.py:111-165`),
called from `_make_tagger_progress_callback()`'s inner `callback()` in
`backend/api/routes.py` (e.g. the `event_type == "step"` branch at
`backend/api/routes.py:9537-9559`, plus additional branches around
`:9573` and others in the same function for other `event_type` values such as
epoch/validation events).

| field | type | description |
|-------|------|-------------|
| `type` | string | always `"tagger_metrics"` |
| `run_id` | string | tagger training run id |
| `event` | string | event kind, e.g. `"step"`; other values are emitted by other branches of the same callback (epoch/eval events) and carry the fields relevant to that event, all optional per the sender signature |
| `step` | int | current step |
| `resume_seq` | int | 0 for initial run, incremented per resume (same semantics as `training_metrics`) |
| `epoch` | int (optional) | current epoch |
| `loss` | float (optional) | training loss |
| `lr` | float (optional) | learning rate |
| `f1` | float (optional) | validation F1 |
| `train_f1` | float (optional) | training-set F1 |
| `threshold` | float (optional) | tag-decision threshold |
| `progress` | float (optional) | 0-100 progress for the current phase |
| `precision` | float (optional) | validation precision |
| `recall` | float (optional) | validation recall |
| `fp_fn_scatter` | object (optional) | false-positive/false-negative scatter data, shape defined by the caller |

```json
{
  "type": "tagger_metrics",
  "run_id": "tagger_20260101_120000",
  "event": "step",
  "step": 100,
  "resume_seq": 0,
  "epoch": 1,
  "loss": 0.0512,
  "lr": 0.0002,
  "progress": 12.5
}
```

### `style_metrics`

Style-encoder-training progress. Sent from `ConnectionManager.send_style_metrics()`
(`backend/api/websocket.py`), called from the progress callback in
`backend/api/style_training_routes.py`. Optional fields are omitted when unknown.
Dataset loading before training is reported with the plain `progress` message.

| field | type | description |
|-------|------|-------------|
| `type` | string | always `"style_metrics"` |
| `run_id` | string | style training run id |
| `event` | string | `"step"`, `"epoch"` or `"validation"` |
| `step` | int | global optimizer step |
| `resume_seq` | int | 0 for the first start, incremented per resume |
| `epoch` | int (optional) | epoch index |
| `index_hash` | string (optional) | style index the values were measured on; values with different hashes are not comparable |
| `loss`, `lr`, `grad_norm` | float (optional) | `step` only |
| `hsic_loss` | float (optional) | `step` only; weighted content penalty when HSIC is enabled |
| `progress` | float (optional) | `step` only; global_step / total_steps, 0-1 |
| `epoch_loss` | float (optional) | `epoch` only; mean loss of the epoch |
| `val_map_at_r`, `val_recall_at_1`, `val_recall_at_5` | float (optional) | `validation` only; held-out-artist retrieval |

```json
{
  "type": "style_metrics",
  "run_id": "7d0c7a2e-1f3b-4c55-9a8e-2b1f0c6d9e11",
  "event": "validation",
  "step": 1200,
  "resume_seq": 0,
  "epoch": 2,
  "index_hash": "3f9a0c1b2d4e",
  "val_map_at_r": 0.41,
  "val_recall_at_1": 0.63,
  "val_recall_at_5": 0.81
}
```

### `dataset_scan_progress`

Progress for dataset directory-walk / drift-check operations that run before
tagger or LoRA/Full-FT training. Sent from
`ConnectionManager.send_dataset_scan_progress()`
(`backend/api/websocket.py:167-204`), called from multiple sites in
`backend/api/routes.py` (e.g. `:7707`, `:7729`, `:7749`, `:7773`, `:7789`,
`:7801`, `:7825`, `:7837`, and the equivalent block starting at `:9782`).

| field | type | description |
|-------|------|-------------|
| `type` | string | always `"dataset_scan_progress"` |
| `scope` | string | `"tagger"` or `"training"` |
| `run_id` | string or int | tagger run id (string) or LoRA/Full-FT run id (int) |
| `dataset_id` | int | dataset being scanned |
| `phase` | string | one of `"drift_walk"`, `"drift_done"`, `"rescan"`, `"cleanup"`, `"skipped"` |
| `files_walked` | int | files walked so far |
| `items_in_db` | int | items already tracked in the DB |
| `items_missing` | int | items in DB no longer found on disk |
| `items_new` | int | items found on disk not yet in DB |
| `message` | string (optional) | human-readable status, only present if non-empty |
| `dataset_name` | string (optional) | dataset display name, only present if non-empty |

```json
{
  "type": "dataset_scan_progress",
  "scope": "training",
  "run_id": 7,
  "dataset_id": 3,
  "phase": "drift_walk",
  "files_walked": 12000,
  "items_in_db": 11500,
  "items_missing": 12,
  "items_new": 500
}
```

## Frontend reference implementation (for context, not required behavior)

The bundled Next.js frontend does not connect to this WebSocket from the browser
directly. Instead, `frontend/src/app/api/progress/route.ts` runs a server-side
Next.js API route that opens the WebSocket to the backend on the server, and
re-emits every frame (plus its own synthetic `{"type": "connected"}` on open and
`{"type": "closed", code, reason}` on close) as Server-Sent Events to the browser.
Those two synthetic types (`connected`, `closed`) are **not** produced by the
backend itself — do not expect them if you connect directly to
`/api/v1/ws/progress`.

## Minimal Python client

Generation is started via a separate REST POST endpoint (e.g.
`POST /api/v1/generate/txt2img`) — this WebSocket only receives server-pushed
progress and never needs anything sent to it by the client.

```python
import asyncio
import json
import websockets

WS_URL = "ws://localhost:8000/api/v1/ws/progress"

async def watch_progress():
    async with websockets.connect(WS_URL) as ws:
        async for raw in ws:
            msg = json.loads(raw)
            msg_type = msg.get("type")

            if msg_type == "ping":
                # One-way keepalive; no reply expected.
                continue

            if msg_type == "progress":
                step = msg.get("step")
                total = msg.get("total_steps")
                print(f"[progress] {msg.get('message')} ({step}/{total})")

            elif msg_type in ("generation_completed", "generation_failed"):
                print(f"[{msg_type}] id={msg['generation_id']} "
                      f"client_request_id={msg['client_request_id']}")
                break

            elif msg_type == "training_metrics":
                print(f"[training run={msg['run_id']}] step={msg['step']} loss={msg['loss']}")

            elif msg_type == "training_log":
                print(f"[training run={msg['run_id']}] {msg['level'].upper()} "
                      f"{msg.get('code') or '-'}: {msg['message']}")

            elif msg_type == "tagger_metrics":
                print(f"[tagger run={msg['run_id']}] event={msg['event']} step={msg['step']}")

            elif msg_type == "dataset_scan_progress":
                print(f"[scan {msg['scope']} run={msg['run_id']}] phase={msg['phase']} "
                      f"walked={msg['files_walked']}")

            else:
                print(f"[unknown message type] {msg}")

if __name__ == "__main__":
    asyncio.run(watch_progress())
```

Start a generation from a second, independent HTTP client (e.g. `requests.post(...,
"http://localhost:8000/api/v1/generate/txt2img", json={...})`) while the above
script is running. This channel is a global broadcast shared by every connected
client and every concurrent operation: send `X-SushiUI-Client-Request-Id` with
the POST and match `client_request_id` to follow only that request. The REST
response remains the authoritative source for the result and for any error.
