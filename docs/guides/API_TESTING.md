# Calling the API from an Agent

The full backend is drivable over HTTP at `/api/v1` (see `openapi.yaml` for
the complete surface, and `backend/api/WS_PROTOCOL.md` for the WebSocket
progress protocol). This doc is about *which* calls an agent can make on its
own judgment, and how to make them safely.

## venv discovery

Resolve the interpreter relative to the repo root, never assume a path:

- Windows: `venv/Scripts/python.exe`
- POSIX: `venv/bin/python`

```
venv/Scripts/python.exe examples/api/health_and_schema.py
```

## Base URL

Everything is mounted under `/api/v1` (confirmed in `backend/main.py`), e.g.
`http://localhost:8000/api/v1/health` — not `/health`, not `/api/health`.

## Read-only endpoints — safe to call anytime

These only read state and are safe for an agent to call without asking:

- `GET /health`
- `GET /models/current`
- `GET /images` (gallery listing, `skip`/`limit` pagination) and
  `GET /images/{image_id}`
- `GET /images/{image_id}/audio/peaks`, `/audio/analysis`,
  `/audio/spectrogram.png` (CPU only; the first view of an item writes a
  small bounded cache under `cache/media_analysis/`);
  their query defaults and limits are `GET /schema/media-analysis-defaults`
- `GET /schema/generation-defaults`, `/schema/training-defaults`,
  `/schema/tagger-training-defaults`, `/schema/style-training-defaults`,
  `/schema/vae-training-defaults`
- `GET /generation/status`
- `GET /training/active`

## State-changing operations — need explicit owner sanction

Do not call these unless the repo owner has explicitly asked for it in the
current task:

- `POST /generate/txt2img|img2img|inpaint` — heavy, GPU-mutating, writes to
  `gallery.db` and `outputs/`.
- `POST /models/load` — swaps the loaded pipeline, GPU-mutating.
- `POST /system/restart-backend` — kills and relaunches the backend process.
- `POST /training/runs/{id}/start` — spawns a GPU-resident subprocess and
  mutates `training.db` and disk state.

### Register video datasets

Create the dataset with `POST /datasets` and index it with `POST /datasets/{dataset_id}/scan`.
WebM and the other supported video containers are registered directly. Animated GIF and WebP are
registered as video at their original paths. A full scan updates existing animated WebP image rows
in place and retains their captions. Static GIF and WebP are image items.
The clip loader uses the recorded frame delays when resampling an animation to a fixed training FPS.

## Dry-run convention

The scripts in `examples/api/` default to **dry-run**: they print the exact
method/URL/headers/body they would send instead of sending it, and require
an explicit `--no-dry-run` flag to actually perform a state-changing
operation. Follow this convention in any ad-hoc test script you write —
default to printing the request, require an explicit opt-in to fire it.

## Polling after a restart

After `POST /system/restart-backend`, the process exits and relaunches; the
old HTTP connection will drop.

1. Poll `GET /health` in a loop until it responds again.
2. **Re-check `GET /models/current`** once health is up — the backend may
   auto-load a previously active model in the background, which can race a
   manual `/models/load` call issued right after restart. Confirm the
   currently loaded model matches what you expect before proceeding, rather
   than assuming your own load call "won".

## Progress streaming

For anything beyond a one-shot status poll (e.g. watching a generation or
training run step-by-step), use the WebSocket protocol documented in
`backend/api/WS_PROTOCOL.md` rather than tight-polling `/generation/status`.

## Restart checks and GPU validation windows

Use a minimal representative temporary dataset for restart-path checks, preferably
in a dedicated verification run or derived config. Retain architecture/topology,
source weights and named optimizer ownership, preserve the original config and
subset manifest, and restore the original dataset/settings before production
resume. Subset-only updates do not establish production restoration. Agent image
inspection still requires current general rating and path admission.

When another implementation pass is likely to need GPU acceptance, keep the
explicitly authorized run stopped across the implementation/verification cycle.
Complete the batch, then resume once under the original settings and confirm
finite actual updates and complete optimizer restoration. Do not send another
start after an accepted or unknown request without diagnosing its outcome.


Choose follow-up timing from the current phase, observed work/rate and comparable
job durations. Schedule near predicted completion, adjust the estimate as the
phase changes, and back off if nothing actionable changed. Do not use a fixed
five-minute interval as the generic waiting policy; minimize redundant checks.
