# MOSS plain native IO migration API and UI

Date: 2026-10-19. Branch: `codex/moss-image`. Base: `a335fb95`.

## Delivered contract

The previously offline explicit conversion is available from a stopped/completed
MOSS Full run and its training monitor. It writes a new model below
`<run>/exports/native_io/<job_id>/model/`, preserving the source checkpoint,
optimizer, run configuration and deployed <PRIVATE_PATH> weights. The result requires a new
training run with a fresh optimizer. Central initialization and optional teacher
regression remain approximate; held-out error is not official quality acceptance.

| REST path under `/api/v1` | Contract |
|---|---|
| GET `/schema/moss-native-io-defaults` | SSOT `MOSS_NATIVE_IO_DEFAULTS`: null checkpoint/manifest/ridge, one CPU thread |
| POST `/training/runs/{run_id}/native-io` | 202, new UUID job; optional checkpoint basename, paired manifest/ridge, CPU threads 1..64 |
| GET `/training/runs/{run_id}/native-io` | Persistent state, exact process identity/liveness, phase/count, source/output/error |
| POST `/training/runs/{run_id}/native-io/cancel` | Required observed `job_id`; stale IDs refuse with 409; cooperative cancellation |

Example central conversion body: `{}`. Example calibrated body:

```json
{"checkpoint":"run_step_000001.safetensors","calibration_manifest":"<PRIVATE_PATH>","ridge":0.001,"cpu_threads":1}
```

The checkpoint must belong to this run and have complete state/optimizer markers.
Only a flat legacy MOSS spatial bridge executing on the target native grid is
accepted. Saved parent/U-Net/refiner, folded target-channel, grid transport,
exposure-noise, FP8 Full, Schedule-Free and already-plain sources refuse. Actual
loader/calibration validation still occurs in the worker and can produce a failed
job without publishing a successful result. Manifest/ridge must be paired; no
calibration defaults are invented. The versioned manifest and fitting boundary
remain described in the [calibration audit](MOSS_IMAGE_NATIVE_IO_CALIBRATION_2026_10.md).

## Process lifecycle and UI

A hidden venv subprocess receives an argv list, thread limits and UTF-8 IO. Each
job retains request/status/launcher identity documents, a cooperative cancel
marker and a log. PID plus creation time prevents PID-reuse mistakes; a surviving
actual child keeps the run locked after launcher exit. Recovery works with an
empty in-memory registry. Unverifiable liveness is `unknown` and blocks mutations;
terminal status alone does not release a still-live process. No unrelated process
is scanned or killed. Status replacement retries bounded transient Windows reader
locks. Linked export/job directories are refused.

Resume, deletion, PUT/PATCH/reload configuration and existing inference export
refuse while migration is active or its process cannot be verified as exited.
The UI loads SSOT defaults, preserves nullable and partial ridge drafts, polls
progress and locks resume/delete/export. Generation/request sequences ignore old
responses, StrictMode replay and unmounted/run-changed work. An uncertain POST
outcome remains locked until status recovery. Cancellation binds the ID observed
by the user; a delayed cancel cannot stop a newer job. Cancellation after final
artifact publication does not relabel a successful result as cancelled.

## Verification and limits

Machine evidence: data/moss_native_io_api_cpu_2026-10.json（非公開証跡）.

- 167 unique CPU cases passed: 116 API/calibration/MOSS-and-Ming-export cases,
  plus 51 existing training-start/config/schema/null-training cases.
- Actual ASGI with temporary SQLite and real venv workers: central and calibrated
  export, reload, unchanged source checksum/parent Torch RNG, cooperative cancel,
  persistent identity recovery and mutation guards.
- Explicit `-m py_compile`: 9 changed Python files; 10 real module imports with
  CUDA initialization stubs; final CUDA state was uninitialized.
- Frontend contract/hook harness: 131 passed, including 24 new migration cases.
  The first combined launch omitted existing JSON fixture environment variables
  (115 pass, 2 file-load failures); the corrected invocation passed all 131.
- UI source/API/default/lifecycle/error/cancel review completed. Type-check exit
  0, zero diagnostics, and production build exit 0 in isolated
  `<PRIVATE_PATH>`.
  All five changed frontend files match that build snapshot by SHA256. The first
  C-drive build had type-check 0 but failed Next 14 cross-drive dependency
  resolution; the D-drive isolated retry used the same source and dependencies.
- No live browser/server acceptance, official-weight quality or GPU compute
  acceptance is claimed. No server was started/restarted or deployment changed.

## Development CUDA incident

The first job bootstrap imported `api.moss_native_io_job` before installing Torch
CPU guards. `api/__init__.py` eagerly imports routes. In the second initial batch,
two completion workers initialized CUDA and failed their final assertions. The
first batch instead failed Windows status-file replacement; its CUDA state was
not measured, and cancelled workers had the same unsafe bootstrap. Thus this
milestone cannot be described as wholly GPU untouched. All six initial worker
identities were verified exited using PID plus creation time, without a GPU query;
the machine record retains these checks and both failing batch counts.

The bootstrap utility now lives in `core.utils.cpu_job_status`, with no Torch,
API or model imports. A fresh-process import fence verifies early cancellation
before any of those packages can import. An explicit RuntimeError refuses CUDA
initialization even under `python -O`; successful fixed workers record
`cuda_initialized: false` only after checking. Fixed batches passed 66 then 69
cases, followed by the 116-case final regression. This documents the incident and
repair, not a retrospective claim that the initial workers were CPU-only.

Public migration controls are now implemented. Named optimizer moment migration,
saved-topology conversion, native-codec adapter/ReLoRA/Control/refiner acceptance,
learned vision/reference training and the wider official-weight option/quality
matrix remain outstanding.


Training follow-up: selected native-codec adapter/ReLoRA/Control and Full refiner
CPU acceptance is recorded in [MOSS_IMAGE_NATIVE_IO_TRAINING_2026_10.md](MOSS_IMAGE_NATIVE_IO_TRAINING_2026_10.md),
including the CPU storage-alignment repair. Pending statements above describe
this audit's original milestone.
