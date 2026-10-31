# Training monitor layout and architecture view

The monitor opens on Metrics so the loss chart is above the schedule/config
detail. Status, progress, current metrics and start/stop controls remain above
the tabs. Trainer notices start collapsed, retain a visible count and have a
bounded scroll area. A failed run's error remains visible. Dataset/concept
diagnostics are collapsed below the metric charts. Samples/debug latents stay
in the independent right pane; mobile keeps the stacked layout.

| View | Contents |
|---|---|
| Metrics (initial) | Existing resizable metric panes, loss first by the existing default preset; chart choices/sizes remain persisted; dataset/concept diagnostics fold below |
| Structure | Read-only saved run/checkpoint architecture; graph first, parameter/source/legend details collapsed; refreshed on demand |
| Schedules | Existing runtime timestep distribution and LR commands/triggers |
| Checkpoints | Run-detail-backed checkpoint list/downloads with refresh |
| Settings | Saved configuration and existing eligible export/materialization/rebind tools |

Panels stay mounted when hidden: changing tabs does not discard chart choices,
pending commands or tool state. Structure inspection is deferred until its first
visit, then retained. Tab keyboard navigation supports arrows/Home/End with
roving focus; each tab names its panel. Switching a view resets only that view's
scroll position. Each newly selected run opens on Metrics. No training command
is sent by changing a tab, viewing a structure or changing preview resolution.

## Structure source and ownership

| Component | Shared / individual | Reason |
|---|---|---|
| Saved run parameters | Existing getTrainingRunParams / getTrainingRun | Run-specific configuration, independent of generation model selection/defaults |
| Checkpoint inspection and topology validation | Existing inspectDiTRewiring / previewDiTRewiring APIs | Metadata/config/header and CPU plan inspection; no GPU model load or new endpoint |
| DiT/U-Net drawing and parameter summary | Shared DiTRewiringGraph / DiTParameterSummary | Same region, learned skip, convolution, full-rank fusion and storage semantics as the topology editor; compact presentation folds the legend/context below the graph |
| Temporal alignment | Shared temporalRewiringGrid | Retains the architecture's frame/token/padding contract |
| Run/checkpoint selection and preview grid | Individual trainingMonitorArchitecture helper | Training snapshot, resume source and saved base resolutions differ from generation geometry |
| Native transformer layout | Individual compact SVG from inspected streams | Shows verified block counts without inventing U-Net regions or cross-stream connectivity |
| Native SD/SDXL/Chimera U-Net and VAE | Individual conceptual stage SVG | These are not DiT token-region plans; do not invent detailed block counts |
| YuE2 | Individual Phase-A planner schematic | Training is planner LoRA; acoustic topology would describe the wrong trained component |

Full training resuming `latest` inspects the highest numeric-step primary full
checkpoint from a fresh run-detail read (the lightweight list can omit paths),
including native directory
bundles; explicit full resume sources are honored. LoRA/ReLoRA/Control inspect
the frozen/base artifact, never pretend an adapter file is a native model.
Configure mode uses the saved run spec; inheritance uses inspected checkpoint
topology, with the saved topology snapshot as fallback when no artifact topology
is present. An architecture mismatch is reported rather than drawn.

The display is a **snapshot**, not live tensor telemetry or a per-parameter
trainability map. Refresh reads newer checkpoint/config information; it does not
edit it. Image previews use the run's saved base resolutions, not generation
defaults; actual buckets/crops can differ. Temporal previews use inspected
native geometry. Missing dimensions leave explicit region descriptions instead
of fabricating a grid. Missing/unreadable source or invalid topology shows an
error and retry. Model inspection/plan requests are aborted on run changes,
refresh/unmount; late responses cannot replace the selected run's structure.

Checkpoint reads refresh on tab entry or explicit refresh, because the lightweight
run list omits checkpoint paths. Late/aborted requests cannot overwrite another run.

Only optional AbortSignal arguments were added to existing frontend API helpers;
REST payloads, OpenAPI, backend code and all generation/training defaults remain
unchanged. Server/training lifecycle controls are unchanged.

## Verification (2026-10-24)

| Check | Result |
|---|---|
| Frontend contracts | 76 passed, 0 failed (65 existing + 11 monitor/checkpoint cases) |
| Type-check | Exit 0, 0 diagnostics |
| Isolated Next production build | Exit 0, normal lint/type gates enabled |
| Source review | API URLs/payloads/defaults unchanged; start/stop/delete/export/sample command handlers unchanged after line-ending normalization |
| Existing API, CPU only | Real run185: Anima Hybrid U-Net, 28 main blocks, one region/residual bypass; saved 1024px preview validates |
| Authenticated browser | All five tabs checked; latest checkpoint step042000 is displayed; Metrics retains both existing pane selections |
| Structure placement | At 1440×900, graph bounds y535–679px, scroll 0; at 390×844, y643–707px, scroll 0; default626×966 also fits (y600–709px) |
| Resolution preview | Saved 1024/1280 values produce 4096/6400 base tokens; no training setting/command is changed |
| Production continuity | run185 worker9380/23384 retained; step advances beyond42108, finite loss, parameter digest unchanged; no stop/start or server restart |

Tests cover numeric full-checkpoint selection, an omitted lightweight checkpoint
list, adapter/base separation, configuration/inheritance precedence, saved
resolution/parent and temporal geometry, API signal propagation, native
VAE/U-Net/planner coverage, identity/config errors, keyboard tab navigation,
late-response cancellation and retry. Partial checkpoint metadata failures keep
available training downloads and expose refresh/retry.

Browser checks used actual saved run/checkpoint metadata and existing CPU plan
validation. Loss and the complete structure diagram are visible without an
initial scroll at the checked sizes. Parameter/source/legend details remain
available below the graph. Viewport overrides were reset after responsive
checks. Local screenshots and raw receipts are retained under
`local/training-monitor-layout/`; isolated source/config/log snapshots are kept
under `tmp/training-monitor-layout-frontend/`. GPU execution and training output
quality were outside this frontend change.

## Dataset resets and epoch lines (2026-10-28)

The [epoch presentation specification](TRAINING_MONITOR_EPOCHS.md) separates current-dataset counters from confirmed reset segments and keeps coincident epoch/resume markers visible. This follow-up adds optional metrics metadata; the original verification above remains historical.

## Debug dataset identity (2026-11-01)

The debug information card identifies the displayed sample by dataset name and
ID, and lists dataset counts for the effective batch. Names are captured when
the worker prepares its datasets; later renames do not rewrite saved history.
Online Danbooru samples are labeled separately.

The common trainer records ordered dataset identities after shape filtering and
publishes a small `.source.json` beside each changed debug `.pt`. Its file size
and modification time bind it to that save, including repeated steps after
resume. This adds no tensor operations. Metadata failures are logged without
interrupting training. Only selected visualization requests read the sidecar;
the debug list polling path is unchanged.

Both visualization response modes expose optional `dataset_provenance`.
Missing, invalid or obsolete metadata displays **Not recorded in this save**;
captions never establish dataset identity. Existing dumps are not backfilled.
The backend must load the updated API, and new captures require a worker started
with this code. Updating files does not modify an already running worker.

CPU sidecar/media tests (30), frontend contracts (131), TypeScript checking and
the isolated production build pass. Changed Python files compile and import
with CUDA uninitialized. Verification uses synthetic tensors; browser and live
worker capture acceptance remain separate from these checks.

## Source links and annotation editing (2026-11-01)

New debug provenance also records each sample's exact `image_path`. The shown
sample resolves through `GET /datasets/{dataset_id}/source-item` using its
dataset unique ID and saved path. A missing/replaced dataset or ambiguous item
cannot silently select another source. Older dumps without paths remain
explicitly unavailable. The media link uses the indexed media endpoint; JSON
and TXT buttons open the frontend editor for the current indexed source.

`GET/PUT /datasets/{dataset_id}/items/{item_id}/annotations` expose the two
conventional sibling sidecars. Missing files are initialized from indexed tags
for editing, then created only on Save. The JSON editor preserves other fields;
TXT saves update the identified JSON tag field. JSON edits also update existing
indexed caption fields that actually changed. Newly added arbitrary JSON
metadata is retained in the file. Duplicate JSON keys, non-finite values,
ambiguous tag captions, removal of indexed fields and unsafe paths are refused.
Files are limited to 1 MiB each.

Saving updates JSON, TXT, DB tags/categories/statistics and dataset revision
before reporting success. A revision token covers exact sidecar bytes, dataset
identity, source path and indexed captions, preventing stale editor overwrites.
Caption transactions share a process lock; the editor reserves SQLite's writer
before its revision check. Existing sidecar snapshots compensate file or DB
failures. This is an exception-safe operation, not a power-loss-safe multi-file
filesystem transaction. Outside tools do not participate in these locks.

The editor keeps a draft on save failure, requires discard before close/reload,
and prevents closing or duplicate submission while saving. Pending reads abort
on unmount/source changes and late responses cannot replace another source.
Opening or editing the source does not rewrite debug history or captions already
loaded by a running worker. Backend activation and a new worker are still
required to begin recording source paths. No training/server lifecycle command
is part of this feature.

Verification: 82 CPU tests pass across annotation editing, provenance, caption
transactions and media contracts; final endpoint/transaction checks pass 40
tests, with an additional exact-path preservation check. Frontend contracts pass
137 tests; TypeScript reports zero diagnostics and the isolated production build
exits 0. Six changed Python files compile and four modules import with CUDA
uninitialized. Tests use synthetic data; browser and live-worker acceptance are
not claimed.
