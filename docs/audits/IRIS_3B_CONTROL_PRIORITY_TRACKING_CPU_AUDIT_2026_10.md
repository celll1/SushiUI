# Iris Control priority and owned parameter tracking CPU audit

2026-10-11. Extends the [real-worker audit](IRIS_3B_REFERENCE_CONTROL_WORKER_CPU_AUDIT_2026_10.md).

## Changes

Control main runner now forwards param_tracking, param_tracking_interval and
priority_training to the shared train call. The tracker previously selected the
frozen RGB transformer and omitted the trained Control network. Iris Control
now tracks its branch and any selected dense decoder, excluding frozen RGB and
Vision. Other architectures keep their existing component selection.

Branch update norm and cumulative drift use dedicated extra-metric names,
registered as param_change with independent param_update/param_drift scales.
Existing DB storage, API extra definitions and frontend catalog render them
without new columns. Frozen RGB columns remain empty for these Control runs.
TensorBoard receives branch tags. The API type accepts nullable structured caption/tag entries; edit restoration
converts those entries to equivalent caption/tag shorthand rather than JSON
literals that would match no caption. The UI explains tracking ownership and waits
for schema defaults before enabling the checkbox; static tracker defaults are
removed. Priority's existing API null default now lives in TRAINING_DEFAULTS.
The census includes this previously omitted field: 387 rows, 286 CPU-partial,
5 GPU-partial, 3 shared-notification, 86 foreign, 1 input-nonapplicable and
6 refusal-tested rows. Historical 386-row receipts precede this addition.

## Stop boundary discovered by the real worker

A public stop after step4 could be noticed while preparing the next, unprocessed
batch. The handler added one to that batch's cursor and skipped the normal item
on latest restart. BaseTrainer now records the step at batch entry and retains
that batch when no MNT step has advanced. Existing mid-MNT ownership/state
contracts remain separate; this is a batch-entry stop correction.

## Implementation table

| Surface | Receipt scope | Remaining boundary |
|---|---|---|
| Runner configuration | Actual API/YAML/main passes nondefault tracker interval2 and inline priority multiplier2 | Other values and legacy CLI paths |
| Priority execution | Selected DB captions and two actual RGB images; repeated red-fox caption item then blue-dog caption item | Tag/grouping/crop and epoch-driven combinations |
| Stop/latest restart | Real manager/worker, stop4 and finish6; next normal input retained | Uninterrupted loss/RNG equivalence separate |
| Tracking ownership | Standard/LLLite × decoder off/on × native/reference; branch + optional TE1 | Official-weight CPU RAM/GPU costs |
| Metrics | Positive branch update/drift at2/4/6, optional TE1; DB/API family and scale definitions | Owner browser rendering/build/type-check |
| Defaults/UI | Central defaults and same disabled behavior; tracking description and schema-load guard | Owner frontend acceptance |

## Verification

The first fixture run failed before continuation: captions existed as sidecars
but were absent from the selected DatasetCaption rows; MNT step expectations
also needed the real two-forward-per-batch accounting (8 failures, 107.56s).
After correcting those fixtures, all8 cases exposed the batch-entry stop cursor
defect at final input verification (8 failures, 314.13s). Post-cursor regression passed 135 tests and 6 subtests in 64.88s, including
reference Control continuation, shared batch paths, ledger plans, diagnostics,
snapshot independence, periodic training and request defaults. After the cursor fix, native4 cases passed in the 317.67s eight-case run;
reference4 reached the correct normal suffix but exposed a test guard that
incorrectly required every worker to consume dataset references. The guard now
checks the expected per-worker plan: referenced priority prefix versus a
reference-free normal suffix. All4 reference cases passed in160.95s. These
8 verified scenarios include24 successful real worker launches. All parent and
child runs kept CUDA uninitialized. Final syntax-only TS/TSX parsing, OpenAPI
YAML parsing, 387-row census generation/check and git diff --check passed. The earlier
shared regression passed89 tests plus6 subtests in11.49s before the cursor edit.

Changed backend modules use py_compile and API-first real imports with CUDA
triggers stubbed. Child bootstraps import the real runner. No server is started,
stopped or restarted. Frontend static review covers API types, serialized fields,
central defaults/loading, restore paths, error handling and dynamic metric
family/scale/preset resolution. Build/type-check remain owner-run.

Priority epoch batch-count estimates still start with physical items rather than
the repeated plan. This receipt uses explicit total_steps; broader epoch/crop
accounting and strict content/window acceptance remain pending. CPU tracker
FP16 snapshots require host RAM proportional to selected trainable components
and restart their reference at each worker launch, matching the existing tracker
contract. Full/LoRA/ReLoRA reference real-worker, live TCP/WebSocket and broad
official-weight GPU acceptance remain pending.
