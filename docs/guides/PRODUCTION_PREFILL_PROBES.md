# Executable production-prefill acceptance probes

The CPU preparation below was followed by physical Anima validation in one production pause. See the [GPU audit](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md) for quiet speed, VRAM, numerical-guard failure and deterministic controls, main adoption and production recovery. See the [plan](../decisions/PRODUCTION_PREFILL_PROBE_PLAN.md),
[CPU acceptance](../audits/PRODUCTION_PREFILL_PROBE_PREP_2026_10_25.md) and
[seven-category GPU queue](../decisions/PRODUCTION_PREFILL_GPU_QUEUE.md).

## Ownership

| Component | Shared or individual owner | Reason / boundary |
|---|---|---|
| Isolated model/config/optimizer wiring | Existing `probe_training_startup_gpu.py`, optional extension | Reuse real constructor, training runner, named-state loading and isolated DB/output policy. Historical callers keep their original baseline path. This is a probe, not a server or training API. |
| Baseline binding and five switches | `prefill_probe_support.py` | Compile committed `train`, `encode_image`, `encode_caption` and `encode_captions_batched` with committed encoder-reuse globals. Assert common residency/preprocessing/Anima dependencies have not drifted. Restore method/instance patches on exit. Baseline `338624748` is fixed. |
| Scalar metadata snapshot | `freeze_prefill_metadata.py` | Freeze only the selected item metadata, reject class-bearing pickle payloads and changing sources, and preserve original/current SHA. Probe extensions bypass mutable production metadata caches. No dataset image/model is opened by this tool. |
| Anima real-weight profiles | `probe_prefill_gpu.py` delegates to the shared harness | Run185-specific constructor and 942-state contract. No claim that all registered architecture/method combinations have physical acceptance. |
| Synthetic key/layout/cleanup | `probe_prefill_microcases.py` | Reuse actual upload/fingerprint/decode helpers for layouts, singleton views, mutation, fallback, weak references and decoder failure/early close. CPU upload checks are simulations/fallbacks; CUDA is explicit. |
| Shared SDXL ownership | Existing `probe_initial_prefill_residency.py` | Reuse six success/error/cancel cases including resident trained TE2. This is a tiny synthetic ownership check, not official SDXL quality or speed. |
| Scheduling and collection | `run_prefill_gpu_batch.py` / `collect_prefill_gpu.py` | Sequential fresh-output execution and strict receipt gates. These tools have no production stop/start/restart operations. |

## Fixed comparisons

| Profile | Committed old methods/cache | Candidate workload log | File decode lookahead | FP32 host input key |
|---|---|---|---|---|
| baseline | Yes | No | No | No |
| telemetry | No | Yes | No | No |
| decode | No | Yes | Yes | No |
| key | No | Yes | No | Yes |
| combined | No | Yes | Yes | Yes |

There are seven categories and **13 fixed subprocesses**: five diagnostic
profiles, three alternating quiet baseline/combined pairs, one key/cleanup
microprobe and one shared-ownership probe. One old/old diagnostic repeat is
conditional when learned weight hashes differ. This makes the repetitions in
the existing queue explicit; it does not add another model/option matrix.

Diagnostic passes hash actual staged VAE pixels, geometry, encoded payloads,
CPU/CUDA/Python/NumPy RNG and train inputs. They verify initial weights/moments,
two updates and all final learned tensors against one saved baseline reference.
The VAE-entry observation does not enable REPA or change training settings.
The collector requires current general-only metadata/path admission and matching
image bytes, actual decode/key-use counters, 942 restored/0 fresh logs, CNN
epsilon 1e-10 /194 FP32 evidence and checked moment parking.

Quiet passes omit heavy payload hashing and full checkpoint save/comparison.
Their raw inclusive prefill and first-update host times supply the median speed
table. Diagnostic times cannot enter that table. First-update time starts at
the harness entry clock after its small wrapper import; it is a matched-subset
probe measurement, not a production full-dataset restart claim.

Host operation durations overlap; do not add them into critical-path time.
CUDA events measure the current stream's elapsed span, including host enqueue
and idle gaps, and are read after the measured run. They are not kernel-only
profiling or a sum across streams. Allocator peaks, whole-driver samples and
sampled process RSS have separate fields. Driver samples include resident
backend/display clients. Process exit and synthetic allocator-zero checks are
distinct release evidence.

Independent backward differences require an old/old comparison. Learned weights
and floating optimizer storage use max-absolute/RMS limits of twice the observed
old/old error, with floors 1e-7/1e-9. Raw integer optimizer codes are retained as
information; they are not dequantized moment differences. Group/step counters
remain exact. These short tests do not establish long-run quality superiority.

When the independent max gate fails, the collector keeps that failure explicit.
A bounded alternative requires three source/input/RNG/start-state-bound
baseline/telemetry/restored controls with deterministic backward and bitwise
equality of all learned weights and optimizer storage. The original default-
backward RMS gate still applies; neither its floor nor the max factor increases.
Without this exact control evidence, a failed max gate still rejects the result.
The audit records the actual failed gate and these controls; production
determinism flags and quiet timing flags were not changed.

## Planning-cache isolation

The later [derived-plan restore candidate](STARTUP_PLAN_RESTORE.md) is suppressed
in every prefill profile. Current receipts require
`planning_cache_suppressed=true`; missing proof is rejected. Source hashes also
include the shared planning-cache module. Historical CPU preparation receipts
describe their recorded earlier source and do not approve this new composition.
Planning reuse has a separate [physical queue](../decisions/STARTUP_PLAN_RESTORE_GPU_QUEUE.md)
which was executed in the same authorized pause; the audit separates its cold/warm timings from prefill.

## Commands and evidence

Use the main checkout's venv and substitute explicit private paths. Register
the evidence, metadata and output roots in the shared inventory before writes.
Keep settings, source, logs and all images. Each invocation requires a fresh
output/report path and preserves earlier failed attempts.

```powershell
venv/Scripts/python.exe tools/freeze_prefill_metadata.py --manifest <SOURCE_MANIFEST> --fixture <GENERAL_FIXTURE> --output <FRESH_SCALAR_SNAPSHOT>
venv/Scripts/python.exe tools/run_prefill_gpu_batch.py --owner-root <MAIN> --evidence <EVIDENCE> --output <FRESH_PLAN>
venv/Scripts/python.exe tools/run_prefill_gpu_batch.py --owner-root <MAIN> --evidence <CPU_EVIDENCE> --output <FRESH_CPU_DRY_RUN> --cpu-dry-run
```

Copy the snapshot's `metadata-sources.json` into the evidence directory, keeping
its referenced snapshot files underneath that directory. Refreshing a changed
source requires the explicit `--refresh-current-metadata` flag and records both
SHAs. This does not authorize image reading or replace current API admission.
CPU dry runs reuse saved config and scalar fixtures, stop before model
construction, stub CUDA and run synthetic micro/ownership cases; they are not
GPU or production-update evidence.

The private evidence schema uses `initial-private.json` (saved run/config),
`original-config.yaml`, `general-fixture-private.json` (item/dataset/path/image
SHA records) and the frozen subset `metadata-sources.json`. Physical execution
also requires fresh `production-protected.json` with the exact stopped step,
params/sample/config SHA and protected file hashes, plus
`production-config-original.yaml`. Old completed recovery directories containing
`resume-request.json` are refused. The original production YAML/params/sample
must be preserved outside derived probe settings.

Only in a later authorized GPU window:

```powershell
venv/Scripts/python.exe tools/run_prefill_gpu_batch.py --owner-root <MAIN> --evidence <FRESH_PROTECTED_EVIDENCE> --output <FRESH_GPU_BATCH> --execute
venv/Scripts/python.exe tools/collect_prefill_gpu.py --batch <FRESH_GPU_BATCH>/batch.json --output <FRESH_REPORT>.json
```

Physical admission refuses active training/generation, stale protected steps,
changed params/sample/YAML/source hashes, mutable/outside metadata snapshots,
unregistered output roots and dirty backend/tool sources. Every child rechecks
API idleness. Coordinate any other GPU users before the window; this tool does
not stop them. Cancellation terminates only its own probe process tree and
keeps its receipt/log. It never resumes production itself.

The collector writes JSON plus a Markdown timing/memory table. It rejects CPU
plans/dry runs, missing/duplicate cases, wrong alternating order, mismatched
source/state/fixtures, inactive switches, nonfinite data, failed parity and
unreleased synthetic allocations. Successful collection records measurements
and parity, not automatic production adoption. Review speed/memory results,
reconcile latest main safely, and perform the promised original full-data
resume/finite-update verification once after the whole authorized window.
