# MOSS selective optimizer warmstart

Date: 2026-10-19. Branch: `codex/moss-image`.

## Public contract

MOSS plain-codec conversion accepts `optimizer_state: fresh | shared`, backed by
`MOSS_NATIVE_IO_DEFAULTS` (default `fresh`). Shared writes a separate
`moss_optimizer_seed.pt` alongside the new model and exposes its path in job
status. The original model, optimizer, state files and run remain intact.

A **new resident MOSS Full run** explicitly selects that file through
`moss_optimizer_warmstart_path` (`TRAINING_DEFAULTS`, default empty). API
create/edit/GET, YAML, the actual trainer and UI presets/requests carry it.
Other methods/architectures reject an active path. The UI gates it to MOSS Full
and retains the served default for other requests. Ordinary AdamW or Transformers
Adafactor must be selected explicitly. Block Swap and Schedule-Free warmstart
are refused; other algorithms remain outside this transfer format.

This is moment-only initialization, not source-run continuation. The new run's
RNG, dataset position, scheduler, EMA and accumulation window start normally.
Source pending gradients are counted and discarded. Shared moments retain their
per-parameter ages, which are required for Adam bias correction and Adafactor's
time-dependent averaging. Current run learning rates and weight decay remain
current; moment semantics (betas/epsilon/AMSGrad/maximize, or Adafactor's averaging,
clipping and relative-step settings) must match.

## Ownership and validation

Names from actual saved optimizer groups are canonicalized across native
transformer aliases. Unchanged floating DiT/Qwen/refiner parameters may transfer.
Changed patch IO, removed legacy bridge parameters and global-summary K/V/Q
input projections reset even if shapes happen to agree. Other owners, including
an external REPA projector, are not imported. Refiner parked states with real
moments also transfer through their existing named schema; never-updated inactive
placeholders stay fresh. Duplicate names, unknown classes, missing names,
nonfinite moments, invalid ages and wrong moment/parameter shapes refuse.

The seed binds the plain codec, U-Net topology and refiner declaration, source
optimizer SHA, and initial parameter hashes for FP32/FP16/BF16. The converted
model's migration receipt binds the complete seed SHA. Target ownership may
select a subset; absent source records start fresh. Every selected entry and
optimizer plan is checked before any live optimizer state is replaced. A load
failure restores already-touched optimizers. No parameter weights or RNG are
changed by applying the seed.

A versioned initialization receipt is saved in Full checkpoints, runtime recipes
and generation/PNG provenance. Normal resume skips seed application and restores
its own optimizer/pending runtime. It therefore works after the original seed
file is removed. Historical receipts do not request a second application.

## Publication and cancellation

The seed is written to an owned temporary file, closed and hashed before the
converted model is published. The migration receipt records its filename, hash,
algorithm, available/removed records and discarded pending-gradient count. Failure
removes the new seed/temp/model fragments and preserves source files. Cancellation
is checked during seed writes. PyTorch ZIP finalization can replace the original
write exception with an unexpected-position error; the checked writer retains and
rethrows the original cancellation/error so the public worker reports the correct
terminal state. Publication retains the existing completed-result boundary.

## CPU acceptance and limits

Tests verify exact named moments, age, current LR/scheduler/RNG/weight preservation,
fresh IO states, an independent FP32 AdamW update, actual Full/Qwen/refiner/EMA/
partition MNT2/GAS3 pending continuation, missing-seed resume, parked-state schema,
corruption refusal, public venv CPU workers and API create/edit/YAML transport.
FP32/FP16/BF16 tests assert real optimizer-owned tensor dtypes, not just config
labels. FP16/BF16 coverage here is state initialization; end-to-end seeded training
and the independent update oracle use FP32. Physical GPU, mixed-precision update
quality, official-weight convergence/performance and other cross-products remain
pending. Exact source-run continuation across codec conversion is not implemented.
Parent/hidden-grid conversion and learned reference/vision remain broader work.

No server was started/restarted and no live browser or deployment was exercised.

## Verification results

The six-suite CPU regression passed 214 cases in one invocation. A final
precision initialization run passed 12 cases (26 deselected), including four
additional FP16 cases: 218 unique latest passing cases across the two reports.
The warmstart suite contains 38 cases. The guarded runner compiles all changed
Python files, imports the real API/trainer stack and asserts CUDA remains
uninitialized before and after execution.

Frontend source review covered defaults, API types, request gating, preset/YAML
transport, conversion state and cancellation paths. All 102 selected frontend
tests passed; isolated type-check and production build both exited 0.
OpenAPI parsing and whitespace validation passed. Browser/live-server validation
was not performed.

Machine-readable receipts and source hashes（非公開証跡）
include the exact guarded runner and verification report locations.

Final pre-commit rerun: all 38 warmstart cases passed in 59.86 seconds, exit 0;
the guarded runner again compiled the 16 changed Python files and imported
the API/trainer stack without initializing CUDA.


## Clean-head source extension, 2026-10-20

The same public shared-moment option also supports calibrated clean-head
conversion, with a clean-alignment contract and clean migration receipt binding.
The existing conservative IO reset set and new-run state rules remain unchanged.
See [clean acceptance](MOSS_IMAGE_CLEAN_OPTIMIZER_WARMSTART_2026_10.md).


## Fresh refiner ownership, 2026-10-20

An explicit first zero-output refiner attach can accompany a seed whose refiner
contract is empty. Compatible inactive base moments use the common parked schema
and can activate at a later joint-mode boundary; new refiner/IO owners stay fresh.
Existing codec/topology/inherited-refiner contracts remain strict. See
[ownership acceptance](MOSS_IMAGE_WARMSTART_REFINER_2026_10.md).
