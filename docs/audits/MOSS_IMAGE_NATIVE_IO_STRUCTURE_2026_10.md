# Saved MOSS structure through plain codec conversion

Date: 2026-10-19. Branch: `codex/moss-image`.

## Behavior

Offline legacy spatial-bridge conversion now preserves learned residual,
gated and hybrid U-Net parameters. Only patch input/readout and existing global
summary input projections are replaced, as in the original approximate central
seed conversion. The U-Net declaration is rebased to the new native input config;
regions, operators, preservation gates, hybrid module layout and initialization
lineage remain intact. Shared Parameter objects retain identity in memory and
serialized values remain equal. This does not promise equality to the legacy
network: discarded codec halos/output bias/noise covariance remain approximate.

A compatible Full local refiner retains every FP32 parameter, width, prediction
clock, normalization and operating target codec. Its source identity/alignment
digest and topology feature signature are rebound to plain native IO. The new
manifest describes the current weights. Historical resize records retain their
original hashes in `moss_native_io_migration.structure.source_refiner`, rather
than rewriting past hashes to the new contract. The target manifest and both
native configs/topologies are recorded alongside it. Migration receipts describe
initialization history; later explicit training/resize does not rewrite it.

Calibration fits teacher input embeddings/global K/V/Q, then fits the plain
readout against the teacher **base prediction before the refiner**. Final
held-out metrics still compare complete predictions including the preserved
refiner. This avoids training the refiner correction into the base and applying
it again. There is no guaranteed held-out improvement or automatic quality gate.
Any calibration failure/cancellation restores original input/head/bridge modules,
native config/codec attributes, global projections, U-Net declaration, hybrid
declaration and refiner spec/manifest, including their original object identities.

The existing versioned REST migration job and training-monitor controls accept
these saved structures. No request fields/defaults were added. Output remains a
new model directory, source checkpoints/run files remain intact, and a fresh
optimizer is required. Parent token IO, bridge hidden-grid/grid transport,
exposure-noise and folded target IO still need separate conversion work. No
source optimizer is relabelled as compatible with the new parameters.

## Verification scope

CPU tests exercise real checkpoint export/reload, dense generation and metadata,
base-only calibration targets, shared parameter identity/value preservation,
transactional cancellation after rebasing, archived resize history, corruption
refusal, actual ASGI/CPU-worker completion, packed source preservation and new
Full/Qwen/EMA/MNT/GAS partition continuation. The companion JSON records final
commands/results and development failures separately.

Imports use the repository virtualenv and CUDA-init stubs. Physical GPU transfer,
VRAM/performance, official-weight reconstruction/quality and interactive browser
acceptance remain pending. No backend/frontend server was started or restarted.


Final acceptance: **180/180 CPU cases passed** in one invocation, with no
skips/failures. This includes **27 new structured conversion cases**. The
changed/new Python files compiled, real imports succeeded and CUDA remained
uninitialized in the parent and actual public workers. Frontend contracts
**25/25**, isolated type-check and production build passed (exit0).

The companion record（非公開証跡） preserves
the runner, exact suites, source hashes, build report and all development runs.
Early fixture failures were corrected: missing mask/receipt keys, comparing a
hybrid declaration to the wrong preexisting object, tuple/list JSON comparison,
manual checkpoint exports without complete training companions, and an INT8
export destination outside its owning run. Product refusals and numeric bounds
were retained.
