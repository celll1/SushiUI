# MOSS Full/ReLoRA partition streaming — CPU acceptance

Date: 2026-10-18. Branch: `codex/moss-image`. Previous head: `9086637a`.

## Implementation table

| Surface | Implemented behavior | Acceptance boundary |
|---|---|---|
| Selection | Existing partition enable + blocks_to_swap; H2D-only false for Full/ReLoRA | No new API fields/defaults; OpenAPI Full example, public create/read/edit/YAML |
| Full weights | Stream device views while original trainable Parameters and accumulated gradients remain CPU-resident | CPU-compatible AdamW/Adafactor; FP32/BF16 numerical oracles |
| Full updates | Per-use autograd proxy returns gradients synchronously to the stable CPU leaf; conventional optimizer steps after complete accumulation | 2/4 tiles, 1/2 slots, two AdamW updates with GAS2; all input/model gradients vs resident execution |
| ReLoRA | Frozen CPU Linear merge targets stream; factors and structural leaves stay resident | Existing FP32 ownership/materialization and merge/reset contract; CPU merge refresh and pending continuation |
| Cache | Invalidate root-call residency after host updates/merges, keeping fixed slot allocations | Active invalidation refused; next acquire sees changed host master |
| Topology | Native/residual/gated/parent/hybrid, compressed encoder replay, nested and anisotropic | Same block checkpoint phase distinction as frozen streaming; no early tile updates |
| Residency | Managed CPU leaf identity persists through functional calls and temporary freeze; unmanaged weights use existing phase moves | No streamed trainable Parameter is rebound to a GPU slot |
| Artifacts | Original Full/LoRA state layouts retained; forward wrappers restore on cleanup | Full save or cumulative ReLoRA adapter reload matches prediction; source file hash unchanged |
| Runtime policy | `moss-partition-stream-v1`, host-gradients or merge-refresh, root invalidation and gradient-return policy | Corrupt policy refused before updates; actual Qwen/GAS/MNT continuation, Full EMA and PNG previews |
| AMP preload | Header-only MOSS recognition exempts conventional streaming from fused FP16 refusal | Constructor boundary only; actual FP16 CUDA AMP acceptance remains pending |
| Unchanged limits | Full-frame mutable streaming keeps fused/GAS1 restrictions; LoRA/Control H2D-only route remains available | Refiner/depth streaming combinations, real CUDA and further option cross-products remain open |

## Full gradient ownership

Oracles compare streamed and resident models under identical tile plans; local-attention partitions are not asserted equal to dense full-canvas attention.

Releasing a mutable GPU slot after one tile's fused update changes the weight
seen by remaining tiles. Holding it until the shared leaf finishes accumulation
can exhaust a bounded ring. The Full path keeps the original Parameter on CPU
and uses a stateless functional call with a temporary device view. A custom
identity transfer edge returns each use's gradient to that same CPU leaf; it
saves no device weight in its autograd context. Checkpoint replay reacquires
the weight view. Gradients from every tile/use accumulate before the conventional
optimizer step. Slot release waits for block backward, not for a per-leaf update.

Functional substitution is scoped and exception-safe. The original module
parameter objects return after every call, including checkpoint early-stop.
Host ownership is snapshotted at initialization, so a temporary requires_grad
freeze cannot rebind a CPU master to a device slot. Gradient copies are synchronous
and cost host memory/bandwidth; this prioritizes correctness over overlap.

The shared transfer engine invalidates only idle cached values and retains slot
storage. Root calls invalidate after host optimizer/merge changes, including tile
replay. The engine's D2H counters describe **weight writeback only**; zero weight
writeback does not mean zero Full gradient traffic to CPU. CPU weight, gradient
and optimizer-state memory still scale with trained parameter count. Root-forward completion and backward completion wait for pending H2D reads before optimizer, merge or EMA can rewrite a CPU master; the forward fence also covers unused SLG-prefetch targets.

## ReLoRA and continuation

ReLoRA's streamed Linear bases stay frozen during loss backward. Merge utilities
already move factors to the target weight device, so streamed CPU targets receive
complete FP32 deltas. The next root call reloads merged values rather than stale
slot caches. Factors/structural optimizer ownership, cumulative original-base
export, exact merged-base companion and pending-gradient restoration retain
their existing layouts. Model-specific method identity is derived from the actual
trainer before topology validation; the shared LoRA fallback cannot misclassify
ReLoRA's partition transfer policy.

The CPU receipt（非公開証跡） records accepted
final suites, source hashes and limits. Transfers are emulated on CPU slots with
CUDA initialization stubbed. These tests prove numerical/update/ownership and
artifact behavior, not physical DMA ordering, CUDA memory peaks, speed or quality.
Full EMA and preview tests are distinct from unexhausted ReLoRA EMA combinations.
Owner frontend semantic build/typecheck and interactive acceptance remain open.

Remaining work includes real CUDA acceptance, official-weight Full/ReLoRA runs,
refiner/depth streaming compositions, caption-only ownership variants and other
optimizer/codec/adapter cross-products. No GPU was queried or used in this audit.

Accepted final CPU evidence: **282 passed, 34 CUDA cases skipped**. New scope: 72 gradient/update oracles, 16 actual packed/floating Full/ReLoRA continuation/generation cases and 21 public/preview/ownership/ordering boundaries. Compatibility: 173 passed, with 12 unittest subtests reported separately. Exploratory and repeated runs are excluded. Node contracts: 54 passed; TS/TSX syntax: 13 files. Changed Python compiles and all 10 changed production modules plus API routes import with CUDA untouched. All 53 checked defaults agree; no defaults changed. The census remains 406 top-level defaults / 446 rows, including 14 pending/refused and 89 shared-but-unexhausted entries. Main rewiring/Anima has no changes after the integrated d7f753be base.

Follow-up: depth/refiner streaming composition is implemented in [MOSS_IMAGE_DEPTH_STREAMING_2026_10.md](MOSS_IMAGE_DEPTH_STREAMING_2026_10.md); the earlier acceptance counts above retain their original scope.
