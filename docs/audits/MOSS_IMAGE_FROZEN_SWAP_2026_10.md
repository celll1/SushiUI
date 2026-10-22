# MOSS frozen training block streaming — CPU acceptance

Date: 2026-10-18. Branch: `codex/moss-image`. Previous head: `20f293aa`.

## Implementation table

| Surface | Implemented behavior | Evidence / limit |
|---|---|---|
| Existing API | `blocks_to_swap`, `block_swap_h2d_only`, ring/pinned controls | Existing defaults unchanged; OpenAPI example and public create/read/edit/YAML |
| Ownership | Stream frozen joint parameters/buffers; all trainable adapter, structural, Control and TE leaves remain resident | Managed tensor identities exclude optimizer leaves; frozen masters/codes unchanged and no D2H |
| Optimizer | Conventional backward/step, including GAS/MNT and EMA | Actual LoRA/Control optimizer and pending-gradient continuation; mutable mode unchanged |
| Partition replay | Explicit block forward/recompute contexts distinguish tile prefix replay from block backward | 1/2 slots, FP32/BF16, full-frame/partition output and every input/model gradient vs resident execution |
| Topology | Native, residual, gated, parent, hybrid, compressed encoder replay, nested and anisotropic | 72 numerical cases; actual trainer matrix covers native/gated/parent/recomputed hybrid |
| Runtime contract | `moss-frozen-training-swap-v1` ownership/backward policy | Strict replay recipe; changed ownership refused before updates |
| UI | H2D-only selectable for MOSS LoRA/Control; stale state cleared for Full/ReLoRA | Preset/request contracts and static state/default/error/cancel review; owner build separate |
| Limits | CUDA required in production, checkpointing required, tail blocks always checkpoint | CPU tests emulate transfers; actual CUDA stream/timing acceptance pending |
| Remaining | Full/ReLoRA mutable partition transfer; training depth/refiner combinations; other option cross-products | Existing refusals stay explicit; no GPU memory/performance or quality claim |

## Why frozen streaming has a separate update contract

The mutable conductor keeps a block slot active until its fused optimizer update
has completed, then writes the changed bundle to CPU. A shared block used by
multiple tiles cannot release its slot while waiting for all leaf contributions;
reusing that contract can exhaust a bounded ring before the whole loss backward
finishes. This change does not hide that Full/ReLoRA problem behind early updates.
It adds the missing frozen-base route: trainable leaves never enter streamed
bundles, so frozen block backward completion can release a clean slot without
waiting for optimizer accumulation. The existing shared transfer engine owns
copy ordering and CPU masters; it performs no dirty writeback on this path.

An outer tile checkpoint re-executes a complete prefix while an autograd graph
is active. Graph-task identity alone therefore cannot decide that each block
must retain its slot. Explicit per-block checkpoint contexts mark the initial
forward phase (including tile-prefix replay) and the actual block recomputation.
Only the latter holds a slot through block backward. ContextVar state restores
on errors; abort releases held clean slots. Parent/gated/hybrid structural modules
remain outside the streamed joint bundles. Immutable base identity and exact
resume ownership remain intact.

Topology resolution now passes its SSOT-resolved mode into feature validation;
omitted default `inherit` no longer rejects equipped gated Control before the
resolved mode is written into the config. Mutable and other-architecture guards
retain their previous boundaries.

## Verification scope

The CPU receipt（非公開証跡） records final accepted
suites, source hashes and counts. CPU tests use the real conductor and transfer
engine with device requests mapped to CPU slots and CUDA streams stubbed. They
prove pointer ownership, slot reuse, gradients, accumulation/EMA and continuation;
they do not prove CUDA DMA ordering, physical pinned allocation, peak memory,
throughput, convergence or official-weight image quality. No GPU was queried or
used. Frontend semantic build/typecheck and interactive acceptance remain with
the owner.

Full/ReLoRA mutable partitions remain required work: they need deferred update
and multi-use gradient/fence handling rather than updating a shared weight after
one tile. Training-depth/refiner streaming combinations and further optimizer,
codec and adapter-algorithm cross-products remain unexhausted.


The compatibility run exposed two existing GradScaler test-stub failures.
Executing the committed `20f293aa` optimizer method against that stub reproduces
both missing `use_fused_backward` failures. The fixture now initializes the same
internal fused-state flags as the real constructor; no scaler refusal was relaxed.
The new conventional-path switch requires the conductor flag to be exactly True.

Accepted final CPU evidence: **479 passed, 40 CUDA cases skipped**. New scope: 72 slot oracles, 35 actual training/preview/recipe cases and 12 public/ownership boundaries. Compatibility: 360 passed. Exploratory and repeated runs are excluded. Node contracts: 53 passed; TS/TSX syntax: 13 files. Changed Python sources compile; all 9 changed production modules plus API routes import with CUDA untouched. All 53 checked defaults agree, with no default changes. The census remains 406 top-level defaults / 446 rows; pending/refused rows decrease from 15 to 14, with 89 shared-but-unexhausted rows unchanged. Main rewiring/Anima files have no changes after the integrated d7f753be base.

Follow-up: Full/ReLoRA partitions now use host-gradient or merge-refreshed conventional streaming; the earlier partition refusal is superseded by [the partition streaming audit](MOSS_IMAGE_PARTITION_STREAMING_2026_10.md). Historical evidence above is unchanged.

The subsequent [FP8 frozen-swap audit](MOSS_IMAGE_FP8_SWAP_2026_10.md) corrects
the Control checkpoint-copying pattern in this integration helper and reruns the
non-FP8 continuation matrix with mandatory loaded-adapter proof. The earlier
Control helper results alone did not establish checkpoint continuation.