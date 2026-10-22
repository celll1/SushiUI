# Block swap

## Current implementation

All weight streaming uses `offload_transfer_engine.py`.

| Path | Policy | Writeback |
|---|---|---|
| Generation explicit block loops | `FrozenSequentialTransferEngine` | none |
| Generation hook units | `FrozenModuleOffloadConductor` / `FrozenBranchedLayerOffloadConductor` | none |
| Frozen-base/LoRA FLUX.2 | `FrozenLruTransferEngine` | none |
| Mutable training blocks | `MutableLruTransferEngine` through `LayerOffloadConductor` | after fused update or Iris region host-gradient collection |
| SenseNova branch bundles | `MutableLruTransferEngine` through `BranchedLayerOffloadConductor` | method-aware |

The mutable path is wired for Iris-3B, Z-Image, Anima, Lens, Ideogram 4, MiniT2I,
Krea 2, FLUX.2, LTX-2.3, MiniMax-H3, ACE-Step 1.5, and SenseNova. MiniMax-H3
supports LoRA only; its quantized base and trainable adapters are packed in
separate dtype planes. SenseNova keys each physical layer by MoT branch: LoRA
streams frozen base bundles while adapters stay resident, and full fine-tuning
writes updated bundles back. Its phase evictor may additionally manage the
layers left resident by block swap.

MOSS generation combines phase offload with immutable joint-block streaming through
`FrozenModuleOffloadConductor`. It installs after LoRA/structural adapters and
cleans up before adapter rollback, covering all four image operations and
native/gated/parent and learned hybrid grids. Hybrid corrections remain resident
in immutable generation and mutable training streaming. CUDA and a count below native depth are required;
zero is a no-op. Official SFT 1024px/50-step generation with 32 swapped blocks
produced the resident PNG hash; the text-encoder phase still sets whole-run peak
memory. See `docs/audits/MOSS_IMAGE_GPU_GENERATION_2026_10.md`.
Other supported generation architectures use the common immutable engine.
SD1.5/SDXL stream top-level U-Net stages;
Krea 2 and ACE-Step stream their native block/layer lists; SenseNova streams
branch-qualified MoT layers; MiniMax Music 3 independently streams its AR and
flow stages. The other generation backends retain their explicit-loop drivers,
which use the same immutable transfer engine underneath.

Iris streams its native trunk followed by the Pixel head; shared modulation cores
stay resident. Full and additive packed-base CPU transport/replay ownership is
verified; physical CUDA acceptance remains pending. Iris fused optimizer groups
use separate resident/streamed ownership and backward-graph participation; CPU
AdamW full/LoRA save/resume is verified. Iris hybrid swap remains refused; see
`docs/guides/IRIS_3B_DESIGN.md`.

## Required settings

- `blocks_to_swap > 0`;
- `gradient_checkpointing = true` for mutable training;
- a fused-backward optimizer or fused optimizer groups, except Iris region training;
- `block_swap_ring_size >= 1` (`2` is the default).

Iris native/residual region training instead uses a conventional CPU-capable
optimizer with zero groups and host managed-gradient accumulation. Native
folded BlockSkip composes with that region path; weights remain fixed through
its full/middle passes. Extra host buffers and blocking copies are required.
Physical CUDA acceptance remains pending; see the Iris design receipts.

SenseNova requires ring size 2 or greater because a mixed-token decoder call
can use both branch bundles of one physical layer simultaneously.
Its generation conductor fixes the ring at exactly two slots; its mutable
training conductor accepts larger rings.

The architecture setup refuses mutable swap without checkpointing. Optimizer
setup retains the fused-update restrictions outside the Iris host-accumulated
region path.

Mutable release tracks graph-task leaf participation and completed accumulation
before accepting cleared gradients as optimizer completion. Leaf nodes are
captured before device rebinding; unused leaves do not delay release. Frozen
branch bases also wait for resident adapters. Prefetch is deferred while all slots
remain active. Anima binds its internal checkpoint replay to weight reacquisition
and checkpoints every swapped tail block even when a native prefix limit is set.
Its partition path and EMA still require Block Swap disabled.

Dense Full training on LTX and the staged H3 path leaves swappable blocks on CPU
at initial load through `training/model_staging.py`; only resident blocks and
non-block weights move to the training device before adapter construction.
The conductor still captures ownership after adapters set trainability.

Shared encoder-refill main-model moves preserve mutable CPU masters through
`training/mutable_model_residency.py`. Parking releases idle GPU slots; restoring
moves only unmanaged weights and recreates the slots. Moving the whole module
with `.to(cuda)` would detach managed parameters from their CPU master views.

With `use_pinned_memory=false`, contiguous CPU block tensors are borrowed as
master segments instead of copied into packed planes. This avoids duplicating a
dense checkpoint in RAM, but submits a transfer per tensor rather than per dtype.
Pinned or noncontiguous sources retain the packed path. Memory-mapped source
files remain unchanged after dirty writeback (verified with safetensors).

The same layout helper backs frozen hook conductors and forward-only block
offload. Initial placement keeps streamed Linear weights/sidecars on CPU and
moves only the other block tensors to the device. The H2D-only path respects
`use_pinned_memory`; disabling it no longer creates pinned copies implicitly.

## Ordering invariants

- CPU masters are persistent and never alias another block.
- GPU slots are fixed and separated by dtype.
- H2D waits on prior slot work; compute waits only on the requested block event.
- Initial forward eviction is clean and has no D2H.
- Recompute eviction waits until the fused optimizer update is visible on the
  compute stream, then performs D2H.
- Checkpoint save calls `flush()` before reading model state.
- OOM recovery abandons active slots explicitly before retry.

Activation dispatch is independent. `LayerOffloadConductor` does not maintain a
second activation arena, so saved tensors are considered only once by
`ActivationDispatcher`.

Validation and exact commands are recorded in
`docs/audits/UNIFIED_OFFLOAD_TRANSFER_VALIDATION_2026-09.md`.

### Unused host cache at lifecycle boundaries

`host_cache.release_unused_host_cache()` releases unused pinned staging buffers
when a model is replaced, before a training process takes the GPU, and through
the debug release API. It does not run on every step or evict live buffers.
Uninitialized CUDA is left untouched. The installed Torch uses the private
CUDA fallback; newer releases use the public accelerator API.
Device `empty_cache()` alone leaves this host cache intact
([PyTorch allocator documentation](https://docs.pytorch.org/devlogs/eager/2026-08-09-pinned-memory-allocator/)).
Four CPU compatibility cases and a real CUDA test verified unused 128MiB
reclamation while preserving a live 1MiB buffer and its contents.
The debug inspection API reports deduplicated CPU storage bytes and pinned
allocator statistics without tensor contents. In an official FLUX generation
followed by Ming Layer restoration, live CPU storage returned to 25,272MiB
and unused pinned cache to zero, while process RSS stayed around 28–30GiB
instead of the cold-load 4.65GiB. These fixes do not explain that remaining
native/allocator retention; its investigation is still open.

A subsequent tiny-model replacement removed Ming's 24.91GiB mapped weights
and reduced visible CPU storage to 2,034MiB, but RSS remained 26.35GiB.
Windows CRT `_heapmin` did not improve the real model-switch measurement;
the prototype was removed. A separate 2GiB CPU tensor allocation returned
almost all RSS after deletion, so general CPU allocation alone does not
reproduce the retention. The underlying native owner is still unproven.
API restart recovered RAM. Subsequent official FLUX visual verification ran
in an isolated process; after its normal exit, backend RSS was 4.65GiB and
system available RAM was 59.52GiB. Process isolation avoided leaving these
verification allocations in the serving backend; it is not a fix for the
unresolved in-process model-switch retention.

### MOSS joint blocks

MOSS uses the mutable conductor after Full/LoRA preparation and after freezing
the backbone for Control. Swapped tail blocks always use non-reentrant
checkpointing, independently of the requested resident prefix. Preview and
encoder-refill residency preserve CPU masters through the shared residency
helper; closed conductors no longer force checkpointing or intercept moves.

Native, parent-token, plain residual and learned hybrid U-Net grids are supported.
Hybrid corrections remain resident; GPU/CPU saved skips are supported and
compressed-skip replay is refused before weight loading and conductor allocation.
Output
preservation with gated teacher replay remains refused: repeated use of the
same layer in one backward graph needs multi-use fence accounting. CUDA,
checkpointing, a fused-backward optimizer and GAS1 are required. EMA, optimizer
groups and H2D-only mode remain refused. Tiny actual CUDA probes cover packed
LoRA, FP32 Full/LoRA/Control/ReLoRA, paired Full VAE swap, pinned/ring1/2,
previews and uninterrupted-versus-resumed weights. Official-weight throughput
remains pending; see `docs/audits/MOSS_IMAGE_PUBLIC_TRAINING_2026_10.md`.


### MOSS frozen training mode

MOSS LoRA/Control can select `block_swap_h2d_only=true`. The existing bounded
transfer engine streams only frozen joint tensors; adapter/structural/Control/TE
trainable leaves stay resident and use the conventional optimizer. The mode
supports complete-coverage partitions, accumulation, MNT and EMA. Block-level
checkpoint contexts distinguish tile/encoder replay from actual block backward
recomputation, so a tile prefix does not hold every GPU slot active. Gated teacher
and compressed-skip encoder replay have CPU numerical acceptance on this mode.
Full/ReLoRA still use mutable writeback and refuse H2D-only. Refiner and training
depth combinations remain refused. CPU transfer emulation verifies ownership,
replay and numerical semantics; real CUDA transfer acceptance remains pending.
See `docs/audits/MOSS_IMAGE_FROZEN_SWAP_2026_10.md`.


MOSS Full/ReLoRA partitions now support conventional block streaming with
H2D-only false. Full retains stable CPU weight/gradient masters and requires
CPU-compatible AdamW/Adafactor; ReLoRA retains resident factors and refreshes CPU
merge targets before root calls. Complete accumulation precedes optimizer steps;
Full EMA, Qwen, GAS/MNT, artifacts and strict continuation have CPU acceptance.
Host RAM/gradient-transfer costs increase. Actual CUDA, refiner/depth compositions
and further ownership/optimizer combinations remain pending. See
[the CPU audit](../../../docs/audits/MOSS_IMAGE_PARTITION_STREAMING_2026_10.md).


### MOSS partition depth/refiner streaming follow-up

Conventional partition streaming also supports TREAD, stochastic depth and folded BlockSkip for Full/ReLoRA and frozen H2D-only LoRA; Full host-gradient streaming supports all three local-refiner update modes after full-canvas assembly. Control depth transforms and mutable fused streaming remain refused; real CUDA acceptance is pending. See `docs/audits/MOSS_IMAGE_DEPTH_STREAMING_2026_10.md` for CPU acceptance and the implementation table.


### MOSS full-frame conventional streaming

Full/ReLoRA select conventional streaming for AdamW, accumulation, EMA, depth transforms or a local refiner, as well as partition requests. Full host-gradient masters require AdamW/Adafactor; unchanged plain fused requests retain their path. Full-frame TREAD/stochastic/folded depth, H2D-only LoRA and all Full refiner modes are supported. Optional global summaries can train on the full canvas in Full/LoRA/ReLoRA/Control with strict saved dimensions/source/codec identity. Full-frame and partition continuation have distinct recipes. CPU acceptance and limits: `docs/audits/MOSS_IMAGE_FULL_FRAME_STREAMING_2026_10.md`.
