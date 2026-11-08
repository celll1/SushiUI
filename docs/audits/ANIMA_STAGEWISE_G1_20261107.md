# Anima stagewise CPU implementation — 2026-11-07

The [design](../guides/ANIMA_PARTITION_STAGEWISE_DESIGN.md) and
[handoff](../plans/ANIMA_PARTITION_STAGEWISE_HANDOFF.md) define acceptance.
This record tracks implementation evidence; it does not authorize production.

## Hidden-stream execution and gradient handoff

The native residual runtime now exposes an internal block-range seam. Legacy
execution retains its previous loop. A stagewise owner keeps fine-entry graphs,
assembles their outputs, executes the complete middle region globally, and
consumes each fine-exit loss graph immediately. It accumulates gradients for
the middle output, compressed skips, and shared hidden/text/timestep conditions
before differentiating their original graphs. Parameters are not updated here.

The middle stage includes the existing full-grid down/up boundary modules,
adaptive detail gate and optional compact CNN. Its returned cut tensor is on
the restored fine grid. Consequently, its gradient buffer is a full-grid tensor;
the design's quarter-grid estimate for this cut is not an implemented memory
bound. GPU admission and measured peak accounting must use the actual cut.

The primitive currently supports one native 2x2 middle region, aligned zero-halo
tiles and retained skips. Parent/phase grids, teacher preservation and skip
encoder replay are explicitly refused by this primitive. None is needed by the
target topology. Legacy execution and checkpoint loading remain unchanged.

CPU checks cover two/four tiles, compact CNN on/off and block checkpointing
on/off. Outputs match the retained reference exactly; parameter and shared
input gradients match within FP32 accumulation tolerances. Additional checks
establish exact one-tile parity with the pre-existing native hybrid path,
one global coarse execution, per-tile fine execution and geometry rejection.
The primitive suite passes 15 cases. The initial combined primitive, hybrid
and partition-generation suite passed 37 cases before the seven added checks.
Compilation and real backend imports pass with CUDA uninitialized.

## Image loss and CFG survey

The private native model entry can now return an image-stage owner, including
the ordinary output head. The partition loss executor differentiates suffix
losses immediately and then propagates the accumulated gradients through the
middle, entries and shared conditioning. GradScaler scales the suffix loss
once; the transported gradients are already scaled. Optimizer and clipping
remain outside the partition executor.

CFG replay surveys selected primary/counterpart rows through the suffix and
head only. It reuses the current middle result and the existing full-canvas
penalty derivative. Pair selection, conditional dropout, jitter and diagnostics
retain their shared batch draws. The survey explicitly restores mixed precision
around its suffix calls. Legacy expanded survey canvases are not allocated in
the stagewise path.

The focused CPU suite passes 41 cases, including FP32 owner with BF16 compute,
zero/partial/all selected CFG pairs and off/aligned/mismatch jitter. FP32
gradients use elementwise tolerances; BF16 comparisons additionally require
finite gradients and less than 2% relative L2 error per gradient tensor.
The preceding combined regression passed 102 cases before the nine additional
BF16 image-loss cases. Compilation and real imports leave CUDA uninitialized.

Multi-rank reduction, stochastic CFG survey modules, joint latent-target
training and guidance-target teachers are explicitly refused by this private
execution path pending their own ports; they are not silently disabled.

## Checkpoint, generation and composition acceptance

The parameter-free `stagewise_v1` declaration records the retained entry graph,
fixed-position encoding and coefficient in checkpoint metadata. Loading restores
it before weights are assigned. Existing global-summary and learned-position
tensors remain readable and writable, but their branches are bypassed in this
architecture. Enabling it adds no named optimizer parameters. A synthetic saved
optimizer restores by name in reversed parameter order with no fresh state.

Generation executes the same shared middle once per model call and each fine
stage per tile. Full-frame generation uses the native full-frame path with the
same optional fixed positions. Cancellation is checked before every native block.
Zero position coefficient returns the original hidden tensor; nonzero positions
agree exactly on full-frame/crop overlaps in FP32 and BF16. No production
coefficient has been selected.

Public sampler CPU tests exercise txt2img, img2img and inpaint with LoRA, native
LLLite, style transfer and reference guidance together in FP32/BF16. Spatial
execution ownership also survives checkpoint replay: gradients with LLLite match
an independently retained, non-checkpointed reference. These tests establish
composition and cleanup on synthetic inputs, not official-weight GPU acceptance.
Anima's existing native LLLite capability remains the control boundary; arbitrary
external ControlNet formats are not made interchangeable by this executor.

The seven-file regression suite passes 180 cases. An additional 28-block case
passes with a real, reduced-width LLM adapter and adaptive detail gate: shared
conditioner/input gradients match the retained reference, weights and optimizer
state remain unchanged throughout backward, and the following single optimizer
step projects all 32 constrained middle matrices exactly once. Active CFG-cap
and reconstruction-loss primitive comparisons are included. FP32 comparisons
use `rtol=3e-4, atol=2e-6`; BF16 additionally requires finite gradients and less
than 2% relative L2 error per tensor. These are numerical tolerances, not a
bitwise-equivalence claim or permission to enable otherwise unsupported losses.

New request fields, saved YAML, presets and frontend state agree with the central
defaults and OpenAPI. `anima_partition_execution=stagewise` is opt-in;
`anima_stagewise_position_scale=0` is the control. Whole-model compilation and
new legacy learned-position creation are refused for this graph-assembly path;
regional pointwise fusion remains supported. The retained-entry method is the
only shipped method; entry recomputation remains deferred.

Frontend static contract tests pass all 153 cases. The isolated type-check and
production build both exit successfully; the serving build directory is not
used. Browser interaction has not been tested. Backend compilation and real
imports succeed with CUDA uninitialized. The selected regression files have no
remaining failures; this is not a claim that the entire repository suite passes.

Admission now isolates the stagewise architecture and expanded CFG row count,
uses full-canvas geometry, and reserves three additional full-grid cut/gradient
buffers on top of pending parameter gradients. This is conservative cold
admission, not a calibrated peak model. G2 must measure its actual offload,
transfer and timing behavior. The full-grid cut described above differs from
the design's quarter-grid boundary estimate and can affect memory acceptance.

## Remaining gates and continuation

CPU G1 implementation and bounded acceptance are complete. G0/G2/G3 remain
pending; no speed, VRAM or quality improvement is claimed. No real checkpoint
was loaded, no GPU probe was run, and production configuration and processes
were not changed during this implementation stage.

The owner selected the complete earlier checkpoint bundle for continuation in
the existing run, superseding the handoff's undecided starting-weight/new-run
choice. A later production resume must explicitly select this bundle rather
than the newer checkpoint. Preserve the complete state before admission and
restore every compatible named moment. Dataset-order admission and original
experiment-reference checks still apply; an older bundle is not permission to
reset its cursor, history or optimizer silently. Subsequent resource and
continuation checks are recorded in the [G2 follow-up](ANIMA_STAGEWISE_G2_20261108.md).
The owner later clarified that long-term quality evaluation is their
responsibility and is not an agent-imposed production restart gate.
