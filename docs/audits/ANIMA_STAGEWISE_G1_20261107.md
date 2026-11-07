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

## Remaining acceptance

G1 is not complete: checkpoint declaration, generation dispatch and
condition-composition coverage remain. API/frontend
exposure and admission must follow the finished execution contract. No real
checkpoint was loaded, no GPU probe was run, and production configuration and
processes were not changed during this implementation stage. G0/G2/G3 remain
pending; no speed, VRAM or quality improvement is claimed.
