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

## Remaining acceptance

G1 is not complete: full loss/CFG survey integration, checkpoint declaration,
generation dispatch and condition-composition coverage remain. API/frontend
exposure and admission must follow the finished execution contract. No real
checkpoint was loaded, no GPU probe was run, and production configuration and
processes were not changed during this implementation stage. G0/G2/G3 remain
pending; no speed, VRAM or quality improvement is claimed.
