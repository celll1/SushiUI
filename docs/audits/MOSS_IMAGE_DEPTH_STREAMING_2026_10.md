# MOSS depth/refiner partition streaming — CPU acceptance

Date: 2026-10-18. Branch: `codex/moss-image`. Previous head: `727f30da`.

## Implementation table

| Feature | Streaming behavior | Boundary |
|---|---|---|
| TREAD | Gather current joint-grid image rows and retain caption rows; checkpoint replay reacquires streamed weights | Conventional complete-coverage partitions only |
| Stochastic depth | Reuse immutable per-tile masks across teacher, encoder and backward replay | Control remains refused |
| Folded BlockSkip | Detached dense teacher values, middle-block gradients and existing U-Net structural surrogate | No mutable fused updates during tile accumulation |
| Full | CPU weight/gradient masters and conventional AdamW/Adafactor | CPU memory and synchronous gradient traffic remain |
| ReLoRA | Resident factors with merge-refreshed base slots | Existing FP32/materialization/export contract |
| LoRA | H2D-only immutable base slots and resident trainable leaves | Full-frame depth streaming remains refused |
| Full local refiner | Stitch all base predictions/restored features before one full-canvas correction | joint/refiner_only/base_only; host-gradient streaming only |
| Checkpoint contract | Existing immutable depth/U-Net plans plus stream ownership recipe | No new request fields or defaults |

Flat TREAD and folded middle checkpoints now use the same explicit forward/recompute
phase contexts as ordinary and U-Net blocks. Tile replay is a new forward and releases
its slots; actual block backward recomputation retains them until backward completes.
The shared trainer's early BlockSkip gate exempts only recognized MOSS packages with
an eligible conventional partition policy. Other architectures retain their gate.

CPU slots emulate device transfer. Numerical comparisons use identical tile plans
and random states, not dense full-canvas attention as a partition oracle. Physical
DMA ordering, GPU memory, AMP, speed and official-weight quality remain unverified.
Owner frontend semantic build/typecheck and interactive acceptance remain pending.

## Accepted evidence

CPU: **302 passed, 0 skipped**, with disjoint collected files and exploratory/repeated runs excluded. New scope: 24 FP32/BF16 depth output/all-gradient/two-update oracles; 12 packed Full/ReLoRA Qwen/GAS/MNT continuation and generation cases; six frozen-LoRA Qwen/EMA continuation cases; nine Full refiner mode/depth combinations with Qwen/EMA, pending gradients, PNG previews and checkpoint generation; six public create/read/edit/YAML cases; 18 refiner independent-tile FP32/BF16 output/all-input/all-parameter gradient oracles; four refusal boundaries. Compatibility: 223 passed. Node contracts: 44 passed; changed TSX syntax passed. All six changed backend modules and API routes import with CUDA untouched, and changed Python compiles. The 53 checked defaults agree; no defaults changed. The census remains 406 top-level defaults / 446 rows, including 14 pending/refused and 89 shared-but-unexhausted entries.

Machine-readable CPU receipt（非公開証跡） records final source/log hashes and remaining acceptance. Full-frame depth streaming and additional codec/optimizer/ownership cross-products remain future work.

Follow-up: full-frame conventional depth/refiner streaming and global summaries are implemented in [MOSS_IMAGE_FULL_FRAME_STREAMING_2026_10.md](MOSS_IMAGE_FULL_FRAME_STREAMING_2026_10.md). Earlier evidence above retains its original scope.
