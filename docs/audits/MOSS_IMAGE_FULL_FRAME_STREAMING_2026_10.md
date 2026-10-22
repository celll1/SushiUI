# MOSS whole-canvas conventional streaming — CPU acceptance

Date: 2026-10-18. Branch: `codex/moss-image`. Previous head: `0457e04a`.

## Implementation table

| Surface | Behavior | Boundary |
|---|---|---|
| Selection | Full/ReLoRA select conventional transfer for partitions, AdamW, accumulation, EMA, depth transforms or a refiner | Existing unadorned fused full-frame requests retain their path; no new request fields/defaults |
| Full | Stable CPU parameters and gradients, complete conventional updates | AdamW/Adafactor; CPU memory and synchronous gradient traffic remain |
| ReLoRA | Resident factors/structural leaves; invalidate cached CPU merge targets before use | Existing FP32 ownership, merged-base companion and cumulative original-base export |
| TREAD/stochastic/folded depth | Same immutable joint-grid plans and explicit recomputation phases in full-frame execution | Conventional Full/ReLoRA or H2D-only LoRA; Control remains refused |
| Local refiner | Full-canvas base prediction/features feed one correction | All three Full update modes; native and calibrated codec jobs are distinct evidence |
| Continuation | Separate `full_frame_block_swap` / `moss-full-stream-v1` recipe | Partition recipe stays unchanged; corrupt mode rejected before updates |
| Global summaries | Native full-canvas residual trains in Full/LoRA/ReLoRA/Control and retains source/codec-bound state | DiT ownership required except Control; dimensions and source identities remain strict |
| Public controls | Existing fields survive create/read/edit/YAML and UI restoration | UI global clipping advisory follows conventional selection; owner semantic build pending |
| Legacy fused transfer | Existing plain Adafactor/8-bit mutable requests retain per-leaf update behavior | Existing fused restrictions and topology refusals remain |

Full-frame training uses the ordinary model forward with block checkpointing. It
has no tile replay or stitching. Optional global summaries use the ordinary
full-canvas residual, preserving existing source/codec identities. Streamed/resident
comparisons use identical complete-canvas inputs and RNG states. Folded teacher
values and residual/hybrid structures retain their existing gradient contracts.

CPU slot emulation checks algebra, ownership, updates and artifacts. Physical CUDA
transfer/ordering, AMP, memory peaks, throughput and official-weight quality are
not established by these tests. Owner frontend semantic build/typecheck and
interactive acceptance remain pending. Further optimizer/ownership/adapter
cross-products and full-model acceptance are still open.

## Accepted evidence

CPU: **327 passed, 27 CUDA cases skipped**, using disjoint collected files; exploratory/repeated runs are excluded. New scope: 30 FP32/BF16 complete-canvas output/all-gradient/two-update oracles; 18 packed Full/ReLoRA Qwen/GAS/MNT continuation/generation cases; six frozen-LoRA depth/Qwen/EMA cases; nine native-codec Full refiner mode/depth jobs; 18 refiner all-input/all-parameter gradient oracles; six public depth create/edit/YAML cases; corrupt Full/ReLoRA transfer recipes; legacy/conventional selection and optimizer/ownership refusals; real Adafactor continuation; Full/ReLoRA PNG previews; three calibrated-codec refiner mode jobs; four whole-canvas global-summary method/Qwen/EMA continuation cases and four corresponding public API cases. **106 new-scope cases**. Compatibility: 221 passed. Node contracts: 45 passed; changed TSX syntax passed. All 8 changed backend modules plus API routes import with CUDA untouched, and changed Python compiles. All 53 checked defaults agree; no defaults changed. The census remains 406 top-level defaults / 446 rows, including 14 pending/refused and 89 shared-but-unexhausted entries.

Machine-readable receipt（非公開証跡） records source/log hashes, ownership and remaining acceptance.
