# Anima Global-Pass Decoupled KV (`global_kv_v1`) Step 0 / Step 1 Verification Audit

Date: 2026-12-07 / 2026-12-08. Design specification: [`ANIMA_PARTITION_GLOBAL_KV_DESIGN.md`](../guides/ANIMA_PARTITION_GLOBAL_KV_DESIGN.md).
All per-case synthetic prompts, generated visual grids, and raw JSON probe logs are retained exclusively in the gitignored local evidence workspace (`local/anima-global-kv-20261207/`, inventoried in `local/probe_inventory.json`). No production training run or checkpoint file was modified.

## 1. Step 0 Zero-Shot GPU Verification (Read-Only Step-524462 Checkpoint)

Using a read-only step-524462 `UNet6F16C6F+CNN256` checkpoint with synthetic general-rated evaluation cases (`case_a`, `case_b`), Step 0 compared existing `stagewise_v1` against zero-shot tile-complete global coupling at `2048x2048` (4 tiles) and `4096x4096` (16 tiles):

| Arm | Resolution / Tiles | Steps | Wall Time (s) | Peak Allocated (GiB) | Qualitative Outcome |
|---|---|---:|---:|---:|---|
| `stagewise_h0` | 2048x2048 (4 tiles) | 28 | 34.4 | 12.76 | Coherent single composition |
| `stagewise_h0` | 4096x4096 (16 tiles) | 24 | 131.0 | 12.45 | Structural collapse (128x128 middle RoPE extrapolation + 4x4 grid artifacts) |
| Zero-shot global KV only (`blend` / `concat`) | 2048x2048 (4 tiles) | 28 | 39–43 | 8.4 | 4 independent tile compositions (local residual stream unanchored) |
| Zero-shot `freq_split` anchor + global KV (`64x64` global) | 2048x2048 (4 tiles) | 28 | ~36 | 8.40 | Single unified composition; bilinear/sigma-shift mosaic texture |
| Zero-shot `freq_split` anchor + global KV (`64x64` global) | 4096x4096 (16 tiles) | 24 | 126.0 | 8.47 | Single unified composition without 4K RoPE collapse (-4.0 GiB vs Stagewise); unlearned mosaic remains |

## 2. Step 1 Static, CPU, and Frontend Verification

- **Backend compilation and GPU-free import**: `py_compile` passed on all modified/added Python files; CUDA-stubbed real imports (`api.routes`, `partition_global_kv`, `partition_training`, `partition_generation`, `anima_adapter`) passed with `torch.cuda.is_initialized() == False`; OpenAPI schema check confirmed `anima_partition_execution` includes `"global_kv"` and exposes `anima_global_kv_rank`, `anima_global_kv_max_tokens`, and `anima_global_kv_lr_factor` synced with `backend/api/param_defaults.py`.
- **CPU test suite**: `backend/tests/anima_global_kv_test.py` plus the four existing Anima stagewise/partition suites (`anima_stagewise_contract_test.py`, `anima_stagewise_test.py`, `anima_partition_generation_test.py`, `anima_partition_global_test.py`) passed **140/140** (0 failures), covering:
  - exact step-0 identity at zero init (hybrid + non-hybrid, FP32 + BF16),
  - immediate step-1 non-zero finite gradients on static and timestep-conditioned gates plus anchor/KV projections,
  - gradient checkpointing parity (`none` vs `standard` vs `cpu_offload`),
  - strict CFG conditional/unconditional row isolation,
  - `stagewise -> global_kv` metadata transition, named optimizer group preservation plus dedicated `anima_global_kv` LR group, and `AnimaPartitionExecutor` execution.
- **Frontend verification** (isolated working copy without disrupting the serving `.next` directory):
  - `type-check`: exit 0 (0 diagnostics).
  - `build` (`node scripts/verify.cjs --build`): exit 0.
  - `npm run test:contracts`: **154/154** passed (0 failures).

## 3. Step 1 Part A: Matched Training Speed & VRAM Benchmark (Zero CPU Offload)

Measured on RTX 6000 Ada (48 GiB) with FP32 DiT master weights, BF16 autocast compute, `gradient_checkpoint_mode="standard"` on all 28 blocks, FlashAttention, `fused_norm` (`fusion_scope`), and **zero CPU offload**:

| Mode | Batch | Resolution | Tiles | Median Step (s) | Global Pass (s) | Peak Allocated (GiB) | Peak Reserved (GiB) | `dit_failed` |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `stagewise` | 4 | 2048x2048 | 4 | 9.374 | 0.000 | 29.066 | 30.760 | `{}` |
| `global_kv` | 4 | 2048x2048 | 4 | 10.181 | 0.300 | **26.701** | **27.170** | `{}` |
| `stagewise` | 1 | 4096x4096 | 16 | 10.602 | 0.000 | 28.058 | 29.270 | `{}` |
| `global_kv` | 1 | 4096x4096 | 16 | 11.671 | 0.121 | **21.404** | **21.584** | `{}` |
| `global_kv` | 4 | 4096x4096 | 16 | 41.456 | 0.314 | **26.748** | **27.348** | `{}` |

Key findings:
- Peak allocated VRAM at `4096x4096` batch 4 (`26.748 GiB`) is within **+0.047 GiB** of `2048x2048` batch 4 (`26.701 GiB`) across 4x canvas area, confirming true $O(\text{tile}) + O(1)$ memory scaling without CPU offload.
- The fixed-budget (`max_tokens=2304`) global pass takes `0.121–0.314 s` (<3% of step time) and maintains zero `fused_norm` kernel fallbacks across all 169,920 forward / 80,160 backward DiT calls.

## 4. Diagnostic Findings and Step 1b Architectural Refinement

An initial 120-step frozen-backbone probe with static gates and unshifted uniform sigma stalled at `anchor_gate_rms = 0.00486` and `kv_gate_rms = 0.00887`, failing to unify tiles. Two targeted GPU diagnostics identified three concrete root causes:

1. **Dead KV blocks on `CNN256` fine layers**: `Attention.forward` returns early on `spatial_operator = cnn_attention` blocks (`0–5`, `22–27`), so 4 of the initial 9 `kv_blocks` (`0, 3, 24, 26`) never executed on `UNet6F16C6F+CNN256`, while fine layers had zero spatial anchors.
2. **High-sigma concentration and static-gate cancellation**: On `case_a`, the low-frequency (`32x32`) velocity MSE gap between coherent `stagewise_v1` and independent tiles was `0.00013` at `sigma=0.15` vs `0.00878` at `sigma=0.92` and `0.04361` at `sigma=0.97` (335x larger; 31% of total MSE). Static gates received opposing gradients across low vs high sigma.
3. **`sigma_global <-> sigma` feature basis shift**: At block 11, raw `g_aligned` vs `low_tile` had 41–51% relative L2 discrepancy (`cos = 0.86–0.93`), so uniform raw `delta` injection increased MSE monotonically unless adapted by a learned projection.

Refinement applied to `global_kv_v1` (`8,460,432` params / `32.3 MiB` FP32):
- Moved `DEFAULT_KV_BLOCKS` to `(6, 8, 10, 12, 14, 16, 18, 20, 21)` (all 9 live on coarse self-attention blocks).
- Expanded `DEFAULT_ANCHOR_BLOCKS` to `(3, 6, 11, 16, 21, 24)` (covering fine entry/exit CNN blocks as well as coarse middle blocks).
- Added zero-initialized AdaLN timestep-conditioned gates (`emb_B_T_D`) to both `SpatialGlobalAnchor` and `DecoupledGlobalKV`, plus a dual-stream (`g_aligned` + `low_tile`) FiLM bottleneck inside `SpatialGlobalAnchor`.

## 5. Step 1b Isolated Convergence and Generalization Probe

Training **only** `anima_global_kv` (backbone frozen in BF16, FP32 coupling weights, `shift=3.0` sigma sampling, `lr=1.5e-3`, 20% null-caption rows) on 4 synthetic `2048x2048` teacher latents (`case_a`–`case_d`) while evaluating on a **completely unseen** 5th case (`case_unseen`):

| Checkpoint / Step | Unseen `s95` Full MSE | Unseen `s95` Low-32 MSE | Unseen `s15` Full MSE | `s95` Anchor Gate RMS | `s95` KV Gate RMS |
|---|---:|---:|---:|---:|---:|
| `stagewise_v1` reference | 0.10652 | 0.04234 | 0.34826 | — | — |
| `global_kv_v1` Step 0 (independent tiles) | 0.12880 | 0.05999 | 0.35026 | 0.0000 | 0.0000 |
| `global_kv_v1` Step 30 | 0.11870 | 0.05039 | 0.35229 | 0.0802 | 0.6466 |
| `global_kv_v1` Step 60 | **0.11670** | **0.04859** | 0.35470 | 0.1126 | 0.7686 |
| `global_kv_v1` Step 120 | 0.11859 | 0.05038 | 0.35761 | 0.2082 | 0.7766 |
| `global_kv_v1` Step 240 | 0.12511 | 0.05801 | 0.35066 | 0.1160 | 0.7444 |

- Within **60 updates**, `global_kv_v1` closed **65%** of the unseen `sigma=0.95` low-frequency MSE gap toward `stagewise_v1` (`0.05999 -> 0.04859` vs `0.04234`) while leaving `sigma=0.15` MSE intact (`0.35026 -> 0.35066` at step 240). Beyond step 60, repeating only 4 training images caused expected small-set overfitting on the held-out metric.
- Post-adaptation `2048x2048` generation (`41.4–50.8 s`, `9.16–9.30 GiB` peak allocated):
  - With `halo=8`, all three evaluated cases (`case_a`, `case_b`, and **unseen `case_unseen`**) unified into a single coherent composition without the Step 0b mosaic artifact; on `case_unseen`, `global_kv_v1` (`halo=8`) eliminated the center seam visible in the `stagewise_h0` reference.
- Post-adaptation `4096x4096` generation (16 tiles, `halo=0`, 24 steps):
  - Completed in `128.0–129.0 s` at **`9.21–9.23 GiB`** peak allocated VRAM (-3.2 GiB vs `stagewise_h0`'s `12.45 GiB`) without 4K middle-RoPE structural collapse. Full seamless 4K tile unification remains a Step 2 full-dataset multi-resolution training gate (since Step 1b trained only on 4 `2048x2048` images with a frozen backbone).

## 6. Readiness Assessment for Step 2 (Production Migration)

Step 1 verification gates are satisfied. Before migrating a production run:
1. Restart the backend via `POST /api/v1/system/restart-backend` when no training run is active so the running process picks up `global_kv_v1`.
2. Preserve the existing checkpoint and all 942 named optimizer entries; launch with `anima_partition_execution="global_kv"`, `anima_stagewise_position_scale=0.0`, `dit_partition_mode="tile_budget"` (with `full_frame_mix` active), and `anima_global_kv_lr_factor` scaled so the coupling LR starts around `1e-4`–`3e-4` (e.g., `lr_factor = 200`–`400` when `unet_lr = 7e-7`).
3. Verify the first live checkpoint read-back and multi-resolution (`1024²`, `2048²`, `4096²`) generation quality on real dataset updates.
