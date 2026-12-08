# Anima Global-Pass Decoupled KV (`global_kv_v1`) Step 2 Production Migration Audit

Date: 2026-12-08. Related documents:
- Design specification: [`ANIMA_PARTITION_GLOBAL_KV_DESIGN.md`](../guides/ANIMA_PARTITION_GLOBAL_KV_DESIGN.md)
- Step 0 / Step 1 verification audit: [`ANIMA_GLOBAL_KV_STEP1_20261207.md`](ANIMA_GLOBAL_KV_STEP1_20261207.md)

All raw configuration backups, probe metrics JSONs, and disposable verification artifacts stay in gitignored local storage inventoried in `local/probe_inventory.json`.

## 1. Automatic Coupling LR Convergence (`anima_global_kv_lr_decay_steps`)

To bridge newly initialized coupling weights (`anima_global_kv`, 123 tensors / 8.46M parameters) onto an already-trained backbone without leaving their learning rate permanently elevated:

- Added age-based geometric cosine convergence in `backend/core/training/lr_schedules.py` (`group_optimizer_age`, `log_cosine_converge_multiplier`, wired inside `build_lr_scheduler`).
- `AnimaFullParameterAdapter.arch_param_groups()` attaches `lr_converge_steps = anima_global_kv_lr_decay_steps` (default `4000`, `0` disables) and `lr_converge_target_ratio = anima_attn_mlp_lr_factor / anima_global_kv_lr_factor` to the `anima_global_kv` param group so it converges smoothly toward its nearest main DiT block component (`attn_mlp`).
- Because age is read directly from `optimizer.state[p]["step"]`:
  - Full-frame mix steps (where `anima_global_kv` receives `grad = None`) do not advance the decay clock.
  - Stop/resume restores the exact optimizer age with zero extra sidecar state and zero decay reset.
- Synced `anima_global_kv_lr_decay_steps` across `backend/api/param_defaults.py`, `backend/api/routes.py`, `backend/core/training/training_config.py`, `backend/core/models/anima/partition_global_kv.py`, `openapi.yaml`, and frontend `TrainingConfig`.
- Verification: `py_compile` and GPU-free imports passed; `backend/tests/anima_global_kv_test.py` passed **11/11** (including full-frame-skip age invariance, geometric midpoint check, maturity equality to `attn_mlp`, and resume persistence); existing `lr_schedules` tests passed **843** cases (28 pre-existing unrelated harness/sandbox-HTTP failures); frontend `type-check` (0 diagnostics), isolated `build` (exit 0), and `npm run test:contracts` (**154/154**) passed.

## 2. Resume Contract Refinement Discovered During Minimal Verification

The minimal restart-path verification run caught a missing transition rule in `backend/core/training/anima_experiments.py`:
- `AnimaExperiments` previously stamped `partition_contract["execution"]` only for `stagewise_v1` and rejected `stagewise_v1 -> global_kv_v1` transitions in `_compatible_contract`.
- Updated `AnimaExperiments` to stamp `anima_global_kv` execution metadata and permit sanctioned `local / stagewise_v1 -> global_kv_v1` (plus `full_frame_mix` / `token_threshold -> tile_budget`) transitions while keeping reference digest, target list, null drop rate, and MLP/CFG/jitter objective checks strict.
- Verified with `py_compile`, GPU-free import, and **59/59** tests across `anima_global_kv_test.py` and `anima_stagewise_contract_test.py`.

## 3. Minimal Representative Dataset Restart-Path Verification

After restarting the backend via `POST /api/v1/system/restart-backend` (no active training runs), an isolated verification run (`dataset_size = 404`, `hf_upload_enabled = false`, read-only step-524462 source weights and optimizer state) verified the full restart/update/save/resume lifecycle without mutating the production directory:

1. **Initial migration (`steps 524463–524472`)**:
   - Restored **942** existing named optimizer entries intact and initialized **123** fresh `anima_global_kv` entries.
   - Targeted 200-step warmup re-armed strictly on the single fresh `anima_global_kv` group (`base`, `attn_mlp`, `mod`, `llm_adapter` unchanged at `7e-7` / `2e-7`).
   - Saved checkpoint carried `sushi.anima.partition_global_kv` (`rank=64`, `max_tokens=2304`, `anchor_blocks=[3,6,11,16,21,24]`, `kv_blocks=[6,8,10,12,14,16,18,20,21]`), omitted `sushi.anima.partition_stagewise`, and contained all 123 `anima_global_kv.*` tensors.
2. **`global_kv_v1` checkpoint resume + live partitioned updates (`steps 524473–524497`, `tile_budget`)**:
   - Resumed cleanly from the newly saved `global_kv_v1` bundle.
   - Across 9 live partitioned multi-tile batches (`steps 524489–524497`, `dit_calls = 1738–2680`, `dit_backward_calls = 840–1344`), recorded **0** disabled fusion kernels, **0** OOM retries, and peak reserved VRAM **`27.16–27.30 GiB`** (below full-frame `28.32 GiB`).
   - Saved optimizer state confirmed **`123/123` `anima_global_kv` tensors updated** with exact `step = 9` (matching the 9 partitioned batches while full-frame batches left age untouched) and live log-cosine `lr_animaglobalkv` progression.

## 4. Production Continuation (`global_kv_v1`)

With all original datasets (10 datasets), resolutions, bucketing, concept ordering, MLP/CFG/jitter/null-prior regularizers, `fused_norm`, save, debug, and upload policies preserved intact, the production configuration changed only in five `global_kv` fields:
- `anima_partition_execution = "global_kv"` (from `"stagewise"`)
- `anima_global_kv_rank = 64`
- `anima_global_kv_max_tokens = 2304`
- `anima_global_kv_lr_factor = 250.0` (peak `1.75e-4`, auto-converging via log-cosine to `attn_mlp = 7.0e-7`)
- `anima_global_kv_lr_decay_steps = 4000` (partitioned updates)

Observed live production verification (`steps 524463–524481`, 19 updates):
- Named optimizer restore: **942** existing tensors restored, **123** `anima_global_kv` tensors started fresh with targeted 200-step warmup (`0.0 -> 1.575e-5` across the first 19 steps); main LR stayed exact at `7.0e-7`.
- Both full-frame (`dit_calls = 288–308`, `peak = 22.88–24.41 GiB`) and partitioned `global_kv_v1` batches (`dit_calls = 796–1132`, `dit_backward_calls = 336`, `peak = 26.98–32.10 GiB`, including CFG pair count 1 at `29.60 GiB`) completed with finite loss and gradient norms.
- Recorded `anima_fusion_disabled_kernels = 0`, `activation_dispatch_oom_retried = 0`, and `activation_dispatch_offload = 0` on all 19 updates; `anima_mlp_updated_count = 32` on all logged updates.
- Production training remains actively running. New production checkpoint read-back and multi-resolution visual quality evaluation remain post-warmup milestones.
