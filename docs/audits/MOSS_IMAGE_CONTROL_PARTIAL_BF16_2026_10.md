# MOSS partial Control BF16 acceptance

Baseline `5f6f0ba87`, branch `codex/moss-image`. CPU only.

## Scope

This follow-up verifies the partial Control implementation under BF16 model/training with mixed precision enabled. It does not change production numerical code. The test fixture now accepts explicit constructor options so a real weights-only initializer is passed into `ControlNetTrainer`, independently of the config dictionary.

The direct matrix covers Native/Parent-hybrid, floating/ConvRot DiT and Qwen, caption-only/Qwen-only updates, FP32/BF16 source factors and FP32/BF16 selected factors, with LoRA/LoHa/LoKr. A separate floating DoRA matrix covers both source and selected factor precisions. Saved components outside the selected scope remain active, keep their original tensor bytes/dtypes, have requires_grad=false and are absent from optimizer parameter groups. All frozen DiT/Qwen state entries, including ConvRot codes/scales, must remain unchanged.

Each direct case compares trained and cold-restored embeddings and complete Control-conditioned velocities with zero absolute/relative tolerance. The adapter session must restore all base tensor values when released. Selected LoRA/BF16-factor cases also execute production generation and PNG serialization, checking per-component ownership and exact stored-factor dtype receipts. Mixed source artifacts are separately reused in fresh runs with reversed caption/Qwen ownership; this changes optimizer ownership deliberately and does not migrate optimizer/runtime state.

Pending continuation cases use MNT2/GAS3, BF16 selected factors, FP32 frozen factors, named AdamW state, EMA and fixed-seed Control previews. The original initializer is deleted before continuation. Baseline/resumed parameters, buffers, optimizer state, EMA values/cadence, final embeddings/velocities and resumed preview pixels must match exactly. Frozen component names must remain outside EMA.

The receipt（非公開証跡） records 232 passing CPU cases: 128 new cases (96 direct matrix, 16 floating DoRA, eight ownership swaps, eight pending EMA/preview continuations), plus 104 existing cases. Changed Python compiles and actual API/trainer/pipeline imports pass with CUDA uninitialized. All 212 retained direct comparison reports, including the initial run and existing precision probes, record zero maximum absolute differences. Existing partial-ownership and precision suites are included in regression. GPU remains uninitialized. No frontend, API request fields/defaults, package dependencies or server lifecycle are changed. The prior frontend type/build acceptance remains historical evidence; frontend checks are not rerun for this test/documentation-only follow-up.

## Retention and limits

All synthetic weights and optimizer payloads are registered under this session before creation. Source/baseline snapshots, configurations, logs/XML, input/preview images, comparison metrics, complete logical tensor headers and optimizer metadata are retained under ignored main `local/moss-control-partial-bf16-20261021` and registered probe roots before owner-authorized cleanup. Fresh dry-run owner/path/link/file-identity/size/hash/process checks and post-cleanup protected-path/hash checks bound deletion to this session's synthetic payloads. Removed 3,671 synthetic files / 1,889,225,161 logical bytes. All 6,468 protected paths/hashes pass verification. The probe root retains 26,914,519 logical bytes, plus the separately protected source/log archive. Complete logical headers for 2,278 tensor files and 1,393 optimizer metadata records are retained without read errors. The probe entry is cleaned and the archive entry stays protected.

ConvRot acceptance here uses CPU decoded execution, not physical GPU kernels. Official-weight quality/convergence, optimized frozen-visual products, visual partial ownership under BF16, browser operation and unlisted optimizer/codec/residency combinations remain pending. This bounded follow-up does not complete the full MOSS integration.

The [visual follow-up](MOSS_IMAGE_CONTROL_PARTIAL_VISUAL_2026_10.md) extends this historical acceptance to all six three-component subsets under the stated BF16 precision. Overlapping decoded visual/optimized DiT execution declarations are incompatible and now refuse before generation branch installation. Physical optimized-kernel acceptance remains separate.
