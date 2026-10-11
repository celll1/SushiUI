# Iris ReLoRA priority transforms — CPU receipt (2026-10-11)

| Surface | Observed acceptance |
| --- | --- |
| Priority/bucket/crop | Four ReLoRA cases: crop on/off × epoch/step bound, priority repeat2, MNT2/GAS2. Twelve passes; constructor checkpoint at step4 restores the exact eight-input suffix. Crop windows agree with PIL/LANCZOS. |
| Resolution curriculum | Eight cases: epoch/step bound × max warmup/boundary/normal cuts4/6/10 and random normal cut10. Phase counts, selected RGB canvases and resumed suffix agree with the planned epoch. |
| Merge and continuation | Step-unit merge interval4, restart warmup2 and full_reset. Both merged transformer and every adapter state tensor match uninterrupted training at rtol0, atol3e-8; merge count also matches and is positive. |
| Frontend defaults | Five ReLoRA aliases and numeric blur resets now obtain API defaults from startup schema. Empty startup values stay controlled; the pruning panel requires a selected strategy. Submission preserves existing optional API fields. |

Evidence: backend/tests/iris_3b_priority_crop_test.py and
iris_3b_priority_curriculum_test.py, selected with -k relora: 12 passed,
49 deselected in90.98s. The initial fixture mistakenly requested reset strategy
full and all12 failed in23.18s; correcting it to the supported full_reset made
the matrix pass without a production trainer change. Tiny native RGB models,
synthetic frozen text encoders and in-process CPU trainers were used. CUDA
remained uninitialized. Changed tests pass py_compile and real API-first imports.
TS/TSX syntax for TrainingConfig.tsx and api.ts passes; frontend types, startup
schema, creation/edit and field submission were statically reviewed. Owner
build/type-check and interactive UI acceptance remain pending.

This closes the in-process native ReLoRA step-merge acceptance gap for these
priority crop/curriculum combinations. Epoch-unit merging, pruning resets,
reference/decoder/Vision compositions, hybrid/packed/offload/compiler execution,
real worker/TCP/WebSocket and official-weight GPU combinations remain separate
acceptance gates. No endpoint, API field or backend default changed.
