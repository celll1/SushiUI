# MOSS inherited frozen SigLIP2 reference training

Update: external VE updates, public source/LR/routing and optimizer/EMA/pending ownership are now integrated in the [training follow-up](MOSS_IMAGE_EXTERNAL_TRAINING_2026_10.md). This document records the earlier frozen-reference boundary.

This extends the [primary-asset milestone](MOSS_IMAGE_EXTERNAL_ASSETS_2026_10.md).
The inherited SigLIP2 model, header and processor now condition the actual
reference-training objective. The shared `use_reference_images` switch selects
this provider when the base, initialization artifact or selected checkpoint owns
an external VE. Native Qwen references retain their existing provider otherwise.
No new default or standalone external-VE training field is enabled.

| Surface | Implemented and CPU checked | Remaining boundary |
|---|---|---|
| Objective | LoRA, Full, FP32 ReLoRA and paired Control consume explicit SigLIP2 reference prefixes; different reference pixels produce different features | Official-weight GPU quality and convergence |
| Encoding | Live, pre-encoded cache, swap and CPU prefetch with frozen Qwen; live encoding additionally permits Qwen language updates | Mutable SigLIP2 optimization and native Qwen vision updates with this provider |
| Identity | Processor/state receipts distinguish external and native recipes; ordered pairing and decoded-content checks remain active; frozen parameter versions and processor mutations refuse | External model/header updates require a separate versioned ownership contract |
| Null branch | CFG dropout removes both caption and all references and matches empty text conditioning | Other unlisted objective combinations |
| Continuation | Four methods preserve pending MNT2/GAS3 gradients, model weights and optimizer states through step-four checkpoint relocation; VE is restored after removal from the original base | Broader dtype/EMA/topology/partition cross-products |
| Generation | Resumed step-six artifacts automatically select their embedded VE and generate an image | Official-weight visual acceptance |
| Preview | Explicit positive reference, text-only negative branches, external receipt and restored RNG/device state for live and CPU-prefetch training | GPU preview residency and quality |
| Public contract | Existing training options and frontend help describe inherited frozen references; standalone VE path/update/routing remain rejected | Public mutable-VE controls and optimizer/EMA/continuation |

LoRA/ReLoRA/Control resolve their selected resume artifact before early reference
preflight using the same authoritative resolver as weight restoration. This
allows a checkpoint-owned VE to supply references when the original base no
longer owns it. A reference recipe declaring SigLIP2 without its owned payload is
rejected at header inspection and payload splitting.

The encoding helper moves the frozen VE to the Qwen device for a call and restores
its previous device in `finally`. Existing serialized reference sessions and
cache/buffer identities remain authoritative; GPU execution was not used.

Standalone `vision_encoder_path`, `train_vision_encoder`, `vision_encoder_lr` and
`gradient_routing_ve` remain pending/refused as recorded in the option census.
Inherited frozen reference support does not establish mutable-VE training.

## Main U-Net review

Main was read at `056ab7eac53a549775de181894751f9e40d16cc6`. Relative to
`32e59e3d937bb3a1d65cbb9cf4bb87a3d06328c1`, its changed paths are probe/test
and audit/example files; no U-Net runtime implementation changed. The new
Anima parent-U-Net efficiency audit identifies execution-aware activation
estimates and topology-aware checkpoint placement as future work. Its measured
Anima timing and memory figures are not MOSS measurements and are not used as
MOSS acceptance evidence. No main files or running services were changed.

## Verification

Accepted CPU report: **367 passed, zero failures/errors/skips**. This includes
34 frozen-external-reference cases, 34 primary-asset cases and the existing native
reference training/generation/cache/buffer/online/rebase/API regressions. The
runner compiles every changed/untracked Python source, performs real API/trainer
imports with CUDA initialization triggers stubbed, and asserts CUDA remains
uninitialized. No GPU query, server lifecycle operation, download or package
installation was performed.

The initial broad run found a config-installer regression: header validation
imported the training stack. Recipe parsing now lives in `reference_contract.py`;
a separate process parses both recipe types without torch/diffusers/training
imports, and the installer regression passes in the complete accepted rerun.
Earlier exploratory fixture/assertion and import failures are excluded from the
accepted count. Existing dependency/image/deprecation warnings were retained.

Frontend source review covers existing mode/update/preset gates and shared
options/types/defaults; no new asynchronous operation path was introduced.
**260 MOSS/learning-rate plus 12 shared frontend contracts passed**. Changed-source
isolated type-check and production build both exited zero. Browser and official
GPU acceptance remain unperformed. OpenAPI parses, and the census remains
409 top-level defaults / 449 rows, with four standalone VE rows pending/refused.

Exact source/report hashes and remaining boundaries are in
data/moss_external_reference_cpu_2026-10.json（非公開証跡）.
All test handles ended before cleanup. Five explicitly owned fixture directories
were checked for path boundaries and reparse points, then removed (about4.54GiB);
logs and XML reports remain under `tmp/`.
