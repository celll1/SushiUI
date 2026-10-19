# MOSS native visual Linear adapters

2026-10-20, `codex/moss-image`, base `7ced2dba4`. CPU acceptance only.

Follow-up: [native FP32 visual ReLoRA](MOSS_IMAGE_VISION_RELORA_2026_10.md) now covers visual merge/cumulative export/exact-companion continuation. The results below record this earlier LoRA/Control boundary.

## Implementation table

| Surface | Implemented | Remaining boundary |
|---|---|---|
| Public training | Existing `train_image_encoder` selects native Qwen visual Linears for LoRA and native Control; independent `image_encoder_lr`, optional language ownership, POST/PUT/YAML preflight and worker constructor wiring. UI preserves visual ownership across Full/LoRA/Control and clears it on ReLoRA. | Explicit native references and live `onthefly_gpu` encoding required; the encoding mode name does not prevent CPU tests. |
| Shared adapter families | Existing shared capability tables and `build_branch` construct LoRA/LoHa/LoKr/floating visual DoRA; visual parameters use the common `vision_encoder` optimizer component. | Patch convolution, position embeddings and norms remain frozen. No architecture-specific adapter algebra or copied capability table. |
| Execution | Frozen packed DiT/language bases use the recorded decoded function while visual factors learn; CPU canonical storage retains strict reload parity. Native checkpointing carries visual gradients through frozen language and DiT. | Visual adapters currently require `qwen_convrot_training_forward` auto/dequant; official-weight GPU memory/speed and numerical quality remain unverified. |
| Artifacts | `moss_visual_adapter` declares format, exact native visual paths, language payload presence and packed execution paths. `paths-v2` stores stable factor paths; Control uses `qwen-adapters-v2` alongside legacy language-only v1. | Declaration/tensor agreement is strict; unsupported or missing ownership declarations fail. |
| Generation | Production shared adapter session installs native visual branches and decoded-base policies, records receipts, honors strength/component/step gates and restores original bytes and CPU storage references on release/error/cancellation. QVE block labels use existing layer-weight machinery. | Floating inactive-window outputs are not claimed bitwise identical across CPU alignment changes. Disabled/zero entries install no visual execution policy. Official reference-image quality is unaccepted. |
| Continuation | Selected MNT2/GAS3/EMA pending-gradient LoRA/Control runs retain independent visual/language ownership. Null-only exposures do not update visual factors. | Complete cross-product of samplers, U-Net, partitioning, swapping, auxiliary losses and precisions remains unverified. |
| Frozen inheritance | Selected ordinary-LoRA and Control initializers retain frozen visual payloads in self-contained derived artifacts. Existing DiT/caption ownership constraints still apply; exact continuation without the initialization artifact is CPU verified. | Partial mixed language/vision ownership changes on initialization remain refused; additional frozen algebra/rank transitions require acceptance. |
| U-Net composition | Native residual and hybrid U-Net LoRA/Control runs update visual factors and generate through the production backend; original model state/topology is restored. | LoRA can configure structure; Control inherits an already equipped checkpoint without structural edits. Selected tiny CPU cases only. |

## Verification

Accepted runs: **515 broad CPU cases** and **60 final visual cases**, **521 unique cases** across both phases, with no failures/skips. Frontend contracts: **232 passed**. Isolated type-check and production build both returned **0**; OpenAPI parsed successfully. The final phase includes the checkpoint metadata export guard added after broad regression.

Machine-readable receipt: CPU and frontend evidence（非公開証跡）.
The new tests exercise actual tiny native Qwen/DiT training and the production
adapter/generation paths. HTTP tests cover in-process POST/PUT and YAML/preflight;
worker constructor forwarding is source-reviewed, not an external worker launch.
CUDA entry points are guarded and initialization is asserted false. No GPU query,
server lifecycle action or dependency installation is used.

Frontend source review covers native visual toggle arming, live-reference encoding,
method changes, independent LR, Control algebra/rank request retention and restored
recipes. Type-check, production build and browser acceptance are separate evidence;
live browser operation has not been performed.

## Remaining implementation

Visual ReLoRA needs visual merge targets, cumulative export and exact companion
capture/restore semantics before its early refusal can be removed. Standalone
`train_vision_encoder`, `vision_encoder_path`, `vision_encoder_lr` and
`gradient_routing_ve` remain a separate unconnected external-encoder route.
Native reference online collection/rebasing, teacher integration and broader
feature combinations remain goal work. This change does not complete all MOSS work.
