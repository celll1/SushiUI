# MOSS native Full vision training

2026-10-20, `codex/moss-image`, base `ea29b9623`. Main is read-only.
GPU context/query, server lifecycle actions and dependency installation were not used.

Follow-up: native visual Linear LoRA/Control are now covered by the [adapter audit](MOSS_IMAGE_VISION_ADAPTER_2026_10.md); the results below record the earlier Full-only boundary.

## Implementation table

| Surface | Implementation | Boundary |
|---|---|---|
| Public scope | Existing `train_image_encoder` enables native Qwen visual Full updates; `image_encoder_lr` is independent, including explicit zero. DiT, caption and language ownership remain separate. | Live `onthefly_gpu` and explicit native references are required. Visual adapters/ReLoRA/Control and standalone VE flags/routing remain refused. |
| Executed graph | Native image packets drive Qwen visual parameters through frozen or trainable language and DiT components. Visual and language optimizer groups are disjoint, with visual gradient metrics in the existing vision component. | An entire dataset with no explicitly paired reference refuses; target pixels are not substituted. |
| Precision/checkpointing | Requested mixed precision applies to live vision-conditioned Qwen encoding and the shared DiT loss. Native language/visual blocks use their real nonreentrant checkpoint path even when language weights are frozen. | CPU FP32/BF16 and tiny native kernels are acceptance; physical CUDA kernels/VRAM/speed remain unaccepted. |
| Null/mixed items | Caption+image CFG null and unpaired items use the image-less Qwen path. If no Qwen owner participates, an embedding leaf permits backward through the frozen DiT while leaving visual parameter gradients absent. Guidance uses a fresh no-grad null teacher. | This does not attach a synthetic zero gradient to visual weights. Shared MNT/GAS and optimizer cadence still advance on null exposures. |
| Complete artifact | `qwen-full-v2` bundles complete Qwen weights/config, tokenizer identity and strict component ownership. Legacy `language-full-v1` stays readable without inserting new scope fields. | Ordinary resume must retain ownership and immutable reference/processor contracts. Fresh frozen derivatives may choose a new scope. |
| Packed transport | Frozen eligible Qwen language ConvRot codes and FP32 scales stay packed; a separate strict Qwen decoded-execution declaration restores the same differentiable base function. DiT execution uses its existing declaration. | Updating packed language weights requires explicit materialization. Owned vision weights are floating; packed visual Linear targets are outside the native codec format. |
| Continuation | Optimizer-owned visual tensors participate in named state, pending MNT/GAS and EMA. Complete source bundles restore visual state without original Qwen weight files. | Existing optimizer, topology and source-identity contracts remain. |
| Full export | The CPU DiT INT8 publisher separates DiT and Qwen quantization sets, validates the complete Qwen shape inventory and copies its visual/packed-language tensors unchanged, including sharded input. | Inference export is separate from resumable checkpoints. Quantized DiT quality is not established by tensor-copy checks. |
| UI | Full-only native vision controls arm references/live encoding atomically and expose optional vision LR. Leaving Full or disabling references clears native visual ownership; incompatible cached modes are disabled. | Browser interaction remains unverified. |

Frozen language uses training mode during visual updates so the installed
`GradientCheckpointingLayer` actually checkpoints its input-gradient graph;
weights remain frozen. Preview/null-teacher sessions restore all module modes.

CPU artifact comparisons initially exposed floating reduction-order differences
from frozen-language storage alignment. Initial and restored whole Qwen parameters
now use the existing canonical CPU storage policy; comparison tolerances were not
relaxed. This is separate from GPU numerical acceptance.

## Verification

CPU: **253 unique cases passed**, including **48 native vision cases**. The
broad phase passed 211 cases; the final vision/export phase passed 79 cases after
checkpoint/export integration. Neither accepted phase has failures or skips.
Commands, case IDs, source hashes and the isolated frontend
report are in `data/moss_vision_full_cpu_2026-10.json`. Tests cover independent
vision/language/DiT updates, exact component ownership and LR0, null-only and mixed
unpaired exposures, guidance losses, real checkpoint calls, frozen packed language
and DiT gradients, v2 corruption, full Qwen restoration without external weights,
actual generation, FP32/BF16/autocast, pending accumulation/EMA, sharded DiT export,
frozen derivative training and public POST/PUT/YAML. Prior Full language and
reference cache/buffer paths are regression scope.

Frontend source review covers submit/restore, defaults/API, method/reference/vision
toggle transitions, disabled mode choices and existing cancellation/error paths.
Contracts: **229 passed**; isolated type-check: **0 diagnostics**; production
build: **exit 0**. Browser operation was not run. These checks are reported
separately in the receipt.

## Remaining work

Visual LoRA/ReLoRA/Control ownership, standalone VE path/update/LR/routing semantics,
online/rebased reference journals, native MOSS Hybrid teacher initialization,
additional feature cross-products, owner browser interaction and official-weight
GPU quality/performance/residency remain open. This does not complete the broader
MOSS integration goal or establish pretrained image-reference quality.
