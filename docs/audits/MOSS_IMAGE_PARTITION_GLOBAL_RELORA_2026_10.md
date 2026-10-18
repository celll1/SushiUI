# MOSS global-summary ReLoRA (2026-10-18)

Historical ReLoRA acceptance at `d5d40b08`; subsequent Control summary support is recorded in [its audit](MOSS_IMAGE_PARTITION_GLOBAL_CONTROL_2026_10.md). Boundaries below describe that earlier commit.

Native FP32 ReLoRA trains global summaries continuously alongside the existing DiT/caption/Qwen Linear adapters. Only the Linear factors merge and reinitialize. The complete summary weights and their optimizer state survive full reset and magnitude/random pruning. This extends source-bound global-summary payloads without changing their nonlinear output-difference generation semantics.

| Surface | Implementation | Boundary |
|---|---|---|
| Ownership | `moss_partition_global_adapter` is an accepted FP32 FullModulePayload, excluded from merge history and factor reinitialization | Native partition training and train_unet required |
| Merge / optimizer | Shared structural filtering selects only Linear parameter IDs for reset; summary weights and state continue | FP32 base/adapters/training, mixed precision off; owned ConvRot requires explicit materialization |
| Export | Cumulative factors plus complete exact FP32 summary tensors and original summary identity | Summary tensors stay in the main inference artifact; exact companion stores merged Linear bases/live factors |
| Continuation | Runtime and companion structural recipes bind summary source, declaration, shapes and preserve-state policy | Pending gradients, optimizer/scheduler and exact merged-base companion remain required according to existing ReLoRA lifecycle |
| Generation | Existing source-bound weighted output differences and transactional ownership apply to cumulative ReLoRA artifacts | U-Net/codec/refiner/depth/swap combinations remain refused; Control summaries remain pending |
| Public API / UI | Existing global controls accept ReLoRA; OpenAPI supplies a packed-SFT example with FP32 and materialization | Defaults unchanged; owner build/type-check/live UI pending |

CPU verification is recorded in the receipt（非公開証跡）. Tests compare actual noise/time/text/loss traces, all transformer/text parameters, summary weights, optimizer state and merge schedules across ordinary and MNT/GAS continuation. They compare cumulative generation against the trained owner on original native/ConvRot sources with and without a pre-existing nonzero summary. Corrupt source/tensors and missing/changed companions must refuse before parameters change.

The prior structural U-Net ReLoRA recipe remains byte-compatible when no global payload is present. Global-only structure uses a null topology and adds its own declaration/source to the recipe. Summary and U-Net payload combinations are still refused by native partition preflight rather than claimed as accepted. GPU memory/speed, official-weight numerical/quality acceptance and remaining option cross-products remain unverified. No GPU was queried or used, and no server was started/restarted.

Final evidence: **342 distinct CPU cases passed**: 111 global-summary cases (29 ReLoRA, 41 Full and 41 LoRA) plus 231 existing structural U-Net/materialization/accumulation/trainer cases. Frontend Node checks passed 43 tests and syntax transpiles passed 13 files. Changed Python compiled and real imports completed without CUDA initialization. All 32 checked SSOT/API/OpenAPI defaults agree, and the new official packed-SFT ReLoRA example passes request/header preflight without tensor loading. No frontend semantic build/type-check or official GPU quality claim is made.
