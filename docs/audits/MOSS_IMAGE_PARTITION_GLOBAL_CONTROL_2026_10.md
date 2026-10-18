# MOSS Control global summaries (2026-10-18)

Historical Control-summary acceptance at `c6691410`; subsequent native-grid U-Net combinations are covered by [the U-Net partition audit](MOSS_IMAGE_UNET_PARTITION_2026_10.md). Earlier boundaries below describe that commit.

Native paired/outpaint Control can train complete FP32 global summaries during native partition training. ControlNetTrainer keeps train_unet=false: ordinary DiT weights remain frozen. The summary is referenced by both the execution tree and the Control module, with one optimizer owner in the Control parameter group. The source summary identity is captured before updates.

| Surface | Implemented / CPU evidence | Boundary |
|---|---|---|
| Artifact | Native Control weights plus `moss_partition_global_adapter.*`, `sushi.moss.partition_global` and `moss_control_global` source declaration | Exact shapes/keys, finite FP32 masters and original source identity required |
| Text coexistence | LoRA/LoHa/LoKr/floating DoRA Qwen payloads stay in the same atomic artifact; trainable/frozen warmstarts and self-contained resume | Control text-only session metadata excludes the separately selected Control summary |
| Continuation | Ordinary/MNT2/GAS3 actual Control/summary/Qwen weights and optimizer state match uninterrupted runs | Missing/changed source, dimensions or tensors refuse before parameter mutation; base and native Control condition contracts remain |
| Generation | Original summary plus weighted trained-minus-original outputs, multiple Control entries and LoRA coexistence through independent owners | Positive Control strength and GLOBAL weight; source mismatch refuses before model execution |
| Selection / spatial scope | Half-open Control windows, GLOBAL weight, full-canvas spatial gate and tile query slicing; direct input-gradient oracle | MMB weights affect native block residuals separately; original Full summary remains independently active |
| Lifecycle / metadata | Request-owned Control modules avoid installing summary parameters into the base; actual-application receipts, success/cancel/invalid-artifact cleanup, NAG | Existing base tensors and Qwen adapters restore after manager errors and cancellation |
| Precision / data | Native/ConvRot, pre-existing nonzero summaries, BF16 mixed precision off/on, RGB and mask/no-mask outpaint, previews | Official GPU kernels, memory/speed, convergence and image quality remain unaccepted |
| Public controls | API create/read/edit/YAML and packed-SFT OpenAPI example; Control info exposes GLOBAL to the existing graph editor | Defaults unchanged; owner build/type-check/live UI pending |

Generation computes summary output differences from the same original source used by all selected payloads. At unit strength without a gate, a single active payload directly returns its trained output to avoid cancellation before quantized projections. Full strength does not overwrite the original model module or its state_dict. Control summaries use the Control half-open window, while ordinary LoRA retains the existing inclusive window convention.

CPU FP32 summary outputs with identical serialized weights differed by approximately 3e-8 between execution instances in the diagnostic run. In the packed fixture, W8A8 activation quantization amplified this to an observed native output maximum of 1.5343e-4 in the initial comparison. Tests require exact saved tensor restoration, text-feature agreement (1e-6), strict decoded-FP32 reference agreement (1e-5) and a separate packed native bound (atol 3e-4, rtol 1e-3). These are tiny CPU fixture bounds; official-weight GPU quality remains pending.

A Control warmstart without a summary may initialize a new zero-output summary. A warmstart carrying a summary requires the matching enabled source/dimensions; resume additionally requires exact ownership. Embedded frozen Qwen weights can resume from the new artifact after the initialization artifact is removed. All auxiliary weights remain FP32 through dtype moves. Summary combinations with U-Net/parent/hybrid, aligned codec/refiner, depth transforms and training Block Swap remain refused and required work.

Final results are recorded in the CPU receipt（非公開証跡）. No GPU was queried/used and no server was started/restarted. Frontend Node/syntax checks and static review leave owner semantic build/type-check/live UI acceptance pending.

Final evidence: **367 distinct CPU cases passed** (35 dedicated, 218 global/Control-text/training regression, 114 native/U-Net/outpaint/generation regression). Node tests passed 44 cases and syntax transpiles passed 13 files. All changed Python compiled and 12 production modules imported with CUDA initialization stubbed. All 32 checked defaults agree between SSOT/API/OpenAPI, including the new official packed-SFT frozen-DiT Control example. GPU and owner semantic frontend acceptance remain pending.
