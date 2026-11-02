# MOSS native visual ReLoRA

2026-10-20, `codex/moss-image`, base `750c9a9b2`. CPU acceptance only.

## Implementation table

| Surface | Implemented | Boundary |
|---|---|---|
| Public scope | Existing `train_image_encoder` and `image_encoder_lr` reach the ReLoRA constructor. Native visual controls remain visible across method changes. The API accepts MOSS visual-only LoRA/Full/ReLoRA even when DiT, caption and language are disabled. | Explicit native references and live `onthefly_gpu` are required. Native visual ownership is separate from standalone VE routing. |
| Merge targets | The shared ordinary-LoRA merge/reinitialize/reset path owns visual Linear factors and FP32 visual bases. Patch convolution, position embeddings and norms remain frozen. | Ordinary LoRA, FP32 computation/base/factors and no mixed precision; owned packed DiT/language targets still require explicit materialization. |
| Frozen packed components | Visual-only ReLoRA keeps unowned ConvRot DiT/language storage packed, using declared decoded execution. Optional DiT/language updates materialize only owned targets through the existing mechanism. | No dense merge into INT8 codes; floating official vision tower expected. |
| Identity and continuation | Base identity includes native Qwen when visual ownership is active. Exact companion recipes bind the visual runtime and target declaration. Visual bases, current factors and merge history share the established companion format. | Missing/incompatible companions and changed ownership refuse. Optimizer reset/restart semantics remain shared. |
| Inference | Cumulative factors include visual merges and live factors; production session applies them with native references and reversible packed-base policy. | FP32 merged weights and concatenated factors have different rounding order. Inference uses the existing MOSS ReLoRA 1e-5 tolerance, plus an independent 3e-6 visual effective-weight oracle; exact continuation keeps 1e-6/2e-6 checks. |
| U-Net | Visual-only native configured residual/hybrid structures retain the existing structural transport and companion paths. | Parent structures require equipped checkpoint inheritance; structural generation keeps its existing strength/window constraints. Broader combinations remain unaccepted. |

## Verification

Accepted CPU regression: **363 unique cases**, including **29 new visual ReLoRA/public-scope cases**, all passed. The final 29-case rerun strengthens the proof to visual base-weight updates and exact unowned DiT/language bytes, including INT8 dtype retention. Frontend contracts: **236 passed**. Isolated type-check and production build both returned **0**. OpenAPI parsed successfully; the census retains **409 top-level defaults / 449 rows**, with four standalone VE fields pending/refused.


See machine-readable evidence（非公開証跡） and the updated [complete training-option census](../reference/validation/moss_training_options_2026-10.md).
CPU tests use real tiny Qwen/DiT modules, actual merge cycles, original-source
cumulative generation and strict continuation. HTTP cases cover POST/PUT plus
YAML/preflight; worker constructor forwarding is source-reviewed. CUDA entry
points are guarded and initialization is asserted false. No GPU query, server
lifecycle action or dependency installation is used.

UI source review covers preserved visual ownership across all four methods,
explicit-reference/live-encoding arming, independent LR and FP32/materialization
wording. Frontend contracts, isolated type-check/build and live browser acceptance
are reported separately. Browser and official-weight GPU acceptance remain open.

## Remaining work

Standalone VE/gradient routing, reference online collection/rebasing, teacher
initialization and additional feature cross-products remain goal work. Frozen
cumulative visual initializer algebra/rank transitions need further acceptance.
This is a continuation of MOSS integration, not completion of the full goal.
