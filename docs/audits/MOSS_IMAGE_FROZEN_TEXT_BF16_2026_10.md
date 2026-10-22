# MOSS fixed-Qwen ordinary LoRA: CPU BF16 acceptance

2026-10-20, `codex/moss-image`, after `9971f7347`.

## Delivered acceptance

The existing fixed-Qwen initializer works with BF16 base/training precision,
`mixed_precision=false`, and either FP32 or BF16 adapter factors. This milestone
adds CPU evidence and durable option assessments; runtime, API, defaults and
frontend behavior did not require changes.

Inherited factor storage is cast to the selected `lora_dtype` on a new run;
forward uses the existing activation-dtype cast policy. Their
fixed tensors remain unchanged during learning, and their actual dtype/shape/
bytes are recorded by the existing fixed-payload digest. Cache/runtime recipes
bind the selected execution and factor precision. Normal resume cannot switch
weight or factor precision, even when converted factor values are numerically
equal. Both refusal cases are checked with a forbidden body-forward trap.

| New cases | Scope | Count |
|---|---|---:|
| Native learning/generation | LoRA/LoHa/LoKr/floating DoRA, FP32/BF16 factors, all four text modes | 32 |
| Packed Qwen | Floating DiT, LoRA/LoHa/LoKr, both factor dtypes; unchanged INT8 codes and buffers | 6 |
| INT8 ConvRot DiT | LoRA/LoHa/LoKr, both factor dtypes, floating/packed Qwen; only factors update and generation/release match | 12 |
| Continuation | AdamW/Adafactor, both factor dtypes, ordinary and MNT2/GAS3 pending state, EMA, deleted initializer | 8 |
| Public options | ASGI create/edit/YAML plus actual CPU learning, both factor dtypes | 2 |
| Preview | Architecture dispatch success/cancel, mode/weight/RNG restoration, both factor dtypes | 2 |
| Invalid continuation | Changed base or factor precision before new body forwards | 2 |

All new BF16 native/packed generation and resumed model/optimizer/EMA tensor
comparisons use `atol=0, rtol=0`. BF16 weights/factors are physical CPU tensors;
these checks do not emulate CUDA execution. The models are tiny native fixtures,
not official-weight image quality or performance evaluations.

## Verification

Final CPU suite: **111 passed, 0 failed, 0 skipped**, including 64 new cases and
47 existing fixed-text/generation/alignment cases. All changed test Python files
receive py_compile; real API/trainer imports are guarded, and CUDA is asserted
uninitialized before and after pytest. Existing Adafactor scheduler/Pydantic/
pytest warnings were retained. Commands, JUnit/log paths and frontend results
are in data（非公開証跡）.

The initial preview test used the SD/SDXL-specific `BaseTrainer.generate_sample`
helper. It was corrected to `_dispatch_sample`, the entry used by real step-zero
and periodic training previews. Native preview and cancellation then passed;
no runtime dispatch change was needed. This does not claim that the SD/SDXL
helper is a universal sampling API.

UI source review: weight/training precision remain existing request fields;
the LoRA factor dropdown and API type allow FP32/FP16/BF16 and pass the selected
value through the existing submit/edit/preset paths. No UI defaults, state,
cancellation or error-handling code changed. Existing MOSS frontend static
suite: **200 passed**. Isolated type-check and production build both exited 0.
A live browser was not exercised; no package installation or server lifecycle
action was performed. Main remains `31d89e2e4`.

## Remaining boundaries

ReLoRA still requires FP32 base/training/factors and mixed_precision=false.
FP16, AMP, unlisted Parent/U-Net/offload/compile/optimizer cross-products,
physical GPU transfer/performance and official-weight quality remain unverified
for this fixed-Qwen BF16 milestone. Packed-Qwen DoRA remains refused by the
existing floating-base ownership contract.
