# MOSS native packed initializers and BF16 DoRA

This extends [Qwen-only native structures](MOSS_IMAGE_NATIVE_QWEN_STRUCTURE_2026_10.md).
It adds CPU acceptance without changing runtime behavior, API defaults or fields.

## Accepted matrix

Eight new cases cover residual, gated, hybrid and gated-hybrid native structures
with INT8 ConvRot DiT and Qwen source weights. Owned Qwen Linear targets are
explicitly materialized to FP32 for ReLoRA. The resulting cumulative export
initializes a fresh ordinary LoRA or ReLoRA run with the same materialized
execution contract. Both destination methods keep DiT/caption ownership disabled.
The explicit materialization opt-in remains required; this is not a transition
from the original packed ordinary-LoRA function into a decoded ReLoRA function.

The old merged-base companion is deleted before initialization. Cumulative
factors and fixed structural payloads copy exactly, while the new run has no
loaded checkpoint or old merge history. MNT2/GAS3 learning keeps every DiT tensor
fixed, saves pending step-two gradients and continues to step four. After the
initializer is deleted, model/Qwen and EMA tensors/cadence match uninterrupted
execution bit for bit. The saved adapter reproduces trained prediction on the
original native package; release restores exact base tensors, pointers and output.
These initializer cases do not separately compare optimizer moments; preceding
ordinary-adapter tests establish that assertion for their own matrix.

Four new cases cover BF16 Qwen-only DoRA on floating sources across all four
structures, with FP32 factors. The shared probe checks text-only optimizer
ownership, fixed DiT tensors, pending MNT2/GAS3 continuation including exact
optimizer moments and EMA, bit-exact BF16 generation and complete cleanup.
Packed owned-target DoRA, FP16/AMP and physical GPU behavior are not established.

## Verification and limits

**24 passed, 0 failed, 0 skipped**, including **12 new** cases and the preceding
12 floating initializer cases. Backend verification includes py_compile of
changed Python sources and guarded real API/trainer imports; CUDA remains
uninitialized. The census generator also receives py_compile and a real import.
The existing pytest assertion-rewrite warning remains. No numerical tolerances
were relaxed. Results, commands and source hashes are in
data（非公開証跡）.

No frontend source or API contract changed, so frontend tests/build were not
repeated; their previous successful results remain in the preceding audit.
No server lifecycle action or deployed-model write occurred. Official-weight
GPU quality, physical memory/speed/transfers, live browser and unlisted optimizer,
codec, refiner, partition/offload/compile combinations remain pending.

The separate [vision feasibility note](MOSS_IMAGE_VISION_FEASIBILITY_2026_10.md)
records why image-encoder/reference flags still require a new complete
conditioning integration. They remain outstanding rather than being silently
enabled or removed from scope.
