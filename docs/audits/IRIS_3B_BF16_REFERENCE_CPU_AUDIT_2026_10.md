# Iris BF16 dense reference Full CPU acceptance

Date: 2026-10-12. Tiny native Iris and actual local tiny Qwen3-VL/processor;
production FullParameterTrainer and generation mixin, not a substituted encoder.

## Matrix and oracle

Three ownership scopes (Vision-only, Vision+decoder, DiT+Vision+decoder) run with
BF16 model, decoder and Vision weights, BF16 training and BF16 export, both with
mixed precision disabled and with CPU BF16 autocast enabled. Gradient checkpointing,
EMA, batch size2, MNT2/GAS2, native attention and AdamW remain active.

For each case, an uninterrupted four-step run is compared to two steps followed
by actual latest checkpoint loading and continuation to4. Every Vision/decoder/DiT
state tensor, optimizer state and EMA shadow is bit-exact equal; final RNG state
also matches. The chosen components update and unchosen components remain frozen.
All parameters and optimizer state tensors are finite; optimizer counters are2.

The final complete BF16 reference bundle is genuinely loaded. All three component
state dictionaries exactly reproduce the trainer. The production generation mixin
then uses the learned Vision with an actual reference image; the Vision hook fires,
raw transformer predictions remain finite and a 32x32 image is produced. Shared
training previews are also generated. This proves functional execution and exact
CPU fixture continuation, not image quality or general numerical equivalence.

## Evidence

backend/tests/iris_3b_bf16_reference_training_test.py:
**6 passed, 1 warning in 20.41s**. The final safetensors header assertion verifies
all stored floating tensor dtypes are BF16 and both Vision/decoder components
are present. Preliminary non-autocast cases passed3, and six autocast cases
passed with FP32 export (20.88s); those runs did not prove BF16 storage. A fixture
correction initially passed output_dtype to train instead of the constructor,
causing6 TypeErrors before training (3.47s). The final fixture supplies the
constructor argument, matching train_runner's production forwarding, and the
six BF16-storage cases pass. The changed test compiles
and genuinely imports after API routes with CUDA triggers stubbed. CUDA remains
uninitialized.

TrainingConfig static review confirms weight/training dtype selections read the
schema defaults, preserve explicit choices and submit Vision LR independently.
No frontend changes or owner build/type-check/browser receipt are claimed here.

## Remaining gates

Owner API reported active training run176, so no concurrent GPU probe was started.
These CPU receipts do not validate CUDA autocast, official Qwen4B costs/quality,
public BF16 subprocess runs, other adapter/Control/precision combinations,
quantization/swap/U-Net compositions or live API/browser behavior.
