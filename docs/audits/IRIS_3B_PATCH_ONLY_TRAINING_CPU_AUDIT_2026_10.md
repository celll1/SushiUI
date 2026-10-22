# Iris patch-only RGB training and generation CPU acceptance (2026-10-12)

## Verified scope

The native pixel.enabled=false layout now has actual runtime evidence in
`iris_3b_patch_only_training_test.py`, beyond header/count inspection. The
stored pixel depth remains3 while the model has no pixel blocks, exercising
the corrected physical ownership contract. Twelve FP32 CPU cases cover
Full/LoRA × native, residual, hybrid, native swap, residual swap and native
folded+swap. Hybrid swap and residual/hybrid folding retain their existing
refusal. Swap uses the actual mutable CPU engine under emulated CUDA staging
requirements, with3 of4 real trunk blocks streamed and no phantom pixel slots.

Each case activates crop MSE and both absolute-mode SNR/Energy losses, observes
positive full-canvas losses, trains MNT2/GAS2, saves at2, resumes to4 and compares
all model state with a separate continuous4-step run at rtol0/atol3e-7.
Optimizer loading must succeed; final optimizer-moment equality is not asserted
by the reused driver. Swapped cases record D2H bytes and clean active ownership.

After each initial/resumed/continuous trainer, generation reloads the Full
checkpoint or applies its saved LoRA to the original base. Euler, Heun and
DPM++2M output matches the trained model at rtol1e-5/atol1e-6 on16×24 RGB.
Zero-strength img2img returns exact source pixels; masked generation keeps known
pixels exact and remains finite. The sampler cancellation gate raises before
forward. Normal adapter exit restores the base state exactly. This is sampler/
artifact evidence rather than public job/worker/browser or image-quality
acceptance. Checks preserve training RNG and module training flags.

## Attention precision boundary

The numerical oracle explicitly uses CPU Math SDPA in a scoped fixture and
restores backend settings afterward. Production attention selection is unchanged.
The initial default native CPU attention run passes native/residual cases but
patch-only hybrid Full exceeds the existing3e-7 state tolerance: maximum
3.3155083656311035e-7 in a3072-element tensor. Removing generation checks still
reproduces it. Diagnostic snapshots show identical initial/checkpoint weights,
parameter order and PyTorch RNG, with resumed second-update gradient differences
up to1.1175870895385742e-8. Disabling MKLDNN does not remove the difference;
forcing Math SDPA does. This is consistent with attention-backend-dependent
FP32 rounding, not proof of a general kernel defect. No tolerance was relaxed
and no production kernel, optimizer or update policy was changed.

Default CPU attention strict numerical continuation for this hybrid Full
composition remains unaccepted. These Math SDPA cases must not be cited as
acceptance of that default backend, CUDA/BF16 or official-weight compositions.

## Validation

Twelve tests passed in42.68s with the existing anyio rewrite warning. The changed
test compiles and real API/training imports complete using repo Python with
CUDA-trigger stubs; CUDA stays uninitialized. Physical CUDA, packed inputs,
Control/reference/learned-summary/decoder-training combinations, extended
optimizers/EMA and owner UI/build acceptance remain open. The source and
production frontend/backend defaults are unchanged. Main's checkout is untouched.
