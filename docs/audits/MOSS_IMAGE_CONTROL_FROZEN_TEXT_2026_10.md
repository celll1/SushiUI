# MOSS frozen Control text inheritance (2026-10-18)

A fresh native Control run with `train_text_encoder=false` now inherits embedded
Qwen adapters from its initializer and leaves them active and frozen. No new
API fields/defaults were added. Existing Control-only files and trainable-text
checkpoints retain their previous behavior.

## Ownership and artifacts

Frozen text is installed through the architecture-neutral adapter session,
validated against loaded targets and the declared latent identity, then set to
no-grad/eval. Only Control (and an optional REPA projector) enters the optimizer.
The TE tensors are cloned on CPU and re-exported unchanged in the same atomic
Control file, with their original algorithm/rank/alpha metadata. LoRA/LoHa/LoKr
and floating DoRA are covered; packed Qwen accepts the additive variants.

`moss_control_text_update` distinguishes `trainable` and `frozen`; its absence
means the earlier trainable format. Exact resumes reject changing ownership.
Fresh warmstarts may freeze a trained conditioner or re-enable matching text
branches for updates. Frozen payload and conditioner digests reject damaged or
incompatible state before Control replacement. A live load cannot silently drop
an already installed frozen conditioner.

The Control trainer resolves its actual resume artifact before initialization.
MOSS skips its initializer when that resume artifact exists. A complete frozen
checkpoint resumes after the original initialization file is deleted. Directory
ControlNet and LLLite selection still skip incomplete/projector entries and
preserve explicit missing-checkpoint errors.

## Text-cache contract

All four existing text modes remain available: onthefly_gpu, swap_onthefly,
cpu_prefetch and pre_encoded_cache. The frozen payload digest includes canonical
tensor names, values, shapes, dtypes and adapter interpretation metadata. Its
conditioner identity also binds the current frozen DiT/Qwen/tokenizer source,
maximum sequence length and Qwen weight dtype. That signature partitions text
cache keys without changing the latent-cache namespace. Unrelated architectures
and ordinary encoders retain their existing caption/lyrics cache keys.

A different Control residual with the same text payload shares that text cache.
Different text tensors or sequence settings do not. Tests instrument the actual
encoder: the first disk-cache run encodes captions, a subsequent Control export
with identical frozen text reuses the files, and changed text encodes again.
Control-only mutable updates never enter the text payload fingerprint.

Runtime recipes additionally bind training dtype/mixed precision and the frozen
conditioner identity. The ordinary guidance-null cache is valid for this fixed
encoder; trainable text continues using its separate live-null teacher path.

## CPU acceptance

The dedicated suite covers all adapter families and all text modes, actual
Control updates with no TE updates, ordinary/MNT2/GAS4 optimizer continuation,
initializer removal, exact TE tensor export, actual generation and PNG previews,
packed Qwen in FP32/BF16, pixel REPA with a tiny frozen teacher, API create/edit/YAML into an
actual CPU trainer, cache hits/invalidation, re-enabling text on a fresh run and
strict ownership/settings/payload errors.

Generation reloads the same full TE tensor state. One FP32 oracle comparison
showed a maximum absolute embedding difference of 8.35e-7; feature comparisons
use atol/rtol1e-6 while frozen tensors remain bit-exact. This is numerical CPU
acceptance, not a full-size output/quality claim.

The broad matrix passed **317 cases** with **24 CUDA skips**. Four new API-to-CPU
training cases and three new packed BF16 cases passed separately, for **324
distinct CPU passes**. The strengthened live-ownership guard was rechecked in
the precision run. The dedicated frozen suite now contains **48 cases**.

The final counts and source revision are recorded in the
verification receipt（非公開証跡）. Backend
verification uses the repo venv, changed-file compilation and real API/trainer
imports with CUDA initialization stubbed; every harness asserts CUDA remains
uninitialized. No servers were started or restarted.

Frontend static review retains existing flags/error/cancellation paths and adds
initializer-versus-resume and frozen-text guidance. Helper/TSX checks are recorded
separately from owner build/type-check and interactive acceptance. Full/ReLoRA TE
ownership, combined official-weight GPU memory/speed/quality and deferred GPU
combinations remain pending.
