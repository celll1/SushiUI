# MOSS-Image ConvRot deployment receipt, 2026-10-17

The pinned Base and SFT DiTs are converted under the requested model root,
in separate `base/transformer` and `sft/transformer` packages. Select each
`diffusion_pytorch_model.safetensors.index.json` (or its variant directory).
Each package retains LICENSE, model card, original source index, native config
and conversion manifest. The manifest records every pinned source SHA256,
converted shard SHA256, tensor census and per-layer reconstruction error.

| Variant | Original source bytes | Converted bytes | Shards | ConvRot Linears | Strict CPU load |
|---|---:|---:|---:|---:|---|
| Base | 10,164,664,216 | 5,187,488,720 | 3 | 262 | Passed |
| SFT | 10,164,664,216 | 5,187,488,720 | 3 | 262 | Passed |

Evidence: Base receipt（非公開証跡）,
SFT receipt（非公開証跡）.
Load checks validate the actual full42-block artifacts against native module
shapes and markers, matching the manifest's exact quantized layer set, preserving
FP32 scales/RoPE and remaining on CPU without initializing CUDA. The recorded
load duration includes a warm-cache memory-mapped load, not forced disk reads
or a controlled speed benchmark. Source hashes were verified during conversion;
this audit does not pretend to rehash now-deleted originals.

IO, timestep/shared/head modulation and other excluded tensors remain floating
within the packed artifact. No second complete original DiT checkpoint remains;
both task-owned source-staging directories are absent. The Base download had a
confirmed terminal read timeout; continuation validated the HTTP Range offset
and completed remaining bytes before rechecking the full source SHA256. No
second writer was started while an old converter was live. The tool now holds
an exclusive per-artifact lock, tested for success/failure cleanup and collision.

The tokenizer and native FLUX.2 VAE are shared once. Their acquisition verifies
pinned Git blob IDs for small files and the publisher LFS SHA256 for VAE weights,
and writes a separate assets manifest. The VAE is a required retained component,
not a duplicate unquantized DiT. Shared Qwen3.5 ConvRot acquisition completed all
four shards (9,879,039,720 converted bytes from16,785,478,992 source bytes), with
verified manifests and no source staging retained. Actual official TE+DiT+VAE
GPU generation is separately scoped in
[MOSS_IMAGE_GPU_GENERATION_2026_10.md](MOSS_IMAGE_GPU_GENERATION_2026_10.md).

CPU native/conditioning/runtime/text/component suites currently pass57 cases.
The actual small-class assembly produces finite32x48 RGB through Qwen3.5,
MOSS Euler denoising and FLUX.2 VAE decode. That random-weight fixture is not an
actual-weight image-quality, live REST/UI, training or GPU acceptance receipt.
Production generation/API/frontend wiring now has73 CPU cases; training and broader shared parity remain active work.
