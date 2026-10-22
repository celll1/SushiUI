# MOSS single-frame and RGBA VAE training

2026-10-19, `codex/moss-image`. CPU-only work; no CUDA initialization, server
lifecycle operation or deployed-weight write.

## Implementation

MOSS already supports diffusion checkpoints using Qwen image codecs. Standalone
VAE training now consumes their raw module with one frame per static image.
Known supported frame classes are `AutoencoderKLQwenImage` (Diffusers RGB and
vendored Ming RGBA) and `AutoencoderKLQwenImage21`. Explicit raw directories and
MOSS embedded/declared target codecs resolve the correct class; other 5-D
codecs remain refused. Multiple encoded/decoded frames fail instead of being
silently truncated. No wrapper prefixes enter checkpoint or export state.

The codec config selects RGB/RGBA pixel channels and spatial compression.
RGBA loading preserves alpha, including deterministic validation crops; RGB
inputs supply opaque alpha. MSE/L1/pattern terms supervise all channels, while
LPIPS/YCbCr/invented-HF operate on RGB. RGBA requires positive MSE or L1 before
optimizer construction. Training/validation resolution must divide by the
codec's actual spatial scale. No API options/defaults were added.

Qwen decoder/encoder `conv_out` scope includes `norm_out`. Encoder training
retains both gates and the existing requirement that the decoder also trains.
Its 5-D Gaussian KL includes latent width left over by Diffusers' three-axis
reduction, before the existing per-image pixel-count normalization. The raw KL
is checked against an independent all-element Gaussian formula and gradient.
Shared VAE source facts now report Ming RGBA output channels from its symmetric
`input_channels` config when no separate output field exists.

## Acceptance boundary

| Surface | CPU evidence | Limit |
|---|---|---|
| Actual codecs | Native Diffusers Qwen RGB, Ming Qwen RGBA and vendored Qwen2.1 RGBA | Tiny configurations, FP32 |
| Source forms | Explicit directories and MOSS embedded Full codecs | Existing Base/SFT/native/sharded/locator proof remains in the base audit |
| Decoder selection | all/up_blocks/mid_block/conv_out, three codec classes | Frozen complement fingerprint unchanged |
| Alpha | Exact PNG channel/crop/validation values, opaque RGB conversion, actual alpha output-row update | Straight RGBA supervision, not an alpha-aware perceptual metric |
| Reconstruction | Actual encode/decode/backward/update, named AdamW checkpoint continuation and export/reload | Selected deterministic CPU cases |
| Encoder | Three actual Qwen encoders update under both gates; remaining frozen state unchanged | New latent distribution, not drop-in compatibility |
| Full loop | RGBA PNGs, mixed crops, GAS2, EMA/no-EMA exports and validation | num_workers=0 |
| Public API | Real ASGI create/GET/PUT, temporary DB and worker config from Qwen2.1-bundled MOSS Full | No owner-server restart/live browser acceptance |
| Refusals | Unknown 5-D codec, inconsistent channels, missing alpha loss, codec-misaligned dimensions and extra frames | Full video training remains separate |
| Official native codec | Repeated official FLUX.2 CPU output update; frozen encoder/BN unchanged | 64px output scope only; no official Qwen weight/quality claim |

## Verification

Focused tests live in `moss_image_vae_frame_training_test.py`. Shared VAE
refusal/scaling/crop/LR/loss/source regression: **372 passed, 1 skipped,
160 subtests passed**, exit 0 (`tmp/moss_vae_frame_cpu.xml`). The skip is the
existing multiprocessing crop check: a Windows DataLoader worker exits
unexpectedly in this execution environment; nonzero workers are not accepted.

MOSS loader/public training/swap and Qwen/Ming VAE alignment integration:
**133 passed**, exit 0 (`tmp/moss_vae_frame_integration.xml`). These suites overlap;
their counts must not be added as distinct tests. The focused frame/loss checks include an actual 128px MOSS saved Qwen2.1
forward/backward with nonzero pattern/invented-HF terms, independently summed
weighted total and alpha-row update. The 64px test initially had no valid
invented-HF windows after its 48px border exclusion; the accepted fixture uses
128px without changing the loss definition.

The repeated official native CPU receipt（非公開証跡）
records unchanged FLUX.2 encoder/BN, a real decoder-output update and an
uninitialized CUDA runtime. No official Qwen weights were loaded.

Backend changes receive `py_compile` and guarded real imports; CUDA remains
uninitialized. UI source review covers unchanged defaults/types, codec source
selection, restore/submit/error state and encoder acknowledgement. Existing
training contracts pass (71 tests). TypeScript and isolated production build
both exit 0: `outputs/frontend-verification/moss-vae-frame/check-iYPhxw/report.json`
on the owner's verification volume. OpenAPI describes raw frame/alpha semantics.

Final focused frame/KL/native-loader regression: **69 passed**, exit 0
(`tmp/moss_vae_frame_final.xml`), including the explicit unknown-video refusal.
Ten changed/new Python files compile and guarded real imports pass.
Machine-readable verification（非公開証跡） records
suite overlap, the worker skip, frontend results and official-native receipt.
OpenAPI YAML and the actual `VaeTrainingDefaults` description also validate.

## Remaining work

No full video-sequence training, non-Qwen 5-D codec acceptance, physical GPU
behavior, official Qwen weight training, perceptual-network execution, convergence
or quality claim. A trained codec export does not silently override a saved
Full artifact's hash-bound codec; rebinding remains explicit. Model-source
extraction for unrelated architectures keeps its existing limitations.
