# MOSS edit input resizing

MOSS img2img and inpaint now consume the existing `resize_mode` and
`resampling_method` controls. The previous implementation always resized RGB
images and masks with Pillow Lanczos. Inpaint's frontend sent both controls,
but the multipart handler omitted them. The handler now declares and forwards
them; touched defaults read `IMG2IMG_DEFAULTS` / `INPAINT_DEFAULTS`. Frontend
transport sends supplied values and lets the server supply omitted defaults.
OpenAPI includes both fields, values, examples and MOSS-specific semantics.

## Operation contract

- `image` uses the selected Pillow Lanczos/bicubic/bilinear/nearest filter for
  source pixels and masks. The default preserves the previous pixel path.
- `latent` aligns each original source dimension down to the active codec's
  pixel boundary, with a minimum of one boundary unit, then deterministically
  encodes posterior mode. It interpolates physical raw codec latents and
  decodes back to RGB before the existing editing encode and denoising path.
  Even zero denoising or a black repaint mask performs this selected VAE
  round-trip. These cases return the prepared target image without denoising.
- Interpolation runs in FP32 and returns the codec dtype. Nearest uses PyTorch's
  nearest coordinates; bilinear/bicubic use half-pixel coordinates with
  `align_corners=False`. Lanczos uses a separable radius-three sinc kernel,
  half-pixel centers, clamped edge extension and downsampling antialiasing.
  It is not the shared legacy scipy cubic-spline approximation.
- Temporary resizing stays inside the physical codec's raw domain. It does not
  interpolate MOSS's outer 2x2 pack, phase-dependent FLUX.2 BatchNorm values,
  calibrated bridges or normalized wrapper channels. An earlier implementation
  using inverse normalization exposed BF16 pixel differences of 14–21 on tiny
  random codecs; direct raw encode/decode eliminates that extra quantization.
- Replacement codecs retain their declared input channels, independent single
  frame and pixel transform. Opaque alpha is supplied for RGBA encoders; MOSS
  editing still exposes RGB. The existing rejection of legacy source-grid
  codec artifacts remains in place.
- Masks use the chosen pixel filter and existing blur. Final inpaint protection
  is relative to the prepared target source. Outpaint retains its existing
  original-source paste. Color Flatten remains after final decode and before
  protected composition; it is not applied to latent-resize preparation.
- The VAE's current tiling setting applies before the temporary round-trip.
  Work runs inside existing component/adaptor cleanup, with cancellation before
  and after preparation. Invalid methods/modes refuse before codec execution.

`moss_image_actual.input_preparation` records mode, method, original/target
sizes, aligned encoder size, actual VAE round-trip and `raw_codec` interpolation
when used. Existing PNG JSON metadata keeps this receipt and requested controls
for replay. No sampler/training objective or model weight changes.

## Verification boundaries

CPU verification uses the repository venv, compilation and real API/trainer
imports with CUDA initialization guarded. Independent scalar Lanczos weights,
physical raw codec oracles, real HTTP routes and saved PNG receipts cover the
new operation. Real normalized swapped codecs at scales 2/8/16 are checked in
FP32 and BF16 with exact output pixels. Tiny actual Qwen RGB, Qwen RGBA and
Qwen-Image 2.1 single-frame VAEs exercise the five-dimensional boundary.

The focused backend/codec/HTTP regression reports **112 passed**. The final
extended command, including all **43 new edit-resize cases**, reports **656
passed / 42 skipped**, exit 0. Skips are 36 actual-CUDA training-preview cases
and six actual-CUDA mutable-training cases. No skip was added. Frontend contracts
report **18 passed**; isolated no-emit type-check and production build both exit
0. Existing warnings concern pytest import rewriting, NumPy/diffusers and
Pydantic deprecations; no source errors remain in these scoped checks.

The deployed official FLUX.2 VAE is also loaded alone on CPU, read-only, and all
four methods match physical raw encode/interpolate/decode pixels exactly.
Its source raw shape is `[1,32,6,10]`, target `[1,32,4,8]`; global RNG remains
unchanged and CUDA remains uninitialized. Its config/weight hashes and pixel
hashes are retained in the evidence receipt. This does not accept full-model
GPU generation or perceptual quality.

Frontend source review covers existing controls, defaults loaded from the
schema, optional request fields, queue/loop reconstruction, Control's existing
image-mode override, cancellation and error paths. The controls and their
state flow already existed; the transport no longer invents fallback values.
Browser interaction and GPU verification are not performed. Broader unrelated
shared quantization failures recorded by the preceding Color Flatten audit
are not repaired or rerun as part of this scoped change. Training's finite
410-default / 450-row option census remains byte-identical.

Counts, commands, source hashes, frontend build report and remaining boundaries
are in the CPU receipt（非公開証跡）.

After all CPU handles became terminal, four literal owned pytest roots were
checked for reparse points and removed (1,847,690,081 bytes). Logs/XML, receipts
and isolated frontend reports remain; deployed model files are unchanged.
