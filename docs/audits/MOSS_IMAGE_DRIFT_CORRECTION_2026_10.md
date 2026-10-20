# MOSS measured VAE DC correction

MOSS now honors the existing `vae_drift_correction` flag for img2img, inpaint
and outpaint. Its default remains false in `param_defaults.py`. The capability
schema now advertises the implementation and no longer emits the old unsupported
warning for MOSS. Other architectures retain their existing support boundaries.

## Measurement and application

The prepared target RGB image is encoded once through the existing active-codec
boundary using posterior mode. When correction is enabled on an active edit,
its single-source packed latents are decoded once before batch repetition and
denoising. This reuses the existing encoder output, the codec's normalization
and packing, and its current tiling flag. All batch outputs share this measured
reference; enabling the option adds one reference decode and no extra encode.

The FP32 RGB bias is
`mean(clamp(reference / 2 + .5)) - mean(clamp(prepared_pixels / 2 + .5))`, with
means over batch/spatial dimensions and bounds [0,1]. Final decoded pixels are
clamped, optionally Color-Flattened, then have this bias subtracted and are
clamped again before uint8 conversion. This matches the existing SD correction
formula and order. Alpha is untouched by these RGB passes. Inpaint compositing
and outpaint's original-rectangle paste happen afterward, keeping their source
protection contract. Preview latents remain unchanged.

The reference depends on the prepared source, active codec, compute precision
and tiling; it is independent of denoising strength. With latent resize, the
prepared target image has already completed that requested resize round-trip:
correction measures the editing encode/decode that follows it. Clipping can leave
residual mean error; this operation does not promise perceptual reconstruction
or restoration of high-frequency detail.

Disabled requests preserve the old pixel quantization and add no codec work.
Zero-strength edits and empty repaint masks perform no correction. They retain
the existing image/latent resize behavior. Source-free calls record no source
and perform no reference decode. Invalid flag types refuse before codec work.
A reference decode/finite-value failure aborts the requested operation; it is
not silently reported as applied. Existing cleanup and cancellation surround the
measurement and release components before the next request.

## Requested and effective metadata

`moss_image_actual.postprocessing.vae_drift_correction` contains `enabled`,
`applied`, completed `reference_decodes`, `rgb_bias`, `input_basis`, `units` and
`reason`. The bias uses [0,1] RGB units and the basis is the prepared target.
PNG JSON and DB parameters retain the requested flag and effective receipt.
The flat compatibility chunk is omitted when MOSS explicitly did not apply the
option. Gallery preserves the requested enabled state and adds `(not applied)`
for such results. Structured and JSON-string receipts are supported; malformed
or older receipts remain unknown. Saved files/warning histories are not changed.
Earlier MOSS files whose true flag was ignored reproduce their previous decode
behavior by selecting false; honoring true now intentionally changes pixels.

OpenAPI documents all three requests and the requested-versus-effective output
field. Existing Form defaults already use the SSOT. Frontend transports now
send supplied boolean values and omit null/undefined, leaving omitted defaults
to the server. Existing controls, schema overlays, queue/loop inheritance,
request/error/cancellation paths and gallery reuse were reviewed.

## CPU acceptance

The three initial capability/pixel/PNG checks fail on the unchanged parent.
Final verification reports **314 passed**, including **65 new cases**. Independent
NumPy FP64 mean/pixel oracles cover all three edit modes, image/latent resizing,
one/two-output batches, Color Flatten on/off and exact protected pixels. Native
tiny FLUX.2 and normalized swapped RGB codecs at scales 2/8/16 are checked,
including FP32/BF16 swaps. Mean comparisons allow FP32 reduction round-off and
uint8 comparisons allow at most one level. Default-disabled quantization and
reset are byte-exact. Synthetic RGBA checks retain alpha. Tiling flags, strength
independence, no-source/passthrough, bad flags, reference failure/nonfinite values,
cancellation and subsequent recovery are checked.

Real HTTP requests save PNG JSON, flat chunks and gallery serialization. An
early test used a nonexistent DB attribute; the actual value is derived by the
existing `to_dict()` serializer from JSON parameters, which is now checked.
Parent-hybrid U-Net, LoRA, Control, CFG/SLG and CPU transfer simulation preserve
resident/streamed pixels and restore weights/hooks for Euler, ancestral DPM2 and
PNDM. The stochastic comparison explicitly pins ancestral seed 71; its initial
-1 fixture sampled different seeds and was corrected without changing numeric
tolerances or production sampling behavior. This is CPU transfer evidence,
not physical GPU acceptance.

A separate read-only load of the deployed official 32-channel VAE passes the
same FP64 mean oracle and matches corrected uint8 pixels exactly. Its packed
source shape is `[1,128,3,4]`; before/after file hashes match, global RNG is
unchanged and CUDA remains uninitialized. This check uses the VAE alone, not
official full-model generation. Source/weight/pixel hashes are in the receipt.

Changed Python compiles and real API/trainer imports run under CUDA guards.
Frontend contracts report **22 passed**; isolated type-check and production
build both exit 0 with existing dependencies. Browser work and GPU execution
are not performed. Training's 410-default / 450-row census remains byte-identical.
Official-weight GPU quality/performance and remaining cross-products remain
pending. Counts, commands and hashes are in the CPU receipt（非公開証跡）.

After all CPU and frontend handles became terminal, five owned literal pytest
roots were checked for reparse points and removed (1,648,935,617 bytes).
Logs/XML, receipts and isolated frontend reports remain. Deployed model files
and original gallery data were not removed.
