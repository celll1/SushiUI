# Conditioning during partitioned image generation

The four image operations and loop generation carry the same partition settings.
Defaults come from `backend/api/param_defaults.py`. `off` retains the ordinary
path; `auto` resolves a new plan for the current canvas at every request.
Manual layouts and auto plans use the active codec grid, including alignment
and required halo. An impossible ceiling produces an error instead of reducing
the halo or dropping a condition. Partitioning changes spatial model context;
it does not promise equivalence to full-canvas attention or normalization.

| Architecture / setting | Residual ControlNet | Reference Guide | Style Transfer |
|---|---|---|---|
| SD1.5 / SDXL: `sd_partition` | Yes | Yes | Yes |
| Anima: `anima_partition` | No compatible learned module | Yes | Yes |
| Qwen-Image 2.1: `qwen_image_21_partition` | No native residual ControlNet | Yes | Yes |
| Ming-Image 0.1: `ming_image_01_partition` | No native residual ControlNet | Yes | Yes |

These are composition capabilities, exposed as `partition_conditioning` by
`GET /api/v1/models/current`. Native restrictions on attention, codecs,
wrappers and other simultaneous features still apply. Anima spatial block
operators retain their existing style refusal. SD prediction caches, NAG and
compiled UNet forwards are refused in partition mode. Anima prediction caches
and branch guidance wrappers are also refused. Existing LoRA sessions remain
on the underlying model; partition executors do not copy or replace weights.

## Spatial ControlNet

SD uses its existing preprocessing on the full condition image once. Each
ControlNet receives the same noisy target input, timestep, text/CFG conditioning
and aligned input box as the UNet. Coordinates are mapped from the shared canvas
to the condition image and each residual stage. Residuals are consumed one region
at a time; multiple networks retain their weights and active step windows.
Outpaint control masks are cropped in the same coordinate system. Codec-swapped
models map the external state and its tracked noise to the native control input.
Partitioned SD also combines residual ControlNet with single/multiple Style
references: control residuals are evaluated separately for conditional and
unconditional target calls. Reference capture omits target ControlNet; only the
conditional target receives the style bank. Guide can update the resulting
shared trajectory afterward.

This path accepts residual `ControlNetModel` weights. LLLite conditioning hooks
and other adapter formats are outside this contract. The UI identifies selected
LLLite entries as unavailable, and the backend checks the actual file type before
installing hooks. Failed loads fail partition requests instead of silently
removing a requested condition. SD ControlNet weights cannot be applied to Anima
through cropping alone: their residual injection interfaces differ.

## Reference Guide

The clean reference and fixed reference noise are prepared once on the entire
active-codec canvas. A guide blends the assembled state once after an accepted
sampler step, using the scheduler's actual next noise level. It is independent
of the number of regions and CFG branches. Multiple guides retain their order,
strengths and windows. Predicted-clean previews and codec noise tracking receive
the same update; existing inpaint/outpaint protection is then preserved.
Ming Layer's auxiliary frame is excluded from direct guide mixing.

Anima, Qwen and Ming use the common flow blend; SD retains its native scheduler
conversion. No independent VAE encode or noise draw is performed per region.
New loop canvases prepare the reference again from the original input.

## Whole-reference style banks

Style captures the entire reference field and shares its K/V with every target
region. It does not crop the corresponding fragment from a style image.
The existing `max_target_tokens` ceiling also bounds the total reference capture
grids, divided across the reference images. The public paths choose a bounded
reference resolution before VAE encoding, retaining the whole field and model
alignment. Qwen also accounts for
the unchanged native image prefix in this capture budget; Ming counts target
frames. A budget below the minimum aligned reference canvas is rejected.

Direct sampler callers supplying prepared references also receive nearest
subsampling when necessary, preserving the Gaussian noise marginal without
drawing from the target generator. This changes
reference detail at a lower capture resolution; it is not a full-resolution
style-equivalence guarantee. Default raw-reference Values support different
bank and target lengths. With controlled `target_adain` Values, unequal lengths
use the reference pattern with target statistics as the base, since a global
bank has no positional correspondence with a target tile. Equal-length behavior
is retained.

Capture runs once per active reference per step. Conditional target regions
reuse that bank; unconditional branches follow each architecture's existing
style contract. Qwen bypasses prefix prediction caches during injection. Ming
sets style geometry for each actual input region and excludes Layer's auxiliary
frame. Anima assembles its optional local refiner inputs before refining once.
Request-scoped bank ownership and native style scopes clear stores, contexts
and hooks on success, cancellation and exceptions.

## Preview and saved metadata

All architectures send executed layouts through WebSocket `partition_actual`.
The legacy `anima_partition_actual` event field remains compatible. Saved image
metadata uses the architecture-specific `*_partition_actual` field. Preview and
enlarged views draw only validated executed cores; an auto setting alone is not
an executed layout. The boundary toggle is shared between these views, and full
canvas results clear a preceding result's layout. Boundaries are display overlays
and are not burned into exported images.

The layout editor is an estimate. The backend can enlarge inputs for codec or
U-Net alignment/halo, and records the final inputs and largest token count.
SD's pixel stride is served from the active codec instead of assuming factor 8.

## Verification

CPU integration covers actual SD UNet/ControlNet and public txt2img/img2img/
inpaint samplers, FP32/BF16, CFG, multiple controls, masks, swapped codecs and
Gaussian tracking. Anima tests include guides, Style, hybrid U-Net, local
refiners, installed LoRA preservation and failure/reuse. Qwen exercises packed
coordinates, style/Guide/CFG and tracked noise. Ming tests include native
Design/Layer, multiple styles, guides and processor restoration. These tests
establish execution contracts; real-weight image quality and memory measurements
must be evaluated separately from CPU numerical evidence.
