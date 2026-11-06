# Image conditioning composition audit — 2026-11-06

## Shared contracts and changes

Image condition decoding and source reuse now share an architecture-neutral
entry path across txt2img, img2img and inpaint; outpaint delegates to the image
operation. Invalid selected images fail instead of disappearing. Ordered
ControlNet, Reference Guide and Style Transfer entries stay distinct. Omitted
mode fields resolve from their own central defaults, with explicit values taking
precedence. This fixes minimal MOSS guide requests inheriting learned-ControlNet
preprocessing and strength defaults.

Control-image preprocessing uses the shared strict processor, preserves alpha,
and runs once before architecture dispatch. Iris resolves after its own source
resize and inverse-mask preparation while sharing the same processor. Request
cleanup restores the original input list; LoRA and style ownership remain with
their existing sessions. The shared hook scope removes only its own handles,
including on failure and in nested scopes.

The new Anima loader accepts the named sd-scripts LLLite v2 format. Its condition
encoder and equation follow the [pinned upstream source](https://github.com/kohya-ss/ComfyUI-Anima-LLLite/tree/b7495bd8eb876e334509976896702484ed19cdbb).
It strictly restores weights, validates projection targets against the loaded
base and supports ordered multiple controls, per-projection strength and inclusive
step windows. Four-channel controls use explicit alpha as the known mask; the
encoder receives the inverted binary inpaint mask expected by the weights.

The encoder runs once on the full fine-token canvas. Features are cropped using
the partition's global coordinates and pooled for coarse U-Net visits; repeated
region/grid features are cached within the request. Target control is omitted
from style-reference capture. Input hooks run outside the existing composite
adapter, preserving the operation on both the base and LoRA branches. The API
model-info result and shared selector expose Anima v2 and its exact weight names.
Partition LLLite support is served explicitly; legacy SD LLLite remains separate.

## Other defects found by the cross-architecture checks

SD1.5/SDXL text LoRA broke with the installed flat CLIP hierarchy. Training now
discovers either CLIP layout while retaining canonical checkpoint names.
Generation remaps canonical names to flat live targets and uses public PEFT
injection/state functions when the Transformers loader imports unavailable
tensor-parallel helpers. The temporary loader binding is restored in `finally`.
This compatibility path covers unsharded loading; tensor-parallel/hotswap use
requires a compatible dependency combination. No packages were changed.

MOSS fresh target-channel VAE initialization lacked the clean-readout completion
already present for Anima. Calibration restoration and the readout fit are now
shared, with explicit inner/outer patch order supplied by each architecture.
MOSS stages text and calibration examples through its own packed codec boundary,
fits the clean head before publishing readiness, restores modes/devices and
updates EMA afterward. This is initialization work, not work added to each step.

Ming's stale style-transfer capability refusal was removed: its native
implementation already runs the feature. This does not enable foreign
ControlNet weights.

## Architecture boundaries

Shared request handling does not make learned weights interchangeable:

| Target | Learned control boundary |
|---|---|
| SD1.5 / SDXL | Their own U-Net residual ControlNet or compatible SD LLLite weights; SD partitions currently use residual controls. |
| Anima | Anima LLLite v2 image-projection weights; native, partition and hybrid execution are exercised below. |
| MOSS / Iris | Their native control formats, dimensions, codec and conditioning declarations; existing native ownership remains authoritative. |
| Qwen-Image 2.1 | Original Qwen-Image ControlNet targets a different latent/model layout; it is not a compatible 2.1 control artifact. |
| Z-Image, FLUX.2, Lens, Krea 2, Ideogram 4, MiniT2I, SenseNova, Chimera, Ming | SD/Anima control artifacts cannot be transplanted into these projection/residual layouts. Missing native format executors are implementation gaps, not proof that the architecture cannot support controls. |
| Video | Image ControlNet lacks the model's temporal layout and frame/noise contract. Native keyframes/reference-video conditioning is a separate path. |
| Audio | Image spatial conditions lack the model's audio representation and conditioning encoder. Native audio-reference mechanisms are separate. |

LoRA algorithm/decomposition capability continues to come exclusively from
`core/adapters/capability.py`; neither the position branch nor control hooks
expand that table. Matching target shapes and checkpoint topology are still
required. No claim is made that every missing native ControlNet, image-guide or
style executor has been implemented, or that every advanced style option works
on every architecture. The shared intake and existing typed execution paths are
the verified scope of this change.

## Evidence and limits

Synthetic CPU tests exercise real adapter save/load, stacking and unload paths;
guide/style/control execution; global partition crops; exception cleanup; and
fresh swapped-codec initialization. Anima combines learned position, U-Net,
partition, multiple controls, LoRA, Style Transfer and Reference Guide in the
same sampler. A final-step guide is checked against its exact blended result.
The independent v2 equation and full-canvas crop comparisons check numerical
behavior rather than hook installation alone.

The final combined CPU regression suite passed 1,111 tests. The isolated
frontend type check and production build passed, as did 153
frontend contract tests. All changed backend files were compiled and imported
with CUDA initialization stubbed. GPU quality, CUDA resource use and production
adoption remain separate checks. The running training process, dataset/config
and external power cap were not changed. Evidence stays in the registered local
probe directory; no user content or model weights are published.
