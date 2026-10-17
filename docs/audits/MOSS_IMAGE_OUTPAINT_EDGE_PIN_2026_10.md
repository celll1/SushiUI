# MOSS automatic edge Control and corner pin relaxation

Date: 2026-10-18. Dedicated branch `codex/moss-image`; read-only main remains
`20b3bf2c`. This follows the [outpaint training/canvas port](MOSS_IMAGE_OUTPAINT_CONTROL_TRAINING_2026_10.md).

## Implementation table

| Existing surface | Native MOSS implementation | CPU evidence |
|---|---|---|
| `outpaint_controlnet_mode=edge_extrapolate` | Native RGB preprocessor Control; shared placed-image-only edge detection, boundary crossing fit and extrapolation | Exact condition/confidence equality with common Canny builder; generated fill does not affect either |
| `outpaint_controlnet_detector` | Canny / opt-in lineart / lineart_anime; existing unavailable-detector fallback retained | Actual Canny executed; both learned-detector success/failure contracts exercised with deterministic stand-ins, no weight download |
| `outpaint_controlnet_depth`, `outpaint_controlnet_taper` | Shared finite-depth confidence taper; same field gates native image-token residuals | Depth/taper sensitivity, hard-zero known pixels in gate, default shared call compatibility |
| No eligible crossing | No automatic Control entry; requested mode and skip reason retained | Exact generated PNG pixels versus disabled, including an existing user Control |
| Artifact compatibility | Same header validation as native weight loader, before detector execution | Native model/config, topology, codec, positive rank/channel and RGB/outpaint semantic checks; incompatible no-edge requests still fail |
| Strength and guidance window | Existing Control stack scheduling | Zero strength or zero interval reproduces disabled pixels; nonzero effect, deterministic repeat and cleanup on native/residual/parent grids |
| `outpaint_pin_corner_relax_radius_px`, `outpaint_pin_corner_relax_min` | Crop-mask-only source-keep relaxation at four rect vertices; independent of Control residual gate | Raw-codec phase oracle; native/residual/parent and real scale2/C1, scale16/C3 migrated codecs; disabled equality and exact final placed-image pixels |
| Actual metadata | Requested/actual detector, fallback exception class, crossing count, condition/gate SHA256 and support, pin requested/applied state | Real `/api/v1/generate/outpaint` multipart requests, isolated gallery DB and persisted PNG round trip for edge/crop |
| Frontend | Native edge/crop compatibility text, existing detector/depth/taper/pin controls and multipart/restoration paths retained | 27 helper/static tests including TSX syntax; owner build/type-check pending |

Edge extrapolation drives an RGB Control trained for the chosen edge detector;
an arbitrary RGB/depth/style Control is not automatically an edge specialist.
The continuation geometry remains a heuristic, not an inferred ground truth.
The shared fitter's support/coherence/angle rejection, ambiguity handling, strand
cap, ray-length cap and supersampling are unchanged. Canny requires no weights.
Learned detector quality and installed weight compatibility remain unaccepted;
actual fallback is now observable instead of being mislabeled as the requested detector.

Both automatic modes reuse the existing native Control stack, including stage-
aware spatial resizing and user Control coexistence. Crossings are computed only
from the actual placed crop, never generated fill. No crossing leaves the
sampling route unchanged. Mode/format/model/codec/topology validation is shared
with native loading and runs before any detector; headers do not allocate the
Control model. Tensor/shape/FP32/finite validation still runs when loading an
active artifact. Header-only validation of a skipped artifact is not tensor validation.

## Corner pin geometry

The pin field uses the shared cosine corner gate and its quarter-side radius
clamp. Radius zero or minimum one leaves the old mask object/path untouched.
For an active field, MOSS area-resizes it to its **actual target VAE grid**,
then packs the four spatial phases in the same channel order as the codec,
repeating them across physical codec channels. It changes only the source-keep
weight: `generate_mask = 1 - (1 - old_generate_mask) * packed_corner_field`.
The shared flow runtime already accepts full-channel edit masks and applies the
same source projection to ordinary updates and Heun corrector trials. No raw
phase is substituted by a packed-cell scalar. Restored U-Net feature resolution
and backbone width do not select the codec grid.

This affects the intermediate latent trajectory. Pixel compositing and final
outpaint paste still preserve the actual placed source exactly. The two options
apply only with enabled automatic crop-mask Control, as on the original route.
Metadata distinguishes requested enablement from actual application (for example,
a zero-strength editing request can return before encoding/sampling).

## Verification

Final related backend CPU regression: **202 passed**, 58.72 seconds. It includes
37 new edge/pin cases, native/RGB/outpaint Control, restored U-Net Control,
self-supervised Control training and continuation, guidance, production manager
and real ASGI/gallery persistence suites. No GPU context is initialized: the
venv harness stubs CUDA initialization and asserts the pre/post state. All changed
Python files compile; real API/trainer/Control module imports pass.

After final metadata/spec review, the focused **37 cases passed** again (11.38 seconds, overlapping the full regression), together with OpenAPI YAML parsing and changed-module compile/import checks.

Frontend: **27 passed**, with multipart key/restoration checks and TSX syntax.
Static review covered mode selection, defaults, API serialization, preservation,
error propagation, cancellation and metadata. Build/type-check remain owner tasks.

Machine-readable receipt（非公開証跡）.
No servers were started/stopped/restarted, no GPU was queried or used, and no
original large weights were downloaded or retained for this port.

## Remaining acceptance

Official-weight edge/outpaint quality, training convergence, GPU memory/throughput,
all sampler/dtype/Block-Swap cross-products and learned detector weight/quality
acceptance remain pending. Native/residual/parent CPU edge generation and
scale2/16 CPU pin generation do not prove those cases. Other remaining MOSS
options continue to be assessed in the complete training census and canonical
implementation table; the overall integration goal is still active.
