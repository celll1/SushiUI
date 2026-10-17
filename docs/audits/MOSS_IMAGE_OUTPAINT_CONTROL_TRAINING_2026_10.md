# MOSS native outpaint Control training and automatic canvas conditioning

Follow-up 2026-10-18: [edge-extrapolation and corner pin port](MOSS_IMAGE_OUTPAINT_EDGE_PIN_2026_10.md) implements the then-pending automatic edge path. This audit retains the training milestone and its original acceptance scope.

Date: 2026-10-17. Follow-up to the [artifact/input port](MOSS_IMAGE_OUTPAINT_CONTROL_PORT_2026_10.md).
Implementation stays on `codex/moss-image`; main is unchanged at `20b3bf2c`.

## Implemented boundary

The public Control training API accepts `conditioning_mode=outpaint` with native
LLLite Control. Each target image supplies its own crop condition; no paired
reference image is required. The existing shared planner supplies deterministic
seed/item/epoch crops, normalized edge/corner selection and feather selection.
Its existing area clipping and pixel snapping remain in force. Condition RGB,
neutral gray and known-mask semantics use the shared numpy builder. Mask ablation
uses a distinct three-channel outpaint declaration, never the legacy RGB format.
Inline image bytes survive latent encoding until condition construction; one
bucket-sized RGB image is retained for manual previews after byte consumption.

| Existing option | MOSS implementation |
|---|---|
| `outpaint_crop_min_area`, `outpaint_crop_max_area` | Deterministic own-target crop area |
| `outpaint_edge_anchor_prob`, `outpaint_corner_anchor_prob` | Shared anchored placement selection |
| `outpaint_mask_channel` | Four-channel known-mask or explicit three-channel ablation |
| `outpaint_edge_feather_min_px`, `outpaint_edge_feather_max_px` | Deterministic inward condition-mask feather range |
| `outpaint_known_loss_weight` | Known-region weight; unknown weight is one |
| `outpaint_seam_loss_boost`, `outpaint_seam_ring_width` | One/two raw-codec-cell generate-side rings; second ring has half boost |
| `outpaint_seam_grad_lambda` | Prediction-error finite differences across the known/generate boundary |
| `outpaint_loss_normalize` | Divide weighted per-image MSE by its mean spatial weight |

The spatial loss returns to the actual VAE grid before reduction: native MOSS
packs 32 codec channels at H/8,W/8 into 128 channels at H/16,W/16. Loss masks use
area coverage of the hard pixel rectangle at the unpacked grid, so sub-cell
unknown regions retain weight. The separate binary majority-known cell map
identifies seam pairs and diagnostic regions. Feather changes conditioning,
not the hard region used for supervision. Swapped codecs use their own declared
stride/channels; backbone width and restored U-Net feature grids do not define
the loss map. Internal maps carry weight plus explicit known-cell mask (B2HW).
No SD /8 map or guessed interpolation of packed phase channels is used.

The same spatial reduction applies to ordinary/guided flow targets and recovered
x0 reconstruction mixing. Guidance selection, schedules and RMS cap retain their
shared semantics. The optional cross-boundary continuity term is normalized by
valid pair/channel count. Flow diagnostics retain legacy `eps_*` field names for
compatibility; JSONL explicitly identifies `prediction_space=flow_velocity` and
`mask_grid=raw_codec`. Empty masked regions serialize as null in per-item arrays.

Native, restored residual U-Net and parent-token Control keep the DiT/codec frozen.
Existing batch/MNT/OOM transport carries condition and map tensors together.
Continuation requires an exact saved condition recipe including all twelve
options and the raw-grid policy, in addition to frozen-base/topology/codec checks.
Legacy RGB training cannot load either outpaint artifact, including mask ablation.

Scheduled PNG and manual previews build the same crop condition, or accept an
explicit RGBA known-mask image. RNG, component mode and residency are restored on
success/cancellation. Public create/edit/get-params and process YAML preserve all
twelve options. Frontend types, preset/edit keys, explicit request construction
and feather controls are connected; defaults read the existing SSOT.

The existing outpaint generation API can automatically create crop-mask conditions
from its actual aligned canvas and placed rectangle. It supports native four/three
channel artifacts, strength/window, edge feather, rounded condition corners and
per-corner residual attenuation, with unchanged exact final source-pixel paste.
The per-corner field follows Control residency as a nonpersistent buffer and is
resized on each actual restored feature grid. Existing user Control entries may
coexist. Metadata records the artifact identity and actual crop/feather/corner
settings. Generation feather previously lacked frontend type/FormData transport;
that path and its UI were added without a new API default.

## CPU acceptance

See the machine-readable receipt（非公開証跡）
for the final test count and files. Tests use the repository venv, real API/trainer
imports and CUDA initialization stubs, with an assertion that CUDA is uninitialized.

- Independent scalar-loop weighted-MSE/seam and gradient oracle, normalization off/on;
  independent numpy area coverage and one/two-ring oracle.
- Same weighted reduction for guidance targets, direct gradients, and real shared
  Control training with guidance plus reconstruction mixing.
- Native/residual/parent grids, 4ch/3ch, ordinary and MNT2/GAS4 continuation;
  frozen-base exactness, updated Control tensors and optimizer moment comparisons.
- Strict condition-recipe changes refused on resume, native outpaint format readback.
- Scheduled PNG, manual source/dataset previews, RNG/mode restoration and cancellation;
  inline-source consumption and preview retention.
- Actual paired Full VAE migration to scale2/C1 and scale16/C3, then inherited outpaint
  Control updates/artifact reload and previews on the restored physical target grid.
- Production manager automatic canvas generation, source-pixel exactness, actual
  metadata and explicit rejection of unsupported edge-extrapolation mode.
- Spatial residual gate suppresses selected image tokens and leaves text untouched.
- Actual HTTP POST/PUT/GET and process YAML round trip for every outpaint option;
  strict invalid-option refusal.
- Existing RGB Control/preprocessing, MOSS generation/U-Net Control, shared guidance
  and SD guidance regressions; frontend preset/edit/transport tests and TSX syntax.

## Remaining acceptance and work

No GPU was queried or used. Official-weight outpaint training, visual quality,
convergence, GPU memory/throughput and the full dtype/Block-Swap cross-product are
not accepted by tiny CPU evidence. Fresh topology edits during Control training,
disk latent caches and SD Control artifacts retain their existing refusal.
Automatic edge-extrapolation generation has an explicit pending boundary; the
crop-mask path does not silently substitute an RGB edge detector. Learned
preprocessor weight/quality cross-products remain pending separately.

Frontend build/type-check and live owner UI/REST acceptance remain owner tasks.
Static review covered defaults, API types, preset/edit/send paths, mode switching,
preview cancellation, error propagation and generation metadata. No servers were
started, stopped or restarted. Other pending MOSS options remain in the full
405-default / 445-row census; this is not completion of the overall integration.
