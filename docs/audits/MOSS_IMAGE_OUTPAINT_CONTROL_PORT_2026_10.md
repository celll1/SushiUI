# MOSS crop-mask Control artifact/input port

Follow-up: [outpaint training and automatic canvas implementation](MOSS_IMAGE_OUTPAINT_CONTROL_TRAINING_2026_10.md). The status below records the earlier artifact-only checkpoint.

Date: 2026-10-17. Status: artifact and prepared-condition generation implemented;
public outpaint training and automatic outpaint-canvas conditioning remain pending.
This is the first required port for the existing twelve outpaint training controls,
not a claim that those options are now enabled.

## Implemented

`MossImageControl` accepts the existing RGB input unchanged, or explicit outpaint
mode with four crop-RGB/known-mask input channels. Three-channel mask ablation is
an explicit outpaint contract as well. The shared conditioning encoder already
parameterizes its input width; the MOSS owner now supplies it explicitly.

The separate `moss-image-control-outpaint-v1` format declares mode, input width
and `crop_rgb_known_mask_v1` (or explicit RGB ablation). Topology and codec
geometry metadata retain their existing strict checks. Old RGB formats remain
unchanged. Missing/contradictory outpaint declarations, legacy-format four-channel
tensors and incorrect input-convolution width fail closed before execution.
FP32/finite artifact requirements and atomic writes remain in force.

Discovery/MMB inspection recognizes the new native format. Prepared generation
conditions accept canonical float HWC arrays or single-image BCHW tensors in
[0,1], and explicit RGBA images whose alpha represents the KNOWN mask, not visual
transparency. RGB images cannot silently synthesize that fourth channel.
Prebuilt arrays/tensors must already match output geometry. Image resizing treats
RGB and mask separately, retaining nearest-neighbor mask values. Metadata records
mode and input width alongside existing weights/window/topology/codec details.

The canonical numpy condition from `core.utils.crop_mask_condition` retains its
exact neutral-gray RGB and known-mask values through this input port. An uploaded
8-bit RGBA file has its ordinary PNG quantization; no equivalence to unquantized
float neutral gray is claimed.

## CPU evidence

`backend/tests/moss_image_control_outpaint_port_test.py` plus the existing native
Control and production-generation suites: **37 passed**, 6.36 seconds.

- Real native joint-transformer gradients and two AdamW updates for mask-on and
  mask-ablated inputs; frozen-base tensors remain exact and the restored artifact
  reproduces the trained prediction exactly.
- First-layer encoder gradient and sensitivity to the known-mask channel.
- Exact shared-builder float condition placement and gray/mask preservation;
  strict bad type/shape/range and missing-mask handling.
- Missing/mismatched mode/width/format/semantic declarations rejected.
- Actual manager generation from the saved format, discovery and MMB labels,
  strength/window zero equality, nonzero effect, float/RGBA inputs, metadata and
  subsequent unconditioned generation cleanup.
- Existing RGB Control/generation regression remains green. Legacy RGB artifact semantics do not inherit a changed request default; RGB training rejects both mask-on and mask-ablated outpaint artifacts before transferring tensors.

Changed backend modules compile and really import via API/trainer imports with
CUDA initialization stubs; the harness asserts CUDA remains uninitialized.
No servers or GPU availability checks were started. No frontend behavior or API
default is changed, and owner build/type-check was not run.

## Remaining required integration

The trainer still refuses `conditioning_mode=outpaint` for MOSS. Next work must
connect deterministic self-supervised crop/feather construction, raw-codec-grid
loss maps and seam/normalization controls, MNT/OOM transport, condition recipes
and continuation, scheduled/on-demand previews and the automatic outpaint-canvas
route. Generation here requires an explicitly prepared crop-mask condition;
ordinary outpaint options do not silently manufacture one yet. The implementation
table and option census keep public training marked pending.
