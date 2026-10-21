# Offline architecture output calibration

Ported from main b526374b2 with the MOSS branch transactional safeguards.
MOSS acceptance and branch-specific port boundaries are in the
[MOSS audit](../audits/MOSS_IMAGE_EXPLICIT_CALIBRATION_2026_10.md).

Output preservation after a compute-reducing conversion means retaining useful
composition and pretrained knowledge before further fine tuning. It is not a
guarantee of identical images. Measure prediction error on held-out inputs AND
actually review fixed-seed generations; a calibration loss alone is insufficient.

## Shared independent-source transaction

`core.rewiring.native_initialization.calibrate_architecture_output` accepts the
private candidate, independent pre-conversion source, separate fit/held-out
`FitExample` records, selected candidate parameters, and two prediction callbacks.
The source callback must map its inputs and output into the same physical
contract as the candidate callback. Declare that contract explicitly, including
codec normalization/spatial scale, tensor layout and clean/velocity/epsilon target.
Equal shapes do not prove equal coordinates or prediction targets. In particular,
never directly compare original-codec velocity with replacement-codec clean output.

References are detached, cloned and captured before any candidate update. The
source is evaluated without gradients and is never installed in the candidate.
Selected source/candidate storage aliases are refused, including distinct Parameter
objects sharing storage. Frozen shared conditioner weights are allowed. Models
must be resident, without pending candidate gradients; callers own placement and
bounded example storage. The fitter owns a fresh optimizer; default BF16 updates
use FP32 arithmetic with stochastic writeback. FP16 selected weights are refused.

The common route does not assume matching layer counts, N, channel counts, or a
particular attention operator. Callbacks own genuine codec/head mappings when
those differ. It supports parent grids, flat or nested U-Nets, SDXL-like local
modules/skips, inserted/deleted layers, and packing/CNN candidates. Unsupported
runtime ports are not created by this numerical helper.

Acceptance requires finite held-out predictions and a caller-owned independent
generation acceptance callback. A relative-RMS bound may be supplied, or omitted
when the owner explicitly accepts qualitative approximate initialization. Rollout
rejection, cancellation and exceptions restore selected candidate weights,
training/gradient flags and RNG. Source training modes are restored. Successful
calibration retains only candidate weights; optional exact teacher replay is
retired only after acceptance. Callbacks must not mutate unselected state or
structural ownership; use a private candidate and discard it on such a violation.

## Existing conversion routes

| Conversion | Initialization/calibration path | Boundary |
|---|---|---|
| VAE/channel/head change | Codec-specific paired alignment and readout; shared explicit-source fitting for further correction | Predictors must map into the target codec and prediction type. MOSS retains its existing paired codec/head conversion; callbacks declare the physical target. |
| N/one- or two-level pooling | `calibrate_native_unet`, or shared independent-source fitting | Implicit bypass is safe only for an otherwise unchanged independent native grid. |
| SDXL-like modules and skips | Zero-output module initialization, native hybrid fitter, or independent-source fitting | Parent-grid candidates require the independent-source route if subsequent calibration is requested. |
| Layer insertion/deletion | `core.depth` construction and local/global fitting or analytic folded compensation | Registered depth ports: MOSS, Anima, Qwen2.1, Ming, Z-Image and Krea2. |
| Packing/self-attention CNN | `core.block_ops` analytic output-projection fit followed by depth prediction fitting | This branch registers the MOSS joint operator port; upstream Anima/Krea2 application ports are not imported by this helper change. |
| Low-N DiT plus high-N narrow CNN | Multiscale zero-output initialization and depth global prediction fitting | Native-grid timestep ports: Anima and MOSS. The main 2D Parent extension remains follow-up. |

The older `calibrate_native_unet` topology-bypass shortcut now refuses candidates
declaring depth or operator edits: disabling pooling cannot restore deleted blocks
or native attention. Use an independent original source for these changes. Existing
depth/operator service paths already retain that original source and remain intact.
The new shared callable is a Python numerical primitive, not a new REST parameter
or automatic promise that every conversion is supported on every architecture.

## Evidence and limits

`architecture_output_calibration_test.py` exercises the real small-model forwards
for all 13 existing rewiring ports: Anima, Flux2, Krea2, Lens, MiniT2I, Ideogram4,
Z-Image, ACE-Step, SenseNova, LTX2, MiniMax-H3, Qwen2.1 and Ming. It also checks
independent-source capture, different channel/spatial layouts, rollback, source
isolation, BF16 update handling and rejection of the unsafe implicit shortcut.
These CPU fixtures establish execution/gradient contracts, not real-weight image
quality or cross-prompt generalization. Native-U-Net, depth, analytic-fold and
operator regression suites cover their specialized paths. GPU image acceptance
must still be established for each concrete checkpoint/conversion.

MOSS additionally exercises actual depth/operator/Parent/ConvRot candidates and
source-rollout acceptance. Candidate receipt candidate_weights_restored is the
explicit spelling of the legacy source_weights_restored alias. FP64 metrics,
all-owner preservation rollback and late cancellation are retained in this port.
