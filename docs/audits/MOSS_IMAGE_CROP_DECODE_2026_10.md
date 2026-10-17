# MOSS crop decode auxiliary loss acceptance

Updated 2026-10-17; dedicated `codex/moss-image` branch.

## Shipped contract

All six existing `crop_decode_loss_*` parameters are consumed by native MOSS
LoRA, Full, conditional FP32 ReLoRA and native paired Control training. Inherited
parent/hybrid U-Net and saved swapped codecs follow their existing method
restrictions. Fresh codec migration still requires paired Full initialization.
No public parameter or default was added; `param_defaults.py` remains authoritative.
Public create/read/edit and YAML restoration are exercised for all four methods.
The existing training UI now exposes the six controls for MOSS; API types and
preset/edit/pass-through paths already carry them.

| Parameter | Accepted behavior |
|---|---|
| `crop_decode_loss_enable` | Explicit boolean; disabled keeps native loss |
| `crop_decode_loss_weight` | Finite, nonnegative auxiliary weight; zero bypasses decode |
| `crop_decode_loss_metric` | `mse`, `l1`, `lpips`, `ycbcr_dc` |
| `crop_decode_loss_margin_cells` | Nonnegative integer context halo in raw target-codec cells |
| `crop_decode_loss_out_cells` | Integer interior width/height, minimum4, clipped to available grid |
| `crop_decode_loss_snr_range` | Inclusive finite nonnegative ordered bounds; empty/`none` endpoints open |

The native flow estimate is `x0 = noisy - sigma * velocity`. Its graph stays
live when crop loss is active even with reconstruction weight zero. The model's
outer 2x2 packing is undone before shared whole-grid codec denormalization and
crop selection. This preserves FLUX.2 BN channel/layout semantics. A saved
NormalizedImageVAE uses its target codec normalization and geometry. Margin and
output sizes count raw target-codec cells, not model tokens or pixels. The target
is decoded without gradients; the prediction passes through the frozen FP32 VAE
to model parameters. The loss bank is frozen too. Autocast is disabled for decode.

The shared loss is added after flow/guidance and reconstruction mixing. Existing
per-sample/concept flow reports retain their previous meaning; crop loss and the
auxiliary/main gradient-norm ratio are separate metrics. The packed model output
is supplied as the common gradient reference, including SNR-selected batches.
Disabled/zero-weight loss preserves the native path; an empty SNR band avoids
decoder initialization. Native Control explicitly opts into the crop-consumption
trait; other architectures' generic Control behavior is unchanged. Diagnostics
are still refused and are not enabled by this trait.

Supported metrics: MSE, L1, cached pretrained-VGG LPIPS, YCbCr-DC. MOSS preflight
rejects unknown metrics, nonfinite/negative weights, invalid cell sizes and
invalid SNR bounds, including direct `.train()` argument overrides. The shared
SNR parser now preserves blank endpoints: `,4` means an open lower bound, not a
lower bound of4. Empty/`none` endpoints are open; numeric bounds are finite,
nonnegative and ordered. This intentionally tightens malformed shared SNR input.
The frozen decoder may remain on the training device through backward; crop
size alone does not bound resident model memory.

## CPU reproducibility repair

A 64px swapped-codec resume initially reproduced noise/RNG and codec tensor
values exactly but changed encoded latents by roughly 4.7e-7 to 5.96e-7. Input
contiguity and disabling MKLDNN did not repair it. Cloning codec storage did.
The shared VAE loader now aligns unaligned CPU FP32 tensor storage to64 bytes
for ordinary loads; tensor values/dtypes remain unchanged. This matches the
existing mapped-FP32 rounding precedent in the Ideogram4 loader. Explicit
`assign=True` retains its original storage contract. Tests assert both alignment
and pointer preservation. Strict clean-latent/noise replay comparisons remain
exact; no test tolerance was widened.

## Verification

The MOSS tests independently decode full and random context-padded crops and
compare total loss and every model gradient. They cover nonuniform native BN,
reconstruction weights0/0.3, SNR subsets, target-codec restoration, inactive
paths, real perceptual/color gradients and unchanged frozen VAE values.
Ordinary and MNT2/GAS4 continuation covers native/parent Full and LoRA and
swapped Full at64px. Native/parent Control and inherited swapped
LoRA/ReLoRA/Control exercise actual training, metrics, export and generation.

Final-source focused CPU validation passed159 tests (8 CUDA cases skipped),
including shared spatial/audio VAE-source loading, real API/trainer imports and
compilation of changed Python. Shared crop coverage passed78 (27 historical
comparisons skipped because commit `095206c0` is absent). These suites overlap.
Current SD/SDXL/Z-Image gradient checks still run; stale mock config/original-model
aliases and handler-dispatch expectations were brought up to date. The OpenAPI
crop-default parity check passes. CUDA was asserted uninitialized in CPU checks.
The broader run passed1792 tests plus6 subtests (79 skipped) in335.39s.
It also exposed five failures (an unquoted OpenAPI description colon and stale
handler tests) and27 missing-history fixture errors. Those were repaired and
reverified by the final159/78-test suites above; the complete broad suite was
not repeated. No unresolved failure remains from that run.
CPU/static receipt（非公開証跡）.

Actual RTX6000 Ada CUDA results, checked against idle owner state before/after:

| Scope | Result | Peak allocated |
|---|---|---|
| Independent loss/gradient, random crop/halo, real LPIPS and color | 16 passed;14.031s total |105,756,672 bytes|
| Mutable native/packed/parent/hybrid/swapped Full/LoRA/ReLoRA/Control with preview/save/resume |8 passed on final source;19.796s total|47,266,816 bytes|
| Official packed SFT DiT + Qwen + native VAE,512px LoRA rank4, two dataset updates, BF16 model/FP32 decode |2 applied updates;73.344s|10,182,330,880 bytes|

Official settings: seed17, AdamW, checkpointed42 joint blocks (84 checkpoint
calls), crop weight0.1, MSE, margin2/output4. Raw crop losses were
0.0301678143 and0.0169031825; gradient-norm ratios were4.05254745 and1.30480719.
The frozen DiT SHA256 stayed
`60516d41b9443bead40c3ac4eee75f4c902ab64a0e7137251cf3a51c823c6c23`;
frozen VAE SHA256 stayed
`0f7c23d4f709f18b25ad6cfdf76c6099fe5a66f0b08f3c2bb468846e19eae9e8`.
The saved adapter is39,035,388 bytes. This probe requested no generated sample.
Two updates establish integration and finite gradients, not image quality or
training convergence.

Receipts: loss/gradient CUDA（非公開証跡）,
mutable continuation CUDA（非公開証跡）,
official training CUDA（非公開証跡）.

Frontend static review covers architecture visibility, six form fields, API
types and edit/preset/request transport. Existing training cancellation/error
and preview paths remain in force. The nine existing frontend helper checks and TSX syntax transpilation passed;
these do not constitute type-checking. Owner build/type-check and live branch UI
acceptance remain pending; no server was started or restarted.

Main advanced from `2b8ed01d` to `696fe8e1` during this work. The new commit adds
Anima blur-audit/probe material, with no new shared U-Net runtime change to port.
Its distinction between structural parity and fresh-codec quality also applies
here: MOSS swap/parent/hybrid image quality remains unaccepted.

REPA, reference conditioning/caches, regularization and latent diagnostics remain
separate pending/refused mechanisms in the implementation table. This feature
does not establish complete MOSS parity.
