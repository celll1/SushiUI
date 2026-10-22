# MOSS outpaint B1 and unpinned preview

MOSS now applies the existing B1 boundary-color parameter and display-only
unpinned preview. Public defaults remain 0.25 and false. The native outpaint
path previously ignored both fields, so the default boundary-color correction
now changes generated-side pixels near a placed image. No new API is added.

## Clean trajectory and processing order

Every native solver evaluation converts velocity to clean coordinates using
`clean = sample - flow_sigma * velocity`. Regional guidance and SSC precede the
unpinned preview capture. BDR then computes its own soft known-side estimate.
For images without a prepared BDR state, B1 applies the source/mask clean
projection. A prepared BDR state owns that projection, so the B1 port does not
hard-pin away its mean freedom or apply a fractional mask twice.

The B1 color term follows projection. It uses the shared replicate-padded
Gaussian (sigma 3 active packed cells), a six-cell generated-side Euclidean
collar and source low-pass target. Correction begins at full schedule progress
0.2; partial-strength edits use the full native grid index and fixed-step edits
their effective active suffix. Per-image collar construction respects differing
batch masks. A zero color strength skips target/weight preparation and disables
only the color term; the outpaint clean constraint remains active.

Outpaint no longer overwrites its noisy known-side state after every stage or
step. Intermediate Heun/DPM2/PRK stages follow their constrained velocity. One
final latent anchor remains, honoring BDR's feather strip and corner relaxation.
Ordinary inpaint retains its existing noised-source re-pin. Final pixel policy
continues to follow the separately documented seam/paste/HF reconciliation.
This is a native flow port; VE/VP scheduler noise-ratio formulas are not reused.

The unpinned preview exposes the last model clean estimate after SSC and before
BDR/B1. It does not enter solver state, history, cache signatures, final latents
or the saved pixel pipeline. Enabled and disabled runs produce identical final
latents across all twelve solvers. A callback can mutate its preview tensor
without changing the saved image. Requested preview without a consumer records
zero displayed frames. Actual color/projection application is per image;
requested settings, stages and preview frames survive HTTP/PNG/database storage
and are visible in the gallery. Passthrough performs no codec/projection work.

## Verification and limitations

The CPU receipt（非公開証跡） contains exact run counts
and hashes. Independent NumPy/SciPy convolution, collar and flow projection
oracles cover 12 solvers and 3 sigma grids; separate cases cover preview
non-interference, BDR soft-mean retention, invalid values before codec loading,
callback mutation, cancellation/recovery and HTTP/PNG/database persistence.
Combined regression exercises native/packed parent-hybrid LoRA and Control
streaming, HF reconstruction, measured DC correction and Color Flatten.

A deployed official VAE-only CPU encode supplies real [1,128,4,6] latents for
three B1 time/progress oracles. Source hashes and global RNG remain unchanged,
and CUDA stays uninitialized. This verifies codec-space algebra, not full-model
image quality. Backend changed files pass py_compile and actual API/trainer
imports with CUDA triggers stubbed. Frontend source review covers existing
controls, omitted/default and explicit false/zero transport, gallery receipts
and error/cancellation ownership. Contracts, type-check and isolated build are
recorded separately; browser operation is pending.

Main was inspected read-only at `3763a54b2` on 2026-10-20. The two commits after
`152392c9d` record Anima phase-region comparisons and pristine run184 recovery;
they do not add a new MOSS topology implementation. Existing native MOSS
mean/detail, CNN/packed operators, U-Net and strict artifact boundaries remain
covered by their own audits. Anima GPU evidence is not MOSS acceptance.

B2/RePaint resampling, B3 masked self-attention injection and commit-front remain
pending. Official MOSS GPU memory/speed/quality, visual seam acceptance and owner
browser operation remain pending. Full objective completion is not claimed.

The first combined regression exposed six genuine failures: corner relaxation
produces a packed-channel pin mask, which the new B1 geometry guard initially
rejected. B1 and BDR now accept the actual [B,C,H,W] mask while constructing
spatial color/saliency fields from the original [B,1,H,W] geometry. Four direct
BDR+B1 solver cases and native/U-Net/Parent/swapped-codec Control regressions
cover the fix; no pixel assertions were weakened. A separate seeded stochastic
Euler oracle verifies that each intermediate known-side input retains its fresh
step noise instead of being overwritten with the original init noise.

Frontend contracts pass 41 cases; isolated type-check (zero diagnostics) and
production build exit 0. The training census remains 410 top-level defaults /
450 expanded rows with identical parameter/default/status/assessment entries.

Final evidence contains 1,038 distinct latest passing CPU cases and 36 deliberate
CUDA-only skips across the named runs, including 73 B1/preview cases. The last
combined run passes 717 CPU cases, guide/flatten composition passes 320, and a
final B1 run passes 73; these overlap as described in the receipt. The independent
stochastic known-noise trajectory oracle passes. Official VAE algebra has maximum
absolute error below 4.8e-7 in three cases. Fresh probe inventory measurements
propose 2,966,518,289 bytes of synthetic weights/build payload for later cleanup;
4,998 source/configuration/log assets are protected in the local manifest. No
new deletion was performed in this follow-up.
