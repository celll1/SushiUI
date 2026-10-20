# MOSS Boundary Determinism Relaxation

The six existing `boundary_relax_*` controls now reach MOSS generation,
PNG/DB receipts and gallery status. Defaults remain owned by `param_defaults.py`;
API transport omits absent values and preserves explicit zeros. Unsupported
architectures report the feature through the capability table.

## Numerical contract

The source is the immutable encoded input before masked fill and corner-pin
relaxation. Shared BDR precomputation runs separately for every batch image,
retaining its saliency/crossing structure gate, keep-side depth taper, robust
channel scale and salient two-cell strip. Empty, constant or degenerate
geometries skip correction. No extra model calls or RNG draws are introduced.

MOSS flow uses `x(s)=(1-s)*x0+s*noise`. Clean predictions are `x-s*v`, and the
BDR data-space noise ratio is `s/(1-s)` (finite limit at `s=1`). Anneal endpoints
come from the actual native sigma grid after edit/fixed-step scheduling. The
shared legacy precompute path is unchanged when explicit endpoints are absent.

Inpaint softens the post-step and solver-stage noised-source pin with the
scheduled saliency gate. Its existing final pixel composite keeps known pixels
exact; `boundary_relax_noise` does not add a second noise term. Outpaint applies
the shared soft/noised clean projection after CFG/SLG/NAG/regional/SSC math at
every prediction stage. It reuses the initial noise and retains hard anchors in
deep keep cells. Stage pins allow the already projected band to evolve, avoiding
a second multiplication of the soft-pin dose. RePaint/time-travel resampling is
not introduced; the native trajectory visits every logical step once.

`exact` restores the complete placed rectangle. `feather` retains model output
only in salient keep-side cells and uses the shared final paste transition over
three active latent cells (normally 48 pixels). The deep interior stays exact.
Outpaint switches to a hard source mask while BDR owns the transition. Crop-mask
Control forces effective exact paste without changing the requested value;
receipts record that override. Width is measured in active packed cells,
including swapped codecs. Existing corner relaxation is composed after the
immutable saliency mask is captured.

## Verification and remaining gates

Independent NumPy oracles cover the flow ratio, clean correction/noise/clamp,
annealing and pins across twelve solvers and three sigma grids. CPU tests cover
real per-image structure detection, RNG/source invariance, exact/deep pixel
preservation, public HTTP/PNG/DB receipts, invalid settings, cancellation and
nonfinite recovery, AOT, and selected U-Net/LoRA/Control/NAG/SSC/regional/Flatten
host-backed streaming combinations. The runner compiles changed Python modules
and performs real API/trainer imports with CUDA initialization stubbed, asserting
CUDA remains uninitialized.

Frontend source review covers schema defaults, transport, controls, asynchronous
request paths and per-image applied status. Type-check/build, contracts and test
counts are recorded in `data/moss_bdr_cpu_2026-10.json`. Browser operation and
physical GPU transfer, speed, memory and official-weight perceptual quality
remain pending. No quality improvement is inferred from the CPU fixture results.

Latest results aggregate **654 passing CPU cases** (including **100 new BDR
cases**) and **36 skipped CUDA-only training-preview cases**. This is the latest
case-by-case result across the recorded runs, not a single green invocation.
The broad run's one inpaint receipt fixture needed a partial mask and enough
anneal steps to exercise freedom; the corrected supplement and final guard runs
pass. Frontend contracts **39**, isolated type-check and production build pass
(exit 0); two optional-default type diagnostics were fixed before acceptance.
The **410 top-level / 450 expanded training-option assessments** are unchanged.
