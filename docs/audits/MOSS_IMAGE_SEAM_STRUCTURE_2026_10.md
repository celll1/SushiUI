# MOSS seam structure continuity CPU acceptance

The existing five `seam_structure_*` edit controls now reach MOSS inpaint and
outpaint. Defaults stay in `api/param_defaults.py`; unspecified transport values
are omitted so the API supplies them. Other architectures with no implementation
report an unsupported-feature warning when strength is active.

## Execution contract

Preparation uses the immutable encoded source, before masked content filling,
and the repaint mask before outpaint pin relaxation. Each image gets its own
shared `_ssc_precompute` state. Structure-tensor saliency, affine extrapolation,
Gaussian band-pass and transverse matching remain the shared SD implementation.
Calculations use FP32 even for a BF16 codec. Geometry is the active normalized
packed latent grid: native MOSS cells cover 16 pixels; swapped-codec geometry
can differ. This is an experimental geometric prior, not a demonstrated quality
improvement for MOSS's 128 packed channels.

At every solver prediction, after CFG/SLG/NAG/style and regional composition:

```
q = x - sigma * velocity
q_corrected = shared_ssc(q, state, strength, schedule_weight)
velocity_corrected = velocity + (q - q_corrected) / sigma
```

A zero sigma skips the division. The schedule uses the outer logical index over
the current full scheduler grid, including edit truncation; midpoint, corrector
and PRK calls share that logical weight. Fixed-step edit grids use their active
suffix convention. Full strength holds through min(0.45, end), then smoothstep
falls to zero at end. End=0 disables correction. Empty gates, zero max area,
one-cell grids, zero strength and passthrough edits do not correct anything.
No extra model calls or random draws are introduced. Cached model predictions
remain raw; the proximal is recalculated using the current stage latents. Solver
history therefore stores the corrected velocity field, with no post-step jump.

Existing Guide and Flatten corrections retain their later execution order;
source pins and protected RGB composition still execute last. Source keep cells
receive exactly zero SSC residual. U-Net, Control and adapter execution remains
inside the existing native model forward.

`moss_image_actual.seam_structure` records options, coordinate/mask basis,
per-image prepared/applied flags, gate area warnings and actual stage weights.
PNG/DB saves add batch and image application status; the gallery marks requested
but unapplied strength. No configuration/source/logs are deleted by this code.

## Verification and limits

Final regression: **528 passed, 1 skipped** (including **102 new SSC cases**).
Frontend: **35 contracts passed**, standalone type-check **exit 0**, isolated
production build **exit 0**. Training census remains byte-identical at 410
top-level parameters / 450 expanded rows. Earlier failing test oracles were
corrected for the positional caption mask and fixed-step default; their logs
remain retained alongside the successful results.

See `data/moss_seam_structure_cpu_2026-10.json` for the final machine-readable
receipt. CPU checks use CUDA initialization stubs, real imports and compile
checks. Source review covers both edit transports, queue/loop/preset propagation,
schema-owned UI values, metadata, cancellation and error restoration.
Physical GPU transfer behavior, official-weight quality/performance and browser
operation remain pending. Regional Attention, Boundary Determinism Relaxation
and other unported generation options remain outside this change.

The separately owner-approved regional-probe cleanup removed 1,684 generated
payload/build files (2,136,576,930 logical bytes). All 2,821 protected entries were
preserved, including source/configuration/logs. The fresh manifest and deletion
audit live only in ignored main-checkout `local/moss-region-20261020/`; the six
inventory entries are `cleaned`, with 3,457,267 bytes of retained fixture settings.
The copied frontend source and build reports are retained separately. Shared
caches, deployed model weights and unmerged worktrees were not cleanup targets.
## Main U-Net follow-up inspected

Main `152392c9d1119d253b3499a1ffc17fec346b9251` was inspected read-only on
2026-10-20. It adds lossless mean/detail `phase_regions`, zero-initialized detail
inputs and phase CNN conversion. Its accepted port is Anima's image-only stream;
it explicitly refuses joint text-prefix streams. MOSS's existing native/Parent/
hybrid U-Net support is verified with SSC here, but this newest phase-region
port is not integrated or accepted. It needs a dedicated joint-caption region
port and structural load/export/training tests before it can be advertised.
