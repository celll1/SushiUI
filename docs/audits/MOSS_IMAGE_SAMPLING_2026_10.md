# MOSS flow sampling acceptance — 2026-10-17

Generation and training previews now implement Euler, Euler ancestral, Heun,
DPM++ 2M, DPM++ SDE and UniPC in native flow coordinates. Uniform preserves the
vendor schedule; Karras (rho 7) and exponential preserve its endpoints, snap to
the native training grid and deduplicate timesteps. Preview `sgm_uniform` is an
explicit alias for native uniform, preserving the shared default.

DPM solvers use diffusers flow-prediction kernels. Sigma-one startup uses an
order-one warmup before finite-history higher-order updates. Heun evaluates a
second guided prediction except at the final zero-sigma endpoint. Stochastic
solvers have separate per-image ancestral generators; deterministic solvers
preserve the existing seed result. Receipts report actual sigmas, effective
steps, solver and Transformer call count. Saved previews carry their own receipt.

## Verification

| Scope | Result | Evidence |
| --- | --- | --- |
| CPU MOSS/shared regression suite | 916 passed, 45 skipped, 6 subtests | Local `tmp/moss_sampling_final_cpu.log` |
| CUDA analytic oracles and four production operations, six solvers × three grids | 180 passed | receipt（非公開証跡） |
| CUDA mutable Full hybrid training, saved previews and exact resume, six × three | 18 passed | receipt（非公開証跡） |
| CUDA native Euler bitwise parity across CFG/SLG combinations | 6 passed | receipt（非公開証跡） |
| Official packed SFT, 512px, 20 steps, Heun/Karras, Flash, 32-block streaming | 121.078 seconds; peak allocated 9,922,159,104 bytes; 78 model calls | receipt（非公開証跡） |
| Frontend contract/helper tests | 17 passed; 10 source files syntax-transpiled | Owner build/typecheck pending |

The official output was visually inspected: the requested fox on snow is visible.
This is one generation acceptance example, not a broad image-quality evaluation.
GPU tests checked the owner's generation/training were idle before and after;
no server was started or restarted. CPU imports stub CUDA initialization.

## Remaining boundaries

At this original milestone, DPM2/DPM2 ancestral and epsilon/VP-oriented
schedulers still required a flow-coordinate port and numerical acceptance.
DPM2 and the later VP-ID native-flow variants have separate CPU follow-ups below. Unsupported training selections remain
visible and disabled in the UI; available choices come from the selected training
architecture rather than whichever inference model happens to be loaded.
Public generation batch persistence is accepted separately through the
[API result audit](MOSS_IMAGE_API_RESULTS_2026_10.md); standalone GPU receipts
do not establish live REST or owner UI acceptance.

The per-option implementation census remains
[data/moss_training_options_2026-10.md](../reference/validation/moss_training_options_2026-10.md).

## 2026-10-19 LMS follow-up

The [native-sigma LMS audit](MOSS_IMAGE_LMS_2026_10.md) adds a seventh solver
with up to four observed velocities, partial-start history warmup and direct
flow-velocity integration. Its CPU evidence is separate from the six-solver
CUDA and official-weight figures above. DPM2/ancestral and VP-ID native-flow variants subsequently gained the CPU
follow-ups below.

## 2026-10-19 DPM2 follow-up

The [DPM2 audit](MOSS_IMAGE_DPM2_2026_10.md) adds two native-flow solvers,
including an ancestral down-step/rescale/noise split with a finite pure-noise
startup. Actual midpoint and noise coefficients are retained in per-image
receipts. CPU numerical/generation/training evidence is separate from the
original six-solver CUDA and official-weight figures above.

## 2026-10-19 DDIM/DDPM/native PNDM follow-up

The [native VP-ID audit](MOSS_IMAGE_VP_SAMPLERS_2026_10.md) closes the shared
sampler-ID vocabulary with explicit flow semantics. DDIM eta0 is native Euler;
DDPM uses the transformed fixed-small posterior; PNDM uses native PRK4/PLMS,
including nonuniform quadrature and actual stage/history receipts. This does
not claim raw VP-PNDM parity or extend the original GPU/quality figures above.
