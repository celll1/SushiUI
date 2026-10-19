# MOSS flow-coordinate DPM2 and DPM2 ancestral

## Method assessment before implementation

Primary implementation: [k-diffusion sampling](https://github.com/crowsonkb/k-diffusion/blob/master/k_diffusion/sampling.py), `sample_dpm_2`, `sample_dpm_2_ancestral`, `get_ancestral_step`. The relevant routines were read in full on 2026-10-19. They use a geometric noise midpoint, an intermediate model evaluation, a final Euler step at zero noise, and an ancestral noise split. This is an inference integrator, not a training/convergence improvement. No speed, memory or quality gain is inferred from another model's measurements.

MOSS exposes native flow state `x(s)=(1-s)x0+s*epsilon` and velocity `v=dx/ds`; it cannot consume a VE/VP implementation by forwarding that velocity as epsilon. Deterministic DPM2 can integrate this ODE directly, using `m=sqrt(s*s_next)`, `trial=x+(m-s)*v`, then `x_next=x+(s_next-s)*v(trial,m)`. At `s_next=0`, one Euler evaluation avoids requesting the model at zero time. This uses the published midpoint scheme on the native vector field.

For ancestral noise, take VE noise ratio `q=s/(1-s)` only to derive the noise budget. With eta fixed at one and `0<=n<s<=1`, define

- `r=n*(1-s)/(s*(1-n))` (the next/current VE noise ratio),
- `d=n*r/(1-n+n*r)` (native sigma for the deterministic substep),
- `c=1-n+n*r` (rescale from the down state's clean coefficient to the next state's),
- `u=n*sqrt(1-r*r)` (fresh native noise amplitude).

Integrate the same native ODE from s to d, then return `c*x_down+u*fresh_noise`. For an exact clean oracle, its conditional mean is `(1-n)*x0` and retained/fresh noise amplitudes are `n*r` and `u`, whose squared sum is `n*n`. The formulas avoid forming infinite q at s=1. The implementation evaluates `1-r*r` as `(s-n)/(s*(1-n))*(1+r)` to avoid cancellation for close sigma pairs, and forms the midpoint as a product of square roots to avoid underflow. There r=d=0 and the down step is first-order to clean, followed by `(1-n)` rescaling and n fresh noise. At n=0 there is no midpoint or noise draw. Deterministic DPM2 is the zero-noise-split member (d=n,c=1,u=0), rather than an alias to Euler or Heun. No additional public eta/churn/noise-strength controls are introduced.

## Hook and interaction plan

`moss_image/sampling.py` owns selectable IDs and stochastic classification; `runtime.py` owns staged prediction, CFG/NAG, source masks, progress and cancellation. Intermediate requests must use their actual native sigma for time/CFG/NAG and restore protected source pixels at that sigma. Predictor and midpoint caches must use distinct stage keys. LoRA/Control revision changes continue through the shared per-step callback. Immutable block swap wraps each physical model evaluation; this port introduces no resident parameters or checkpoint format. Training previews share the same runtime under no-grad, so training backward/checkpoint/compile/optimizer ownership stays unchanged. Pre-encoded text remains valid because only latent/time changes.

Per-image ancestral generators must stay isolated from initial-noise and global training RNG. Receipts must declare coordinate/noise split, actual midpoint/down sigmas, scale/noise amplitude, first-order startup and model call count. Existing architecture-based training choice transport should expose both IDs independent of the loaded inference model.

## Acceptance gates

CPU independent scalar/vector midpoint and ancestral noise-budget references, endpoint/near-endpoint stability, exact clean oracle, analytic ODE behavior, partial starts, seed/batch-prefix isolation, masks/cancellation, all image operations with LoRA/Control/U-Net residency protocols, and all-method actual training-preview/continuation and public API transport. CUDA, official-weight speed/VRAM and image quality require separate acceptance and remain pending while the GPU is unavailable.

## Final CPU acceptance

**782 passed, 59 CUDA-dependent skipped**, including 79 dedicated DPM2 cases
and DPM2-specific branches across the expanded generation/guidance/cache suites.
Exact node IDs and hashes are in the receipt（非公開証跡）.
After the full run, only the high-precision test reference was strengthened to
compare the geometric midpoint against Decimal with zero absolute tolerance;
its 18 existing cases passed again and are not added to the distinct total.
Production code was unchanged after the full regression.

| Surface | CPU evidence | Boundary |
|---|---|---|
| Noise budget | Decimal reference on actual binary inputs; s=1, zero final sigma, close pairs and 1e-200 values; signal/noise invariants | Numerical mechanism, not quality |
| Staged ODE | Independent NumPy vector trajectories, all three grids and partial starts, deterministic exponential endpoint improvement over Euler, exact clean and constant-velocity oracles | Geometric native-flow coordinate, not raw VE/VP preconditioning |
| Generation | Four image operations, parent-hybrid LoRA+Control resident/streaming protocol parity, seed/batch-prefix isolation, masks/cancellation | CPU transfer stand-ins do not test CUDA DMA |
| Packed codec | Actual INT8 ConvRot, swapped normalized VAE, hybrid/global summary, two-image repeatability and ancestral seed metadata | Tiny weights; official-size quality unaccepted |
| Guidance/cache | Native stage CFG curves, per-image SNR adaptation/velocity clipping, NAG cutoff/disabled identity and output/joint Spectrum plus FBCache paths | Approximate-cache quality and GPU cross-products pending |
| Training | Full/LoRA/FP32 ReLoRA/Control, all three grids, parent-hybrid and live Qwen; actual previews, MNT2/GAS4 pending gradients, optimizer/model-state continuation | No physical CUDA or broad precision matrix |
| Public API | Four-method ASGI create/edit/YAML sample transport, generation sampler discovery and architecture-specific training choices | No owner live-server/browser acceptance |

Uncached full-start previews use `2*N-1` Transformer calls per CFG/SLG branch
for DPM2; DPM2 ancestral uses `2*N-2` when N>=2 (one call when N=1).
Partial starts below s=1 use `2*N-1` for both. Receipts retain actual call counts,
including cache forecasts, rather than inferring them from this formula.

## Static/frontend and environment evidence

Ten Python files passed explicit byte-compilation, including the final strengthened
reference test. Seven production modules imported with CUDA initialization
stubs; CUDA stayed uninitialized. OpenAPI parsed and the SSOT defaults were
unchanged. The training sampler registry exposes both IDs, classifying only
DPM2 ancestral as stochastic.

Node contracts passed 62 cases, including both IDs with an unrelated inference
sampler list. Isolated frontend type-check and production build both exited 0;
browser interaction was not run. The first isolated build failed with ENOSPC
on D: after a successful type-check. Only this task's five named generated
`.next/cache` directories were removed after absolute-path/reparse checks,
recovering 1,491 MB. Source snapshots, reports/logs, other build outputs and the
serving `.next` were preserved. The identical verification command then passed;
no dependencies, compiler settings or server lifecycle were changed.

GPU queries, official-weight mutation and main-source edits were not performed.
The existing six-sampler CUDA acceptance does not prove these new solvers.
VP-oriented sampler ports, reference conditioning, main native-IO migration and
other implementation-table work remain separate.
