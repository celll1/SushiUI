# MOSS DDIM, DDPM and native-flow PNDM

## Assessment before implementation

Read the installed diffusers DDIM/DDPM step routines and PNDM startup, PRK,
PLMS and transfer routines, and the complete [PNDM paper](https://arxiv.org/html/2202.09778)
including its appendices. The original method starts with three PRK intervals,
then reuses a four-output PLMS history. Its experiments use pretrained
unconditional CIFAR/CelebA/LSUN models. Those quality and speed results do not
establish behavior for MOSS, latent DiTs, guided inference or training previews.
No convergence/quality/speed claim is transferred from that paper.

Primary implementation references: [DDIM](https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_ddim.py),
[DDPM](https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_ddpm.py),
[PNDM](https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_pndm.py).

## Native-coordinate derivation

For MOSS state `x=(1-s)*x0+s*epsilon` and prediction `v=epsilon-x0`, use
`x0_hat=x-s*v`, `epsilon_hat=x+(1-s)*v`. The normalized VP state is
`z=x/hypot(1-s,s)` with `alpha_bar=(1-s)^2/((1-s)^2+s^2)`.
This conversion is for deriving/checking coefficients; the Transformer still
receives native x and time 1000*s. Flow velocity is not VP v_prediction.

DDIM at eta=0 maps to `(1-n)*x0_hat+n*epsilon_hat = x+(n-s)*v`, exactly the
native Euler update. Its public ID must declare that equivalence; it is not a
claim of another accuracy/performance tradeoff. There is no new eta control.

DDPM fixed-small posterior maps to `mean=(1-n)*x0_hat+n*r*epsilon_hat`,
`std=n*sqrt(1-r*r)`, with `r=n*(1-s)/(s*(1-n))`. This is the existing finite
ancestral down-step/rescale noise budget with one Euler drift evaluation,
not DPM2's midpoint drift and not the existing Euler-a full-noise refresh.
The shared noise split should be extracted without altering DPM2 arithmetic.
At s=1 the finite posterior has mean `(1-n)*x0_hat` and std n; at n=0 it returns
clean without a noise draw. No latent x0 clamp or learned-variance head is added.

For the native-flow PNDM variant, choose gradient v and native transfer
`phi(x,v,s,n)=x+(n-s)*v`. If v is the exact path velocity, this maps to the
exact next state on the same linear flow path. The transfer is linear for this
family, so PRK4/PLMS becomes native RK4/Adams integration. It is explicitly a
flow-coordinate analogue, not bitwise VP-epsilon PNDM or a claim of reproducing
its manifold/quality results. Three available nonterminal intervals use PRK4;
subsequent intervals integrate up to four observed velocities. Actual native
sigma spacing determines the Lagrange integral weights, rather than applying
uniform 55/-59/37/-9 weights on irregular Karras/exponential grids. Short runs
and partial starts warm up from their own available history. No model query
at zero sigma is allowed. PRK2/3/4 need separate cache roles and protected-source
projection at each actual stage. History belongs to each trajectory.

## Integration and acceptance plan

`sampling.py` owns model-specific sampler choices; `runtime.py` owns staged
prediction and masks/progress/cancellation. Shared finite noise coefficients
serve DDPM and DPM2 ancestral. The LMS history recorder/quadrature can serve
native PNDM with PRK bootstrap, leaving ordinary LMS unchanged. All additional
model evaluations stay inside existing LoRA/Control/offload contexts and
no-grad previews. Training backward, checkpointing and ownership are unchanged.
Actual stage/variance/history receipts identify the native variants. Public
choices and frontend restoration remain architecture-driven and defaults stay
in param_defaults.py.

Verify normalized-VP posterior and deterministic-DDIM references independently,
PNDM scalar/vector PRK/PLMS and equal-grid weights, analytic ODE behavior,
short/partial trajectories, RNG isolation, masks/cancellation, CFG/NAG/cache,
all image operations, packed-codec batch generation, four-method real training
previews/continuation and public API transport on CPU. Physical CUDA and
official-weight speed/VRAM/quality remain pending.

## Precision and preview RNG findings

The first numerical trial rejected a blanket PNDM-over-LMS superiority
assumption: on the 40-step uniform exponential oracle, max errors were about
7.15e-6 for PNDM and 5.48e-6 for LMS. Independent trajectory agreement held.
Acceptance instead checks the actual reference, refinement and Euler error;
no universal method ranking is claimed.

The expanded constant-velocity oracle exposed cancellation in PLMS/LMS's
weighted sum. The update now uses `h*v_current + sum(c_j*(v_j-v_current))`,
with the leading coefficient normalized to preserve the constant field.
Quadrature weights remain recorded. This changes floating-point evaluation,
not the mathematical integration scheme.

Stochastic previews previously seeded two separate generators identically,
repeating the initial generator's first draw as ancestral noise. The CPU
reproduction records identical hashes for the old streams. New previews use
`stable_seed('moss-preview-ancestral-v1', seed) mod 2^31` with a deterministic
collision adjustment; deterministic samplers retain the unused initial seed.
The actual derived seed and policy are written to preview metadata, so
standalone generation can use explicit recorded seeds. Old images retain their
original recorded seeds. Training/global RNG is not consumed by derivation.
Actual RNG draws must be checked for Euler-a, DPM++ SDE, DPM2-a and DDPM across
Full/LoRA/FP32 ReLoRA/Control, including checkpoint continuation.

## Verification incident

One separate preflight script imported `core.training.sample_occurrence`
without the required CUDA stubs. The package import initialized CUDA and the
script failed its no-CUDA assertion; process 6252 exited with code 1 and its
absence was verified without a GPU query. No intentional GPU acceptance run
was made. The preflight was repeated with capability/init stubs and passed
with CUDA uninitialized. Production tests and subsequent import verification
use those stubs. This exception is recorded rather than claiming the whole
milestone left CUDA untouched.

## Analytic fixture evidence after stabilization

This is the CPU `x-prime=x` fixture, not a learned-image quality or speed
benchmark. Euler and DDIM use 40 model calls; LMS uses 40 and native PNDM
uses 49 (three PRK intervals).

| Grid | Euler/DDIM max error | LMS max error | Native PNDM max error |
|---|---:|---:|---:|
| uniform | 0.026459455 | 5.4836273e-06 | 7.0333481e-06 |
| karras | 0.021000862 | 0.0025441647 | 1.1920929e-06 |
| exponential | 0.025275409 | 0.0040420294 | 1.9073486e-06 |

All three native PNDM errors decrease when refining from 20 to 40 steps.
The uniform comparison still does not favor PNDM over LMS. Actual fixture
values and call counts are retained in the CPU receipt.

## Final acceptance

**1,137 CPU tests passed; 95 CUDA-dependent tests skipped** under the forced
CPU policy. This includes 119 dedicated VP/native-PNDM cases and 52 preview-RNG
cases (16 actual four-method stochastic training/continuation cases). The
71 focused stability/RNG cases also pass and overlap the final suite; they
are not added to the distinct total. Exact IDs, source/log hashes, numeric
metrics and the CUDA-import exception are in
the receipt（非公開証跡）.

| Surface | Accepted CPU scope | Remaining |
|---|---|---|
| DDIM | Bitwise native-Euler equality on three grids, short runs and partial starts; explicit eta0 equivalence receipt | No separate quality/performance improvement claimed |
| DDPM | Independent high-precision normalized-VP posterior, full/partial vector replay, per-image noise, fixed-small variance and zero-noise final step | Learned variance/clamped latent modes are not exposed |
| Native PNDM | Independent PRK/variable-PLMS replay, equal-grid AB4 coefficients, actual quadrature/RK records, short/partial history reset, analytic refinement and constant preservation | Flow analogue, not raw VP-epsilon PNDM; no general ranking over LMS |
| Generation | All twelve IDs × three grids × four image operations with parent-hybrid LoRA/Control resident/streaming protocols; new packed-codec summary/batch cases | CPU transfer stand-ins, not physical CUDA DMA |
| Guidance/cache | Actual-stage CFG/SNR/velocity clipping, NAG cutoff/disabled identity and Spectrum/FBCache paths | Approximate-cache and official-weight quality pending |
| Training previews | Full/LoRA/FP32 ReLoRA/Control, three grids, live Qwen, MNT2/GAS4 pending-gradient continuation, model/optimizer equality and preview metadata | Official-weight training/GPU/precision matrix pending |
| RNG | Distinct actual initial/ancestral draws in Euler-a, DPM++ SDE, DPM2-a and DDPM; recorded domain seeds, deterministic repeatability, global RNG isolation | This changes future stochastic preview images; old images retain their recorded seeds |
| Public contract | ASGI create/edit/YAML transport, shared-ID census and architecture-based choices; defaults unchanged | Owner live-server/browser acceptance pending |

Seventeen Python files passed explicit byte-compilation and ten production
modules imported with CUDA initialization stubs, with CUDA uninitialized in
that final check. OpenAPI parsed; TRAINING_DEFAULTS remains 407 top-level
members / 447 census rows. Node contracts passed 62 cases. Isolated frontend
type-check and production build both exited 0; browser interaction was not run.
No server was started/restarted and no official model weights or main-source
files were edited. The separate accidental CUDA initialization is disclosed
above; intentional GPU/official-weight acceptance was not performed.

Reference conditioning, main native-IO migration and the remaining integration
table gates remain active work. This sampler milestone does not complete the
whole MOSS integration objective.
