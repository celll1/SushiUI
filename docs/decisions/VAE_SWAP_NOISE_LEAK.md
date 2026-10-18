# VAE swap: exposure-noise leak through Gaussian noise alignment

Status: revised decision, 2026-10-18; new Gaussian swaps use estimated noise on both sides.
Unestimated legacy Gaussian and pixel-patch contracts are inference-only.
See the [target-independence re-audit](../audits/VAE_SWAP_TARGET_INDEPENDENCE_20261018.md).
Supersedes the noise handling in [VAE_SWAP_BRIDGE_REDESIGN.md](VAE_SWAP_BRIDGE_REDESIGN.md)
for Gaussian-aligned image swaps.

## Finding

A denoiser's input must be a function of the noisy latent only: `v = f(x_t, t, c)`.
Gaussian noise alignment (`noise_policy = gaussian_row_orthogonal_v1`) breaks this on the
input side. It corrects the source-channel input with the exposure noise:
`incoming(x_t) + sigma * (W eps - incoming(eps))`.

When the backbone also receives other channels derived from `x_t` (the legacy copy
channels, or every channel under `passthrough: "full"`), the network can rebuild
`incoming(x_t)` and subtract it. That isolates a projection of the true noise, and so of
the clean latent, at any noise level.

Evidence:

- Linear 3x3 readout of the 16-dimensional clean projection `(W - incoming) x0` from the
  trained bridges (CPU, white `x0`/`eps`):

  | Bridge | sigma | R2 from `x_t` only | R2 from bridge input |
  |---|---|---|---|
  | run 177, full passthrough | 0.6 / 0.9 / 0.97 | ~0 | 1.000 / 1.000 / 0.999 |
  | run 176, legacy copy layout | 0.6 / 0.9 / 0.97 | ~0 | 1.000 / 0.998 / 0.983 |

- Run 177 (step 39846) relies on it. The x0 error of one forward on real latents
  depends on which noise it is given:

  | sigma | true eps | independent eps | zero |
  |---|---|---|---|
  | 0.5 | 0.060 | 0.630 | 0.349 |
  | 0.8 | 0.198 | 2.120 | 1.293 |
  | 0.95 | 0.396 | 4.014 | 2.873 |

- Training loss and single-step predictions improve, because the clean latent is partly
  given. At inference only the initial noise exists, so the readout echoes the
  trajectory. Run 177's samples keep colour but lose structure from about step 6k–10k.
- In weights, the raw-channel embedding grew from zero to half the source-channel norm.
  Blocks 0–1 and the timestep embedding moved most (up to 20% and 7%). The text path
  moved about 0.2%.

The output side is not a backbone-input leak, but it changes the learning objective.
Let the frozen residual operator be `R = I - outgoing_0 W_0`. The input-only fix in
`dd87890b` / `d0bef1ed` still trained `g_theta(x_t, t, c) + R eps` against `v = eps - x0`.
Its ideal MSE solution is `g_theta = E[v | x_t,t,c] - R E[eps | x_t,t,c]`. Inference adds
`R eps_initial`, leaving an extra `R (eps_initial - E[eps | x_t,t,c])`. The initial
noise is not the current posterior noise along the sampling trajectory.

A CPU Gaussian oracle makes this measurable without model-fit or solver uncertainty:
one source channel, two target channels, full passthrough, and identity calibration
on the first channel. The second channel has `R = I`. For standard-normal `x0`, its
MSE-optimal learned term is `-(1-sigma) x_t / ((1-sigma)^2 + sigma^2)`. With the actual
Anima Euler scheduler (2000 steps), keeping the initial output noise gives variance
0.243, while using the exact estimate from the current `x_t` gives 0.999; the target
variance is 1. Refined RK4 integration leaves the legacy variance at 0.243344, so this
is field bias, not discretization error. A good step-0 sample does not validate it.

## Decision

1. Every fresh Anima swap with Gaussian alignment declares `version: 2`,
   `noise_estimate: wiener_radial_v1` and `noise_output: estimated_residual_v1`, including
   equal-channel swaps.
   - Input side: the backbone receives the alignment computed from
     `eps_hat = E[eps | x_t]`. This is a fixed Wiener filter of `x_t`, built from a
     per-channel mean and radially averaged power spectrum of the clean target latents,
     measured on the calibration images during swap initialization. It is a function of
     `x_t` alone. The same applies to the partition global canvas.
   - Output side: the residual uses the same prior evaluated on the current external
     `x_t` and its actual sigma. It never uses the exposure or initial noise.
   - The final prediction, including both bridges and the residual, is a function of
     `(x_t, t, c)` only, identical in training and inference. The Wiener prior is an
     approximation; its accuracy affects initialization, not the validity of this
     MSE objective. The learned term can compensate a deterministic residual.
   - Shared pair boundaries own estimation. Output calls must supply the original
     external `x_t` and sigma; the native prediction cannot substitute for that state.
2. Training refuses every Gaussian declaration missing either estimate marker
   (`uses_exposure_noise`).
   - This includes the input-only Wiener contract used by run 183, not just runs that
     learned the original input readout. Restart from the original base with fresh
     swap calibration; do not relabel a legacy checkpoint as the new contract.
   - Missing `noise_output` retains legacy output behavior at inference. Checkpoint
     metadata distinguishes the contracts; existing inference is not silently changed.
     Version 2 also makes pre-fix readers refuse revised checkpoints instead of silently
     applying their legacy output residual.
3. Fresh MiniT2I / SenseNova pixel swaps declare `patch_noise_estimate: wiener_radial_v1`
   and estimate patch-correction noise from the current `x_t`. Legacy patch corrections
   without this marker are refused at training start, like legacy Gaussian contracts.
   Their inference behavior remains unchanged. The 2026-10-18 audit closes a missing
   patch-contract check in `uses_exposure_noise`.

## Historical initialization measurements (Anima, run 177 config, GPU)

These predate the output-objective audit. They measure step-0 appearance only and do
not justify retaining true noise on the output. The last row was the input-only choice,
superseded by the decision above; revised long-training quality remains an owner-run gate.

| Variant | Leak | Step-0 sample |
|---|---|---|
| Old: exposure noise on both sides | yes | character intact, blurred |
| No alignment | no | uniform noise; the noise complement is never removed |
| Estimate on both sides | no | faint silhouette in noise |
| Standard-normal estimate on input, exposure noise on output | no | character, colours and layout present; green blob artefacts |
| Wiener estimate on input, exposure noise on output (superseded) | no input leak; biased output objective | close to the old init: character, colours and layout intact, slightly hazier |

Relative error of the source-channel input term against the true noise (48 real
latents, fit/test split):

| sigma | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| standard-normal prior | 0.994 | 0.786 | 0.305 | 0.026 |
| Wiener prior | 0.490 | 0.215 | 0.077 | 0.010 |

## Open items

- Both boundaries are ported to Z-Image, FLUX.2, Krea 2, Lens, SD1.5/SDXL,
  Chimera, Qwen-Image 2.1 and Ming; see the porting contract and re-audit.
- Evaluate multi-prompt/seed quality and GPU checkpoint/resume under the new contract.
  The CPU oracle proves objective consistency, not image quality or convergence speed.

## Regression acceptance

`backend/tests/vae_swap_noise_leak_test.py` covers the legacy training refusal,
input/final-output noise independence, actual Anima native/U-Net/global forwards and
bridge backward, frozen prior persistence, VP alpha/sigma and the Gaussian oracle.
`anima_spatial_boundaries_test.py` covers fresh equal/wide/narrow swaps, real codec
calibration, generation modes and checkpoint restoration. Exposure noise belongs only
in the construction of `x_t` and the supervised target for ordinary T2I.

Validation on 2026-10-14: 167 targeted CPU tests, compile and CUDA-stubbed real imports
passed. Owner-authorized run 183 stopped at step 1205; fresh run 184 inherits its
training configuration from the original Anima base (only name/output folder changed).
The official-weight 64-channel swap passed calibration and step-0 sampling, then
recorded finite loss through step 217 and finite nonzero DiT gradients through step 190.
This is startup acceptance, not long-training quality or GPU checkpoint/resume acceptance.

## Run 184 follow-up (2026-10-15)

All 16,000 recorded steps have finite prediction loss, reconstruction loss and gradient
norms. Comparing steps 1-2,000 with 12,001-16,000:

| Training metric (mean) | Initial | Later | Reduction |
|---|---:|---:|---:|
| Prediction MSE | 0.8334 | 0.4732 | 43.2% |
| Clean target-latent reconstruction MSE | 0.2388 | 0.1262 | 47.2% |
| Prediction MSE, equal weighting of ten batch-mean timestep bins | 0.8827 | 0.5251 | 40.5% |

Both predictions are compared in the normalized target VAE coordinates: 64 channels
on the target /16 grid, after unpatchification and output alignment. Reconstruction
uses `x_t - sigma * prediction`; it is latent MSE, not decoded pixel error. The timestep
comparison does not control image content, resolution or CFG dropout. These are
training measurements, not held-out quality acceptance.

The 17 scheduled samples (steps 0-16k) have identical recorded prompt, seed, resolution
and sampling settings. Face and clothing contours improve from initialization, but
rough texture remains and the 16k sample loses the requested looking-back pose.
In a visually verified empty background ROI (`x=32:192`, `y=64:256`), high-pass luma
RMS at Gaussian sigma 1 is 0.390 / 0.255 / 0.318 at steps 0 / 10k / 16k. Luma uses
`0.2126 R + 0.7152 G + 0.0722 B` on stored 8-bit WebP RGB; RMS excludes the ROI's
8-pixel border. Different backgrounds and composition limit this texture proxy.
One prompt/seed does not establish general quality or a best checkpoint.

Full passthrough provides 64 target-channel input and prediction paths beside the
16 legacy-derived components; it does not require reconstructing the target solely
from the original latent. At 16k the additional input projection and output head
each have rank 256/256 (64 channels times a 2x2 patch), and the complete output head
has rank 320/320. CPU SVD uses `max(shape) * eps_float32 * largest_singular_value`.
For the target-only 64-to-64 3x3 bridge blocks, the bound
`s_min(K_center) - sum_{neighbor} ||K_neighbor||_2` is positive: 0.745 on input,
0.886 on output. Zero-padded spatial shifts have operator norm at most 1, so these
blocks retain all target components on any finite same-size grid. This checks the
boundary's representational freedom; it does not establish DiT-internal information
preservation or successful learning of every fine detail.
