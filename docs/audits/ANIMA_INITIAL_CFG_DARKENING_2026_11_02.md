# Anima initial-step CFG darkening — 2026-11-02

Scope: investigate saved generations starting at image hash `43c446eff110276f`.
This is a diagnosis and bounded counterfactual study, not a deployed sampler
change or a general quality acceptance.

## Observations and reproduction

The saved final image, not just a preview, has a severely dark subject and
purple cast. Several neighboring generations show the same failure; others
with the same checkpoint are normally illuminated. An older checkpoint also
has a dark saved example, so the gallery chronology alone does not establish a
new checkpoint-wide regression.

Two failing seeds from the current hybrid Anima checkpoint were reproduced
pixel-exactly, with their original positive/negative text, dimensions, model,
20 Euler steps, CFG 7 and shift 1. All partition modes, LoRA, ControlNet,
Style/Guide, NAG, Spectrum and FBCache were inactive. A trace-disabled replay
of the first seed was pixel-identical to its instrumented replay. The controls
below use generated images, not real dataset images.

## Where darkening enters

The initial latent is ordinary full-canvas Gaussian noise: mean 0.000301,
standard deviation 1.000581, zero fraction 0. The first evaluated sigma is 1.
For the first seed, full-VAE-decoded first-step clean estimates had mean luma
200.15 for the positive branch, 238.70 for the negative branch, and 29.28
after CFG. These are decoded-image measurements; CFG combines latent
predictions, not RGB luminance.

The sampler computes `v = v_neg + 7 * (v_pos - v_neg)` and
`x0 = xt - sigma * v`. The corresponding clean estimates therefore satisfy
`x0_cfg = x0_neg + 7 * (x0_pos - x0_neg)`. Extrapolating the initial learned
branch difference produces a very dark clean estimate. Later positive and
negative predictions both follow the dark trajectory.

All captured tensors were finite. Recomputing the clean-prediction and Euler
update equations from the saved FP32 tensors gave maximum absolute error 0
throughout all 20 steps of the first seed. No sign, timestep-scale, update-size
implementation error or black-filled initialization was found in that trace.

## Matched interventions

Each intervention preserves the original text and seed. CFG-only interventions
retain 20 steps and 40 model evaluations; both branches are still computed.
Luma below uses Rec.709 weights on stored RGB values in the range 0–255.
It measures darkness, not character fidelity or overall image quality.

| Intervention | Seed A mean luma | Seed A pixels below 32 | Seed B mean luma | Seed B pixels below 32 |
|---|---:|---:|---:|---:|
| Original CFG 7 throughout | 35.40 | 80.25% | 59.47 | 72.01% |
| First evaluation CFG 1, then CFG 7 | 188.14 | 1.99% | 183.95 | 7.01% |
| First four evaluations CFG 1, then CFG 7 | 197.08 | 0.62% | not run | not run |
| Last four evaluations CFG 1 | 35.45 | 80.22% | not run | not run |
| First evaluation CFG 3, then CFG 7 | not run | not run | 141.50 | 15.91% |
| Uniform 45 evaluations, CFG 7 | not run | not run | 126.26 | 24.72% |
| Split only the first interval into four, 23 steps | not run | not run | 164.48 | 14.06% |
| Split only the last interval into four, 23 steps | not run | not run | 59.43 | 72.04% |

For seed A, turning off both cross-attention KV caching and pointwise fusion
produced the exact original pixels. Neither optimization caused this failure.
The early-versus-late subdivision comparison uses identical evaluation counts
and preserves every original interval outside the subdivided one.

## The amplified component

For the first seed, 89.44% of the first prediction-difference energy is in the
spatial mean of each latent channel, computed over frame/height/width. This is
a whole-canvas latent offset, not a measure of RGB brightness or semantic
content. Its share falls to 0.50% by evaluation 8 on the original trajectory.

Two first-evaluation controls separate this offset from the remaining spatial
guidance. Let `delta = v_pos - v_neg`, `dc = spatial_mean(delta)`, and keep the
positive prediction itself in both controls. Later evaluations retain CFG 7.

| Initial prediction | Final mean luma | Pixels below 32 |
|---|---:|---:|
| Original `v_pos + 6 * delta` | 35.40 | 80.25% |
| `v_pos + 6 * (delta - dc)` | 168.82 | 11.15% |
| `v_pos + 6 * dc` | 17.06 | 100.00% |

Removing only the excess DC extrapolation restores a visible character in
this control; retaining only that excess DC produces an almost uniform dark
image. This locates a causal component more specifically than simply lowering
CFG. It is not acceptance of DC removal as a general sampling policy: intended
dark scenes, color fidelity, unrelated prompts and composition need controls.

At the same initial noise state, direct forwards near sigma 1 show a gradual
change: the DC energy share is 89.44% at 1, 84.97% near 0.99, 66.20% near 0.98,
and 18.95% near 0.95. These are fixed-state time probes, not later points on a
proper trajectory. They do not support an isolated exact-endpoint failure.
Training casts sampled timesteps to BF16, so uniform sampling can round to
exactly 1; claiming that the generation endpoint is wholly untrained would be
incorrect.

## Checkpoint controls

The official Anima Base v1.0 DiT, an available step-218514 hybrid checkpoint,
and the current step-242174 hybrid checkpoint were evaluated with the same
text, initial noise and current embedded VAE. Each used the same local loader
and sampler; these are not independent ComfyUI runtime reproductions.

| DiT weights | First CFG x0 mean luma | First difference DC share | Final mean luma |
|---|---:|---:|---:|
| Official Base v1.0 | 24.31 | 88.96% | 36.54 |
| Hybrid step 218514 | 37.82 | 85.94% | 42.03 |
| Hybrid step 242174 | 29.28 | 89.44% | 35.40 |

All three exhibit the early color-offset extrapolation under these conditions.
It is therefore not specific to the latest fine-tune or hybrid topology.
Swapping just the official/trained LLM adapters changes the magnitude, but
both crossed combinations retain a large initial DC share (86.91% and 90.03%).
Those mismatched components are diagnostic controls, not usable replacement
models or evidence that adapter training is harmless in general.

## Text padding: upstream and actual training path

There are two different lengths: Qwen/T5 inputs to the LLM adapter, and the
adapter output passed to DiT cross-attention. T5 supplies token IDs here, not
a second text encoder's hidden states. The official model card identifies
[native ComfyUI as its reference generation workflow](https://huggingface.co/circlestone-labs/Anima#installing-and-running).
Its author's public fine-tuning implementation is diffusion-pipe; this audit
does not establish the settings of the original pretraining jobs.

Primary sources were inspected at the following revisions on 2026-11-02:

| Implementation | Token/encoder input | Final DiT conditioning |
|---|---|---|
| [ComfyUI, `bb878b9ee`](https://github.com/Comfy-Org/ComfyUI/blob/bb878b9ee35274e67931634ba9e8c338f8c06035/comfy/ldm/anima/model.py#L177) | [Variable length](https://github.com/Comfy-Org/ComfyUI/blob/bb878b9ee35274e67931634ba9e8c338f8c06035/comfy/text_encoders/anima.py#L8) | Zero-pad adapter output to at least 512; retain longer sequences |
| [Author's diffusion-pipe, `c1159b489`](https://github.com/tdrussell/diffusion-pipe/blob/c1159b4893e06a7a77446b5a3f72aa969836b3f9/models/cosmos_predict2.py#L171) | Qwen and T5 fixed 512, masked | Retain 512, zero masked adapter rows |
| [sd-scripts, `cb70b9685`](https://github.com/kohya-ss/sd-scripts/blob/cb70b96858477e716a2096292ab8aab433277f38/library/strategy_anima.py#L22) | Both fixed to configured maximum; default 512 | [Retain that length, zero masked rows](https://github.com/kohya-ss/sd-scripts/blob/cb70b96858477e716a2096292ab8aab433277f38/library/anima_models.py#L1295) |
| [Diffusers, `86ef420b1`](https://github.com/huggingface/diffusers/blob/86ef420b17363c28e36ebad6b58555e9aa8feda2/src/diffusers/models/condition_embedders/condition_embedder_anima.py#L207) | [Longest in batch, capped by configured maximum](https://github.com/huggingface/diffusers/blob/86ef420b17363c28e36ebad6b58555e9aa8feda2/src/diffusers/modular_pipelines/anima/encoders.py#L119) | Mask invalid rows and zero-pad to `min_sequence_length`, default 512 |

The saved production run185 config uses `text_encoding_mode: swap_onthefly`.
Its prefill/refill call `BaseTrainer.encode_caption`, then
`training/ops/anima_ops.encode_prompt`, which reuses the generation encoder:
both Qwen and T5 use fixed 512. Generation and this training path already
match. There is no demonstrated variable-versus-fixed mismatch for this run.

The separate `cpu_prefetch` path calls `encode_prompts_batched`. It currently
uses longest-in-batch for both Qwen and T5. Collation only pads to the longest
provided item, and `Anima._preprocess_text_embeds` zeros invalid rows without
restoring a 512 minimum. Consequently the final conditioning length can
depend on batch/cache contents. That is a separate consistency defect, not a
verified cause of the present run's dark outputs. A subsequent fix should
preserve dynamic Qwen processing while enforcing the final conditioning
contract across training and generation; generation should not simply discard
its existing padding.

Zero conditioning rows are not masked out of DiT cross-attention. Removing
them changes its normalization, so a short unmasked context is not equivalent
to a context padded to 512. An actual-weight control using compact Qwen/T5
inputs (76/86 positive, 24/26 negative tokens), followed by zero-padding the
adapter output back to 512, retained the dark failure: final mean luma 35.49,
79.59% of pixels below 32, first difference DC share 89.40%. Initial positive
and negative velocity MAEs versus the fixed-input baseline were 0.00209 and
0.00176. This is approximate numerical agreement, not pixel identity or full
ComfyUI parity. Dropping final T5/context padding without restoring 512 instead
destroyed the character or produced a nearly black image.

## Conclusion and limits

In these two failures, high CFG on the initial high-sigma prediction, followed
by a coarse Euler update, extrapolates a large whole-canvas latent color offset
and is a direct trigger for darkening. Restricting that component, restricting
initial guidance, or resolving the first interval changes the result; modifying
only the tail does not recover it. The tested update equations are correct,
and equivalent final-512 padding retains the failure.

At nearly pure noise, interpreting the model's initial prediction as a
text-conditioned global color prior is consistent with these observations.
This is an inference about the measured predictions, not proof of a universal
property of velocity prediction or the Anima architecture. Anima uses flow
velocity `noise - clean`, which should not be conflated with the VP-diffusion
`v_prediction` parameterization. Original Base reproduction weakens a
fine-tune-only explanation, but the shared local implementation and limited
prompt/seed coverage leave broader architecture/training claims unverified.

A prompt-independent high-sigma guidance warmup is a plausible same-evaluation
remedy. It changes composition as well as illumination, so adopting it as a
default needs broader acceptance on bright and dark controls. No negative
prompt edits, automatic exposure correction, global CFG change or production
sampling policy change was applied by this investigation.

## Follow-up: nominal noise level versus early state calibration

The follow-up question is whether an early update raises the effective SNR
beyond the next timestep's training input, rather than merely whether early
conditioning matters. Reanalysis uses the saved failing seed A tensors; it
does not infer SNR from decoded brightness or latent mean divided by variance.

For this rectified-flow path, the training input is
`x_sigma = (1 - sigma) * x_clean + sigma * epsilon`. At the first evaluation,
`x = epsilon` and `sigma = 1`, so the first Euler update is exactly
`x_0.95 = 0.95 * epsilon + 0.05 * predicted_clean`. This algebra alone does
not establish calibration: `predicted_clean` can contain excessive bias or
depend on the initial noise. It is also not the unknown true clean sample.
The distinction between forward conditional paths and the learned marginal
flow is described in [Scaling Rectified Flow Transformers, section 2](https://arxiv.org/html/2403.03206v1).

We fit each updated tensor's spatially centered component against the saved
initial noise and separately fit Fourier coefficients above radial frequency
0.25 cycles per latent pixel. These are initial-noise preservation diagnostics,
not a unique separation of true signal, bias and independent noise.

| Next sigma | Fitted initial-noise gain | Gain / sigma | High-frequency gain / sigma |
|---|---:|---:|---:|
| 0.95 | 0.950444 | 1.000468 | 1.000460 |
| 0.90 | 0.900897 | 1.000997 | 1.000994 |
| 0.85 | 0.851515 | 1.001782 | 1.001690 |
| 0.80 | 0.802429 | 1.003037 | 1.002706 |

At sigma 0.95, high-frequency power relative to the initial noise scaled by
sigma is 1.000931. These diagnostics do not show a large premature loss of
noise in this failure. Initial projections on the current/older/original
character traces are also close to nominal, but do not identify true SNR.

At the same initial state, reconstructing CFG 1 and CFG 7 from the two saved
branch predictions gives the following squared-latent means. No extra model
evaluation, prompt edit or trajectory change is used for this comparison.

| First clean prediction | Total power | Channel spatial-mean power |
|---|---:|---:|
| Positive branch / CFG 1 | 0.281995 | 0.270732 |
| CFG 7 | 1.990114 | 1.661309 |

The extrapolated prediction therefore has 7.057 times the total power and
6.136 times the channel spatial-mean power. The injected contribution to the
next state has power `0.05^2 * 1.990114 = 0.004975`. Calling all of this useful
signal would conceal the bias under investigation.

A bounded reference control encodes three currently API-verified, general-rated
real images with the unchanged native VAE and training normalization. Images
are aspect-preserving center crops to the failing canvas, 768 x 1344. Current
file SHA256 must match the API before opening; two other candidates without an
API hash were excluded. Proof, paths and hashes remain local. Two references
are from active dataset 19 and one from archival dataset 6; two are close
transformed-form portraits and one is a pre-transformation portrait. This is
not an independent, representative estimate of the training distribution.

Their clean total powers are 0.468276–0.495394 and channel spatial-mean powers
are 0.255865–0.318512. Actual forward noising at sigma 0.95 injects signal power
0.001171–0.001238. The failing prediction injects 4.017–4.250 times that total
power and 5.216–6.493 times that spatial-mean power. This establishes a mismatch
against these reference crops, not a universal permitted-SNR threshold.

The distinction matters even while almost all per-pixel power is noise. There
are 16,128 latent pixels per channel, so averaging independent unit Gaussian
noise over the channel leaves expected variance `sigma^2 / 16128`. At sigma
0.95 this is only 0.00005596. The injected CFG 7 spatial-mean power is 74.22
times that variance; the forward reference signal is 11.43–14.23 times it.
These are bias/signal-to-noise power comparisons in the spatial-mean subspace,
not proof that the full state has the SNR of a later timestep. Large coherent
color offsets can therefore dominate that subspace while high-frequency noise
remains close to its nominal amplitude. Full-image SNR alone would miss this.

The supported interpretation is an excessive early coherent displacement in
this failure, with no evidence here of large global noise depletion. A later
conditional denoiser receives the shifted state; nominally high sigma does not
guarantee that it will undo that displacement. The saved Euler path introduces
no new stochastic noise. This is consistent with, but not proven by, the
[guidance-interval study's high-noise distribution-skew examples](https://arxiv.org/html/2404.07724v1).
That study is not an Anima SNR calibration experiment. Inferring a later
effective timestep, proving conditional out-of-distribution status, or adopting
noise reinjection requires more than these projections and three reference
images. No sampler, training rule or production setting was changed.

New scripts and numeric receipts are in `local/snr-calibration-20261102`;
three reference latent tensors remain in the separately inventoried, ignored
`outputs/snr-calibration-20261102`. The VAE-only process completed with unchanged
serving identity and last-model bytes, training stopped and generation idle.
The owner's existing frontend package-hash change was preserved. The new
tensors are `cleanup_proposed`; nothing was deleted.

## Runtime and artifact boundary

The owner training and generation endpoints were idle before each probe.
Weights were read in a separate diagnostic process. The live backend was not
restarted or reconfigured, and no training stop/start, optimizer reset, gallery
DB write or model switch was performed. Its model identity and last-model file
remained unchanged. GPU memory returned to the pre-probe idle range.

Raw prompts, original-image references, tensors, decoded steps, receipts,
hashes and numeric analysis remain in ignored local evidence/output roots.
Primary-source snapshots and their revision/hash manifest are also local.
One padding diagnostic had a wrapper batch-axis error and was retried; a
second control reused the first control's compact prompt cache and is excluded
from fixed-target comparisons. Neither is evidence of a production failure.
Recognizable character images, contact sheets and decodable tensors are not
committed. The shared probe ledger retains them for owner review and validation
of a subsequent initial-guidance remedy; release requires accepted replacement
evidence or an explicit decision to stop that investigation.
