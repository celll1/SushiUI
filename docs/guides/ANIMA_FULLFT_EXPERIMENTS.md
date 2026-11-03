# Anima Full FT experiments

Three independent, opt-in training experiments are available for Anima velocity
Full FT. They are comparisons, not validated remedies for darkening or lost
character features. All switches default off. Existing generation CFG controls
and saved training runs retain their behavior.

Defaults come from `TRAINING_DEFAULTS` in `backend/api/param_defaults.py`.
`TrainingRunCreateRequest`, generated YAML, presets and the training form carry
the same fields. The form shows the section for Anima Full FT and lets a user
disable restored options after switching architectures or methods.

## Starting and resuming

Set `anima_experiment_reference_path` to an immutable single-file starting
checkpoint outside the new run's output directory. Use a dedicated output
directory and protect the reference from other runs' rotation or overwrite.
The checkpoint is an identity/reference source, never an output teacher.
A new experiment must start from that file's exact SHA256. It does not
automatically roll back to an older model.

The training-state sidecar records the reference hash, all experiment settings,
target names, the resolved CFG-null rate, world size, independent RNG counters
and per-matrix update counts.
Resume refuses changed objectives, references, world size, disabled experiments
or a missing state sidecar. A legacy sidecar without experiment metadata is
accepted only when its checkpoint is the declared starting reference. Optimizer
moments and ordinary scheduler/resume requirements remain in effect.

Frozen text/image encoders and a conventional optimizer are required. Initial
support is velocity output only. Changing these experiment settings on resume
requires a new experiment rather than continuing the old objective silently.

## MLP radius constraint

Enable `anima_mlp_constraint_enabled`. `anima_mlp_constraint_scope: middle`
selects `blocks.6..21.mlp.layer1/2.weight` (32 inherited DiT matrices); `all`
selects blocks 0..27 (56 matrices). Missing, frozen, duplicate or shape-mismatched
targets are refused. Added U-Net/CNN paths and other matrices remain trainable
under their ordinary optimizer contract.

For each selected matrix, let W0 be its starting FP32 reference, rho be
`anima_mlp_constraint_radius`, and Wcandidate the ordinary AdamW candidate:

```text
D = Wcandidate - W0
R = rho * ||W0||F
Wnext = Wcandidate                 when ||D||F <= R
        W0 + D * R / ||D||F        otherwise
```

The in-radius candidate is preserved exactly. Weight decay counts toward the
distance. Adam moments are untouched. Projection runs once per actually updated
parameter, after the optimizer candidate and before stochastic rounding, rather
than once per accumulation microbatch. Missing gradients, zero LR and updates
skipped by a scaler do not trigger projection.

Supported optimizer paths are ordinary FP32-owner torch AdamW and bitsandbytes
AdamW8bit's per-parameter update seam, including its fused backward route.
BF16 owners require FP32 stochastic-rounding candidates. Rounding can place the
stored BF16 matrix slightly outside the FP32 radius; the radius is not a strict
bound on the final quantized representation. Other optimizer paths fail closed.
Fused optimizer groups are refused; they do not share the installed update seam.

References stay FP32 on CPU: about 2 GiB for middle or 3.5 GiB for all matrices
at the standard dimensions. Projection transfers one reference at a time and
creates additional GPU intermediates. It adds no model forward/backward, but
per-update transfer and O(parameter count) bandwidth costs require measurement.
The default rho=0.01 is a comparison value, not a proven safe boundary. A radius
cannot guarantee preservation of a model's outputs or unconstrained weights.

## Paired CFG displacement penalty

Enable `anima_cfg_penalty_enabled`. Each image has an independent Bernoulli
inclusion probability `anima_cfg_pair_probability` q, unrelated to sigma,
content or predictions. Original caption conditioning is retained even when the
ordinary CFG-null label selects the empty branch. Private selection RNG does
not consume the noise/sigma/dropout RNG. All timesteps remain eligible.

The selected images receive both caption velocity vc and empty-caption velocity
vu, using the same model weights, input, noise and sigma. A single combined
forward contains B ordinary rows and K counterpart rows. Both branches receive
gradients, including checkpoint recomputation before the delayed optimizer step.

```text
e_i = abs(dt_ref) * (g_ref - 1) * RMS(vc_i - vu_i)
phi_i = max(e_i / tau - 1, 0)^2
Lcap = sum(selected phi_i) / (q * B)
L = Lflow + lambda * Lcap
```

RMS and the penalty use FP32 over each image's latent elements. Zero differences
and zero selected images have finite zero gradients. The qB normalization is
unbiased, including with no selected rows. It uses the original image count,
not the selected count. Existing equal-sized microbatch/rank means preserve this
normalization; uneven distributed batches are not separately accepted.

On paired images the flow term is `(1-p_null)*MSE(vc,y) + p_null*MSE(vu,y)`;
other images use ordinary sampled CFG-null labels. Thus pairing preserves the
expected flow objective and changes its variance. Lambda=0 keeps this paired
flow control. The target remains `noise-clean_latent`.

Fields `anima_cfg_reference_scale`, `anima_cfg_reference_step` and
`anima_cfg_penalty_max_rms` define g_ref, abs(dt_ref) and tau. Their defaults
7, 0.05 and 0.025 refer to a diagnostic inference condition, independently of
training sample CFG/steps. Training sigma differences are never used as an
inference interval. Lambda defaults to zero; enabling the toggle alone does
not apply a positive penalty.

Whole-caption augmentation dropout, trainable encoders, TREAD, stochastic depth,
DiT-BlockSkip, partition training and auxiliary objectives are refused. CFG
pairing also refuses Block Swap, fused optimizer groups and fused backward so
weights cannot change between branch gradients or checkpoint recomputations.
Gradient checkpointing with delayed ordinary updates remains available.

Expected DiT row work is roughly 1+q, with actual time/VRAM depending on batching
and attention. Empty-caption encoding is cached. There is no teacher, old-output
pool or inference change. This soft loss does not guarantee a bound on unseen
inputs, does not target a particular color direction and can suppress useful
conditioning. Empty-caption pairs do not constrain every nonempty negative.

## Input jitter controls

`anima_input_jitter_mode` selects independent comparisons:

| Mode | Physical input coefficient | Model time label |
|---|---|---|
| `off` | sigma | sigma |
| `mismatch` | s | sigma |
| `aligned` | s | s |

With amplitude `anima_input_jitter_strength` a in [0,1), draw r uniformly in
[0,a) for each image and compute `s = sigma - r*sigma*(1-sigma)`.
Mix `x_s = (1-s)*clean + s*noise` in FP32 before casting to training dtype.
The velocity target is unchanged, and no ds/dsigma multiplier is applied.
Sigma 0 and 1 retain their endpoints. Off mode and a=0 retain the ordinary
mixing path exactly and consume no jitter RNG. No sigma filter is introduced.

Mismatch is an intentionally different objective, not standard flow matching.
Aligned is its matching-time control and also changes the effective sampling
distribution. Lower training loss alone does not establish better generation.
Aligned/swapped codec paths with special noise kwargs and auxiliary objectives
are refused until their physical-time semantics are defined.

## Verification and adoption gates

CPU tests cover FP32/BF16 mixing, exact off/zero behavior, endpoint preservation,
paired gradients, qB expectation and microbatch reduction, immutable references,
moment preservation, projection order, RNG resume and API/YAML contracts.
Frontend type/build and form transport checks are separate from browser acceptance.
The bitsandbytes hook's CPU protocol test is not a CUDA-kernel acceptance test.

No real-weight optimizer update, multi-process DDP run or quality improvement is
claimed by these tests. Before adoption, compare matched starting weights and
named optimizer state, inputs/noise/sigma, lambda-zero controls, time, VRAM,
projection saturation and per-sigma conditional/null errors. Evaluate held-out
generation with inference CFG limits both off and on. Brightness alone is not
quality or evidence of recovered features. Keep per-item evidence private under
the [publication rules](../README.md#content-rules).
