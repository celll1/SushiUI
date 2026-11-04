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

An independent execution option, `anima_fuse_pointwise`, fuses DiT
modulation/residual forward and backward plus CNN resize, condition addition
and detail differences. New Anima Full FT runs default to fusion enabled
with `anima_fusion_mode=fused_norm` (AOTAutograd normalization and sums,
accepting rounding differences). `native_norm` retains native LayerNorm and
gradient sums. The fused mode also shares the BF16 input cast across
ordinary Q/K/V linears; its branch gradients can therefore sum in BF16.
Keep whole-model `torch_compile=off`; checkpoint counts, activation offload
and effective batch stay as configured. The mode survives YAML/edit/preset
restoration and separates activation admission profiles. These execution
options are independent of the experimental objective contract and need no
objective reference. The scoped defaults come from `ANIMA_FULL_FUSION_DEFAULTS`
in `param_defaults.py` and are served as `_anima_full_fusion_defaults`.
Explicit false/mode choices and restored legacy YAML take precedence;
other architectures/methods keep their previous defaults. Missing legacy
mode fields retain `native_norm`, including recipes that enabled CNN fusion
before DiT fusion was added.

The [DiT fusion audit](../audits/ANIMA_DIT_TRAINING_FUSION_20261104.md) records
bounded CUDA composition checks and matched full-width timings: about 5%
less forward/backward time and 1.1–1.4 GiB less allocated peak for
`fused_norm`. Optimizer time and production offload are excluded from those
timings. Long-run quality and production throughput remain separate checks.
The earlier [CNN-only audit](../audits/ANIMA_CNN_POINTWISE_FUSION_20261104.md)
describes the previous narrower implementation.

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
at the standard dimensions. Ordinary CUDA training with activation dispatch
also caches them on the device when the available headroom admits the cache;
the dispatcher measures that resident allocation before choosing its activation
budget. Fused/swapped or insufficient-headroom paths retain CPU references.
Reference norms are cached per device, finite candidate checks remain, and
in-radius candidates avoid the projected-matrix expression and copy. Projection
adds no model forward/backward but still reads every constrained matrix.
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

### Monitor charts

The metric selector offers `MLP constraint`, `MLP projection activity`,
`CFG penalty` and `CFG displacement`. Each includes loss on the same step axis;
different units use separate Y axes. Existing custom selections remain intact.

MLP candidate/radius mean and maximum describe FP32 candidates before projection
and stochastic rounding. The boundary is 1; values above 1 trigger projection.
The projected fraction uses only matrices actually updated at that step, with
their count available in the series picker. Accumulation-only, zero-LR, missing
gradient and skipped optimizer updates add no MLP measurements. These are
constraint diagnostics, not an additive MLP loss or a measured BF16 weight bound.

CFG charts distinguish the raw cap loss from its weighted contribution to the
objective. Mean/max displacement RMS appear as measured points on the same axis
as the configured limit;
pair count is also selectable. A zero-pair step records zero cap/weighted loss
and no RMS measurement. A zero cap with positive pairs means the displacement
did not exceed the limit. Historical fields that were not saved remain absent;
new instrumentation starts after the next authorized backend restart/resume.

With multiple distinct inputs, the paired partition survey evaluates only the
selected conditional/null rows. A single shared input uses the ordinary paired
full-canvas loss directly, without a survey or per-core backward composition.
Expanded full canvases and frozen null encodings are reused within their valid
step/device scope. Zero-weight penalties collect RMS during the gradient pass;
zero-hinge steps skip the zero surrogate graph. CFG diagnostic scalars are
deferred to the existing post-backward synchronization. Jitter mixes the input
once while retaining the same private draws, FP32 coefficient and model label.
These execution changes preserve the saved experiment objective/RNG contract.

Whole-caption augmentation dropout, trainable encoders, TREAD, stochastic depth,
DiT-BlockSkip and auxiliary objectives are refused. CFG
pairing also refuses Block Swap, fused optimizer groups and fused backward so
weights cannot change between branch gradients or checkpoint recomputations.
Gradient checkpointing with delayed ordinary updates remains available.

### Complete-coverage partition training

CFG pairing and both jitter modes compose with Anima's fixed 2/4-region and
token-threshold partition paths, including Hybrid U-Net/CNN paths and learned
global summaries. Below the threshold, the ordinary full-frame path applies.
Pair selection and jitter draws occur once per original image, before region
execution. Regions and both branches share the same physical mixed canvas,
noise, time label and original caption. The global summary receives that same
canvas with the paired rows expanded alongside local inputs.

The penalty uses the image's full supervised area. For distinct inputs, a detached survey accumulates
`m_i = sum_regions(area_fraction * mean((vc_i-vu_i)^2))` over disjoint cores;
halos supply context without entering the loss twice. With
`alpha = abs(dt_ref)*(g_ref-1)/tau`, the replay coefficient is
`alpha*relu(alpha*sqrt(m_i)-1)/sqrt(m_i)/(q*B)`, defined as zero at zero RMS.
Each region then backpropagates its squared branch difference with this fixed
coefficient. This gives the full-canvas penalty's derivative, rather than a sum
of independently thresholded regional penalties. The forward value reported
as loss remains the measured full-canvas penalty.

The survey adds one no-grad paired forward per unique expanded partition input
when any pair is selected and more than one input group executes. With a single
shared input, its retained graph supplies the full-canvas objective directly.
Replay retains one input group's graph at a time;
all gradients accumulate before the ordinary optimizer update. There is no
weight update between survey, replay or checkpoint recomputation. Partition
timings include the survey. Activation dispatch uses the actual B+K row count;
private pair/jitter draws are shared across admission, retries and microbatch
slices, and advance once per logical iteration. Aborted iterations restore the
private counters. Automatic microbatch planning maps model-row capacity to
original-sample chunks using the actual pair positions, keeps pending gradient
storage fixed, and calibrates peaks using expanded rows. Diagnostics distinguish
original samples, original samples per chunk and expanded rows per chunk.
The effective batch and loss normalization remain unchanged.
Pair counts have separate memory scopes, so a high-pair peak
does not determine admission for a zero-pair iteration. Distinct-input cold
estimates also reserve pending parameter gradients for later forwards. Small
full-frame cold estimates reserve the complete pending gradient set as well.
Conditioning geometry and ordered input shapes have separate memory scopes.
Admission reserves observed allocator overhead and, near a fast-path boundary,
trims cache and rereads capacity before fixing the allocator cap. See the
[continuous execution audit](../audits/ANIMA_ITERATION_SPEED_20261103.md).
Allocator reserves are an explicit Anima workload opt-in. OOM batches do not
raise the high-water reserve, including recovered retries. Optional allocator
diagnostics expose the applied/next reserve, reserved peak, peak gap, trim cost
and signed capacity change; missing history remains absent. See the
[admission review](../audits/ANIMA_ACTIVATION_ADMISSION_REVIEW.md) for metric
semantics and the production-application boundary.
The partition loss version and plan settings are pinned in experimental resume
metadata. MLP projection still runs once per updated matrix after that update.

Expected gradient-pass row work is 1+q. Distinct-input execution additionally
surveys 2K rows per input group. Actual time/VRAM depends on topology, checkpoint
placement, batching and attention. Empty-caption encoding is cached. There is no teacher, old-output
pool or inference change. This soft loss does not guarantee a bound on unseen
inputs, does not target a particular color direction and can suppress useful
conditioning. Empty-caption pairs do not constrain every nonempty negative.

`anima_partition_batch_size` records the primary batch count alongside token and
pair counts. Compare wall-clock iteration times with those dimensions and the
offload mode matched. The unsynchronized partition timer excludes optimizer and
data-loading work; it is not an end-to-end throughput benchmark. GPU validation
of the direct shared-input objective uses a full-canvas autograd oracle and a
deterministic backward control; ordinary BF16 CUDA backward can vary between
identical runs.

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
In partition execution, mixing occurs on the full canvas before cropping;
debug reconstruction uses the physical coefficient s and records it separately
from the model's time label.
The debug-latent API forwards this recorded `physical_input_sigma`; the monitor
shows **Physical input sigma** beside **Timestep**. Older saves without the
field omit the extra row, and a recorded zero remains visible.

Mismatch is an intentionally different objective, not standard flow matching.
Aligned is its matching-time control and also changes the effective sampling
distribution. Lower training loss alone does not establish better generation.
Aligned/swapped codec paths with special noise kwargs and auxiliary objectives
are refused until their physical-time semantics are defined.

## Verification and adoption gates

CPU tests cover FP32/BF16 mixing, exact off/zero behavior, endpoint preservation,
paired gradients, qB expectation and microbatch reduction, immutable references,
moment preservation, projection order, RNG resume and API/YAML contracts.
Partition tests compare values and both-branch gradients against stitched
autograd references across core sizes, halos and shared inputs. A small native
Anima Hybrid U-Net/CNN/global-summary model covers combined updates and exact
weight/optimizer/experiment-state continuation on CPU.
Frontend type/build and form transport checks are separate from browser acceptance.
The bitsandbytes hook's CPU protocol test is not a CUDA-kernel acceptance test.

The [bounded CUDA smoke](../reference/validation/anima_partition_experiments_2026-11.json)
also exercised an existing Hybrid U-Net/CNN/global-summary composition with 942
named AdamW8bit states restored and none fresh. Fixed 2/4-core cases covered
shared inputs, multiple input groups and an explicitly tightened diagnostic
threshold that activated the CFG penalty. All three experiments updated
together with finite gradients and 32 projected MLP matrices. The diagnostic
threshold is separate from the production setting.

No multi-process DDP or quality improvement is established. Before adopting
quality claims, compare matched starting weights and
named optimizer state, inputs/noise/sigma, lambda-zero controls, time, VRAM,
projection saturation and per-sigma conditional/null errors. Evaluate held-out
generation with inference CFG limits both off and on. Brightness alone is not
quality or evidence of recovered features. Keep per-item evidence private under
the [publication rules](../README.md#content-rules).
