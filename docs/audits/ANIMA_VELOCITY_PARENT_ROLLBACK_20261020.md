# Run184: velocity checkpoint rollback with parent U-Net

2026-10-21 correction: the owner subsequently confirmed that internal80ch was
already prohibited by the standing C_after64 requirement. This historical
recovery restored80ch/bridge/R and explicitly changed the run policy to legacy;
output/optimizer acceptance did not establish compliance with that requirement.
Selecting a velocity backup did not authorize that architectural regression.
See [the regression audit](RUN184_NATIVE_CHANNEL_ROLLBACK_AUDIT_20261021.md).
The historical measurements below remain valid for the80ch candidate only.

2026-10-20. The owner selected the pre-clean velocity checkpoint after a native64
clean-to-direct-velocity initializer failed generation preservation. This change
starts from the saved velocity function and changes only its hidden-grid/topology.
It does not reverse the clean-head regression, convert80 to64, remove R, change
the prediction target, or change the loss.

## Recoverable inputs

Run184 stopped normally at146001. Its model, named optimizer and training state
were copied and hash-verified before testing. The production family is retained
under `backup/pre_velocity_parent_rollback_146001_20261020/` for recovery.

Both the backup root and `backup/pre_native_clean_133852_20261019/` contain the
same velocity133852 family. The selected model has internal80 channels, the
previous spatial bridge and Gaussian estimated-noise output R, no latent refiner,
and Qwen2.1's native64-channel / W,H16 diffusion state. The source state records
epoch0 / next batch45960 / optimizer and scheduler step133852, with no pending
occurrence gradients. Source checksums:

| File | SHA256 |
|---|---|
| Model | `ea268d004cfcf2afb475d70e1a77bcd5ab3825ccb0d9f2d710334ba733a7a52b` |
| Optimizer | `302c30bb1baaab465e3c95da922a6be1f614f9c73ab5609f9d38f54dd59b1790` |
| Training state | `bffa43d216250dae42f5db237751c8f362450ebd68446c094d845fdb032729ee` |

The native64 clean-head updates after133852 are intentionally excluded from this
continuation. That branch remains recoverable; this is an explicit rollback.

## Converted function

The established v2 parent lift duplicates parent features/positions initially,
with zero child-specific input, phase and position mixing. The middle interval
uses average pooling and nearest residual restoration with parent-average RoPE.
SDXL-like local/down/up/skip residual outputs initialize to zero. All28 DiT
blocks retain D2048. At1024square:

| Layout | Actual block token counts |
|---|---|
| Velocity source: flat ssDiT28 | N1024 for28 blocks |
| N preservation +6F16C6F +SDXL-like | N4096 for6, N1024 for16, N4096 for6 |

Diffusion always uses normalized native `[B,64,1,64,64]`, not an enlarged or
stride8 diffusion canvas. Internal80 remains a separate backbone IO property.
The added paths contain4,532,225 parameters in60 tensors. All696 preceding
Parameter objects and values survive unchanged. Their combined SHA256 is
`1f42d1a465b1388b80dec969497cb08377b5f37d1fff3761b0e4756e69271dfe`.

Both arms predict physical `epsilon-x_clean` velocity and use ordinary unweighted
velocity MSE. Training at sigma0 does not divide by sigma. Its sampled noise is
unobservable from the clean state at that endpoint, as in ordinary velocity
training; finite loss there does not imply zero achievable error. No teacher
output or clean target enters the inference path. Existing input/estimated-noise
bridge behavior is retained rather than recalibrated.

## Matched generation and predictions

`examples/anima_velocity_parent_rollback.py` requires explicit `--execute`, a
stopped training API, verified immutable inputs and30GiB free VRAM. It uses the
actual training SplitLinear IO layout before both arms. Five unchanged general
prompts cover character-B, character-C, character-D, portrait and landscape.
The first four seeds are611809507; landscape uses918273645. Negative prompts are
identical within each pair. Conditions:1024square, Euler40, CFG3.5 constant,
native dynamic shift3.158193, FP32 weights/state/CFG/integration/full-canvas VAE,
BF16 model input/autocast and native SDPA. The production attention backend is
Flash; this is a matched SDPA comparison, not Flash-versus-SDPA acceptance.

| Prompt | Final latent MSE | Decoded RGB PSNR, dB |
|---|---:|---:|
| character-B full body | .000293202 |41.01|
| character-C full body | .000289436 |42.97|
| roll full body | .000265574 |40.72|
| portrait | .000127334 |51.15|
| landscape | .000128818 |46.81|

Visual inspection preserves composition, identity, clothing and fine contours.
These are small arithmetic differences, not bit-exact parity. Fixed-state
predictions at sigma.0625/.25/.75/1 have FP32 MSE4.31e-12--2.25e-11 and maximum
absolute difference2.53e-5. BF16 MSE is8.00e-5--3.14e-4, relative RMS.70--.88%.
The changed token grid changes floating-point reductions even when the initial
mathematical function is preserved. No claim is made that existing block-like
artifacts are removed by this initial conversion.

The normal saved-checkpoint loader restores the converted model. Its full-body
generation is identical to the in-memory conversion: latent MSE0. The source
and converted prompts, full matrices, fixed central512pixel crops, detailed
receipts and tensors remain ignored under
`outputs/audits/run184_parent_velocity_20261019/`.

## Optimizer and finite-update acceptance

The source optimizer and training-state sidecars are copied byte-identically.
The actual common transition validator and trainer's named optimizer loader
restore all691 available source parameter states, including4,201,033,968 tensor
elements, bit-identically. No available common moments are discarded. Sixty
new structural tensors and five existing tensors without saved moments account
for65 fresh states. Names, rather than group indices, determine ownership.

Two disposable batch1 BF16-compute/FP32-weight AdamW8bit updates pass:

| Sigma | Velocity MSE | Gradient norm before global clipping |
|---|---:|---:|
|0|1.066039|6.637630|
|.25|.436033|4.613431|

Peak allocated memory is21.101GiB for this bounded check. This does not measure
production batch4, high-resolution partitioning or long-term stability. The
production candidate was saved before these two updates; its hash is unchanged
after the canary. Candidate SHA256:
`d971e6a81373d043c7762730fe17a75783ffdf5e78cbf4c450f14eff75fa9302`.

## Why the rejected clean-head reversal was different

The earlier clean migration changed both raw prediction and training target:
it fitted `q=(W0+sigma*W1)h` to `x_t-sigma*v_source`, replaced the head and removed
output R. Generation then returned `(x_t-q)/sigma` in FP32. This preserved a
recognizable source approximation with accepted softening, not an invertible
reparameterization. Its zero-error acceptance figures compare that approved
prototype to the saved implementation and its reload, not the old velocity
checkpoint to the clean approximation.

For positive sigma the mathematical q-to-velocity formula remains exact for the
current q. Regressing a new direct-velocity head from hidden features while
removing that state-dependent formula is another approximation, not the inverse
of the previous regression. The first such head, head-only dataset aggregation
and an inverse-sigma-feature diagnostic all failed pure-T2I preservation and were
not installed. Calibration error alone was an inadequate acceptance gate.

The rejected artifact-format/runtime edits were withdrawn from the product
diff; private experimental source snapshots and results are retained for audit.
This rollback avoids that approximation by using a checkpoint which already
predicts velocity. Native64 clean artifacts elsewhere retain their existing
declared behavior; loading them does not silently change their target.

## Production handoff

The accepted converted model and the original optimizer/state family are
installed at133852. The146001 family is moved out of automatic checkpoint
selection into its protected backup. Run184 explicitly selects133852, preserves
N, requests6F16C6F hybrid execution and leaves the refiner off. The channel policy
is explicitly legacy so the retained80-channel architecture is unambiguous.
All other parameters, datasets, LR/clipping and sample configuration remain
unchanged. No server restart is required. Actual resumed-step verification is
recorded after startup rather than inferred from an accepted start request.

The API accepted the new continuation at15:08:07 UTC on2026-10-19
(00:08:07 JST on2026-10-20), explicitly recording `resumed_from_step:133852`.
The first status snapshot still describes caption initialization with process
step0; its top-level146001 step/loss are stale database values from the stopped
branch and are not evidence that the new child trained at146001.

The final related CPU run passes36 cases with CUDA uninitialized. Changed probe
syntax and real module imports pass. Runtime experiments which were withdrawn
are absent from the product diff. There are no API/default/frontend changes.

### Actual production continuation confirmed

At15:35 UTC on2026-10-19 (00:35 JST on2026-10-20), the training status reports
step134005, phase `training`, finite velocity loss.275531590 and body LR7.5e-7.
The new child log confirms resume from133852 / next batch45960, all691 named
optimizer states restored,65 starting fresh, and the unchanged dataset's RNG
restored. There is no traceback in the inspected log. Activation dispatch uses
CPU offload for larger buckets; this is not an initialization failure.

The process-manager auxiliary fields remain `current_step:0/current_loss:null`
even after these updates, so that proxy cannot establish completion. Independent
evidence resolves the ambiguity: a newly written134000 checkpoint, optimizer and
state family is timestamped00:34 JST; its state records epoch0 / next batch46108,
optimizer step134000 and scheduler step134000. This is148 updates after133852.
The status now reports a new loss and a step above133852 rather than the prior
branch's stale146001 value. No process-counter fix is made in this follow-up.

CPU inspection of that new checkpoint's metadata confirms velocity prediction,
internal80 channels, Qwen2.1 native64/W,H16 latents, zero refiner tensors and the
saved hybrid topology. The live run configuration still selects `preserve_nd`,
legacy channels and middle blocks[6,22) with factor2x2/parent-average positions.
The bounded startup follow-up is stopped after this confirmation. The run and
server remain untouched by the confirmation task.

No images, reconstructions, matrices, decodable latents, fitted coefficients,
checkpoints, optimizer payloads or probe ledger entries belong in Git. Only the
probe source and this method/aggregate audit are committed.

## Added-path learning audit after3148 production updates

The owner requested a read-only check while run184 continues. The API reported
step137167 / finite loss.427143693 / phase `training` at the initial check.
The completed137000 family was compared with the pristine converted133852
artifact. No run, server, checkpoint, optimizer, target or configuration was
changed, and no additional GPU context was created. The two weight observations
are initialization and3148 updates; intervening saved weights had already been
pruned by the run's configured retention. This is not a reconstructed growth
curve.

`examples/anima_parent_path_audit.py` reads only the60 added parameter tensors
and mmap-loads the named optimizer file on CPU. All60 tensors changed, all60
are owned by `base.fresh` at LR7.5e-7, and all60 have3148 optimizer steps and
nonzero first and second moments. The new paths use the body LR, whereas the
existing target IO has its separate10x multiplier. Zero-initialized weights
becoming nonzero, together with nonzero optimizer moments, establish that
training gradients reach the paths; AdamW decay alone cannot explain this.
This does not measure a live instantaneous gradient.

| Parameter | Weight RMS at137000 | Gradient EMA RMS |
|---|---:|---:|
| child input64-to2048 |2.11269e-4|6.11267e-4|
| four child phase embeddings |9.90515e-5|7.39212e-4|
| position mix, scalar absolute value |6.93912e-5|1.04608e-2|
| local correction after block0, output projection |8.26263e-5|1.18688e-4|
| local correction after block0, reduction projection |1.27660e-2|3.27936e-7|
| skip0-to27, restore projection |1.86613e-5|3.20668e-7|

Here gradient EMA RMS means `sqrt(mean(v)/(1-beta2**step))`, decoded from
bitsandbytes' saved256-element blockwise moments. It is an approximate,
bias-corrected RMS of the gradients received by the optimizer, after the run's
clipping, rather than an unclipped gradient or its maximum. The scalar position
mix is positive. Its small value leaves the RoPE close to duplicated parent
coordinates; it is not forced to1. The six pairwise phase-vector RMS differences
are3.31e-5--1.67e-4, so the four phase vectors are no longer identical.

### Child features and functional contribution

`examples/anima_parent_feature_probe.py` reconstructs the saved native modules
and executes the existing bridge, patch, token lift,28 DiT blocks and hybrid
runtime. It streams one block's FP32 weights at a time on CPU, with two threads
and below-normal process priority, rather than placing another model on the
training GPU. It does not decode or save an image. The input is a saved general
training example, native `[1,64,1,76,52]`, from step136700. Conditioning uses the
previously saved general character-B full-body prompt through this checkpoint's LLM
adapter. That is deliberately a fixed feature diagnostic, not the image's
matching caption, a training-loss estimate or a sample-quality comparison.

For each2x2 group, let `h_bar` be the average of the four children. The child
deviation is `RMS(h_child-h_bar)`, reported relative to the whole hidden RMS.
The FP32 trace at its recorded sigma.796875 gives:

| Stage | Child deviation RMS | Fraction of hidden RMS |
|---|---:|---:|
| after lift |.00117629|.72535%|
| after block0 |.00219068|.18004%|
| after block5 |.270968|.13661%|
| after block22, after coarse-to-fine restoration |.270470|.07970%|
| after block27 |.289765|.02554%|

Resetting only the60 added tensors to their saved initialization, with the
137000 common DiT/bridge/head weights unchanged, makes child deviation exactly0
at every listed stage. The full native velocity prediction changes by relative
RMS.21278%, MSE1.24289e-5. This establishes a nonzero functional contribution of
the added paths collectively, not a perceptual benefit or the isolated value
of the larger N.

The lift-only sweep uses three saved general training images and sigma
0/.03/.1/.25/.5/.8/1, with fresh `x_t=x_clean+sigma*actual_velocity` constructed
from the saved training record. Only `x_t` and sigma enter the bridge/lift.
At sigma0, the child deviation is.1563--.1862% of hidden RMS; at.25 it is
.1968--.2305%; at1 it is.8290--.8327%. Thus differentiation is present on clean
images as well as noise. These21 states are input-feature checks, not21
complete denoising trajectories. At initialization the corresponding deviation
is0 by construction and by the full reset trace.

The result supports "gradients flow and child features have begun to diverge."
It does not establish that the children have developed four independently
useful semantic representations or that block artifacts have improved. Large
common hidden components also make a raw RMS fraction an incomplete measure
of usefulness.

At sigma.25, reconstructed from the same saved clean/velocity record, the full
CPU native forward was repeated with both FP32 compute and actual mixed BF16
compute/FP32 weights, SDPA throughout. This is not merely rounding the FP32
trace. The child deviation fractions are:

| Stage | FP32 | Mixed BF16 |
|---|---:|---:|
| after lift |.19682%|.21158%|
| after block0 |.04812%|.08497%|
| after block5 |.10750%|.16607%|
| after block22 |.07351%|.12674%|
| after block27 |.03365%|.15274%|

In FP32 the final child deviation is.12261% when normalized to spatial
variation rather than the full hidden RMS. Resetting the three parent-lift
tensors alone, keeping the learned SDXL-like paths, changes the velocity by
relative RMS.51782% / MSE6.26585e-5; resetting all60 gives.53987% /6.81090e-5.
The lift-only reset in mixed BF16 gives.84227% /1.65418e-4. These are differences
between predictions at the same checkpoint/state, not errors against the
target or evidence of image improvement.

Some child variation also arises from the learned SDXL-like convolutions:
with the lift reset, final fractions are.00216% in FP32 and.14307% in BF16.
The much larger BF16 fraction includes numerical amplification of small
perturbations and must not be read as greater semantic specialization.
Neither whole-hidden RMS nor these CPU BF16 traces establish live GPU/Flash
parity or the quality of a full generation trajectory.

The final block-streaming replay reproduces every learned BF16 feature metric
and its prediction RMS exactly. Its sampled working set is3.246GiB; Windows
private committed memory is13.558GiB, so CPU streaming is not a guarantee of
small host commitment. The probe processes have exited and all recorded CUDA
initialization flags are false. At the final read-only API check, run184 is
still training at137268 with finite loss.169999659. No GPU job, sample request,
run interruption or production promotion was used for this audit. Syntax and
real imports of the two probe modules pass without initializing CUDA.

### Analytical initialization candidates

Simply copying the existing patch input weights is a weak approximation to
what this run learned. Define `B` as the average of the four existing patch
phase matrices for the64 native passthrough channels. The best scalar multiple
of `B` explains2.323% of the learned child-input matrix's squared Frobenius norm
(cosine.15242; relative residual.988315). Allowing arbitrary channel mixing
within that64-dimensional basis explains13.594%; the concatenated four-phase
rank256 basis explains26.470%. These are weight-space projections onto specific
bases, not calibration-image reconstruction scores or a proof against other
analytical methods. The passthrough bridge is itself5.974% away from identity in
relative weight norm, so assuming an exact identity there is also unjustified.

Two methods are worth distinguishing:

1. **Keep exact zero-output initialization, improve the internal basis.**
   Use calibration hidden features to choose the reduction/capture directions
   by PCA or whitening, and an identity-centered depthwise kernel as a candidate
   for the local convolutions. Leave every final expand/restore matrix zero.
   Those residual paths still contribute exactly zero initially, regardless of
   the chosen internal basis. This can avoid starting from arbitrary random
   features, but does not itself make the child input nonzero. Compare against
   the current random bases before claiming faster learning. High-pass/spatial
   variation should inform the basis rather than just large common components.

2. **Fit a small nonzero update using the complete prediction Jacobian.**
   For matching training images/captions, sample several noise realizations and
   sigma values. Keep the existing velocity convention and construct the usual
   `x_t=(1-sigma)*x_clean+sigma*epsilon`, `v=epsilon-x_clean`. Let `f0` be the
   converted model with zero residual outputs and let only added parameters
   vary in a bounded basis `delta_theta=P*a`. For each calibration state set
   `A=J_added*P`, `r=v-f0`, and use a separate preservation set with Jacobian
   `C`. A regularized linear estimate is
   `a=(A.T*A+lambda*I+mu*C.T*C)^(-1)*A.T*r`.
   Solve it with a stable least-squares factorization, not an explicit inverse.
   The prediction Jacobian must include the intervening DiT blocks, final
   normalization/head and retained output bridge/R. A head-only inverse applied
   to the initial child hidden would omit these transformations.

This second method is analytical for the linearized problem, not an exact
closed-form solution of the nonlinear model. Start with a small basis/block of
the child input/phase and final residual projections, normalize features, bound
the update, and line-search its scale. The zero-output product structure gives
zero first-order sensitivity to the internal reduction/capture weights at
initialization; fit the final projections first or set the internal basis from
data as in method1. A later small calibration step can refine the approximation.

Calibration may use training images as targets without supplying them to the
model as extra inference inputs. The frozen teacher's original output, clean
target and sampled noise must never become additional forward inputs. With
only a "match f0" objective, the zero solution is already optimal; useful new
detail requires an independent target such as the ordinary velocity target.
Training images and noise seeds must be held out separately for validation,
and pure-T2I full-body samples on held-out prompts must gate acceptance.
Feature fit or one-step MSE alone did not suffice in earlier head migrations.

Do not fit an arbitrary sampled velocity at exactly sigma0: epsilon is
unobservable there. Use positive clocks for the supervised fit, with finite
endpoint checks separately; no inverse-sigma weighting or head/target change
is needed. Choose regularization from held-out behavior and conditioning,
including a gain bound, rather than copying a fixed ridge constant from the
old bridge calibration. Preserve the parent mean where feasible to limit the
coarse disturbance, but zero-mean child updates do not prove full-network
equivalence through nonlinear attention/MLPs and phase-dependent readout.

PyTorch2.10 supplies the relevant [least-squares solver](https://docs.pytorch.org/docs/2.10/generated/torch.linalg.lstsq.html)
and [Jacobian-vector products](https://docs.pytorch.org/docs/2.10/generated/torch.func.jvp.html).
The above is a proposed calibration design, not an implemented production
initializer or an accepted image-quality improvement. A learned137000 path
used as a feature teacher would be checkpoint transfer; it would not prove
initialization from the original base model alone.

All reports, the two small added-path snapshots and calibration diagnostics
remain ignored under `outputs/audits/run184_child_paths_20261020/`. No training
image, reconstruction, caption corpus, decodable latent or learned coefficient
is added to Git.
