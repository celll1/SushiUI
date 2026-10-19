# Run184: velocity checkpoint rollback with parent U-Net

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
