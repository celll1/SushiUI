# Native64 Anima: transferring and removing output R

2026-10-19. This copied-checkpoint experiment starts from the output-preserving
native64 fold of133852, then transfers its output-noise correction into the
trainable DiT/readout. It follows the failed
[abrupt-removal controls](ANIMA_DIRECT_NATIVE_MIGRATION_20261019.md).
It retains spatial halos, flow biases and input-side Gaussian noise alignment;
it is not the ordinary patch-only, all-corrections-removed variant.

## Initialization and optimization

Anima remains flat ssDiT28, patch2, N1024/D2048 at1024x1024. Qwen2.1 VAE uses
64 channels and W/H compression16, with normalized diffusion state
`[1,64,1,64,64]`. U-Net, SDXL-like, refiner and token lifting are off. The
global adapter is folded and retained but inactive on these whole-canvas calls.
All64 output coordinates are native target coordinates; no old16 activation
or separately parameterized old16 output branch remains.

The source is the copied133852 artifact SHA256
`ea268d004cfcf2afb475d70e1a77bcd5ab3825ccb0d9f2d710334ba733a7a52b`.
Folded IO preserves the existing spatial operator, biases and calibrated noise
terms. Six FP32 source-prediction comparisons have MSE1.62e-12 to3.35e-12.
Initial pure generations also compare against the exact cached source latents.
Shared image/text tensors are hashed unchanged before training. Folded global
input halo/bias/noise tensors are new coefficients, not common trunk tensors.

An optional offline ridge fit predicts R's contribution from the modulated
hidden features entering the existing central output linear layer. It uses
48 calibration states from eight general images, with caption/null conditions,
relative ridge .01 and FP64 normal equations. It adds no layer or runtime
dependency. The fitted head coefficient is introduced in proportion to removed
R: reducing its strength from lambda_old to lambda_new adds
`(lambda_old-lambda_new)*fitted_coefficient` to the existing head weight.
The head remains freely trainable throughout.

The1000-update trial warms learning rates over100 updates. R stays at1 for
the first100, then follows a cosine-squared fade over800 updates and is exactly
zero from update901 onward. Its coefficient is frozen and excluded from the
optimizer, preventing training from restoring the retiring bypass. Other image
weights, native IO and folded spatial/input coefficients train normally.

Weights are FP32 and training compute is BF16, with AdamW8bit and inherited
moments. Two body/native-IO LR pairs are tested:3e-5/3e-4 and3e-6/3e-5.
The text conditioner LR is2e-7. Per-parameter clip8/warmup200 and global clip1
are used.
The normal named optimizer restore retains683 source states, with all
4,198,197,440 state-tensor elements bit-identical at initialization.

Training loss is1.0 times frozen-source prediction MSE plus0.1 times ordinary
target-velocity MSE. The teacher sees the identical captured current x_t,
timestep and text, and supplies only a loss target. No clean teacher latent
or source output is a student-forward input. Fresh noise and eight stratified
sigma bins are used. Conditioning is25% null,25% generic portrait/landscape
and50% calibration caption. Two validation images and their captions do not
train. This temporary teacher is deleted before final inference/export.

## Physical R removal and restoration

`TargetChannelIO.remove_output_noise()` requires a calibrated, frozen,
exactly-zero coefficient with no pending gradient. It removes the parameter
and sets the explicit saved `output_noise_disabled: true` declaration,
updating its identity digest. The standard constructor/loader then restores
the spatial/input coefficients without allocating or evaluating output R.
Existing artifacts omit this flag and retain their previous behavior.

This distinction concerns the output bypass. The calibrated noisy-state prior
is still used by input alignment; it never receives the actual exposure noise
or a clean teacher image. Final64-channel readout consumes DiT hidden features
and spatial heads, not an additive noisy-state output correction.

A real two-update GPU preflight confirms common optimizer-state preservation,
physical parameter removal, bundled checkpoint writing and ordinary reload.
The reloaded pure-T2I latent is bit-identical to the pre-save result. Its
abrupt one-update fade deliberately collapses output and is a harness check,
not evidence of successful quality transfer. The production run remains stopped.

The combined CPU regression passes239 tests. Two further tests verify spatial
phase/halo readout geometry and actual partitioned generation after R removal;
both pass in a focused six-test run. These checks cover the zero-R saved format,
strict rejection of stray R weights, existing alignment declarations, native
IO, teacher independence and partitioned training/generation. Syntax checks
and real imports pass without initializing CUDA. A final targeted run passes
all52 target-channel/native-conversion cases after simplifying the experiment
CLIs to the modes actually exercised above.

## Measurements

Fixed-noise validation uses two images, two noise seeds and sigma
.0625/.25/.5/.95. Current-strength and forced-zero-R evaluations are separate.
Pure T2I uses Euler40/shift3, portrait seed611809507/CFG3.5, landscape
seed918273645/CFG3.5 and the validation-caption pair seed611809507/CFG1.
Stored weights, model inference, state/time/CFG, Euler integration and frozen
full-canvas VAE decoding are FP32; images are PNG. They contain no teacher
latent input. Matrices label forced-zero previews separately from final
physical parameter removal.

### Completed velocity-readout experiments

The higher-LR trial is stopped cooperatively at update200: its source-prediction
error increases markedly before appreciable R removal. R strength is still
.962688, so this is not a completed R-free transfer. Raising LR is not a
successful remedy in this control.

The lower-LR trial completes1000 updates, reaches R=0 at update901 and physically
removes it before saving. Source/shared optimizer-state restoration and normal
checkpoint reload pass. Reloaded portrait generation is bit-identical to the
pre-save result. Pure T2I for all three prompts nevertheless remains colored
noise. The completed trial takes1092 seconds and peaks at32.91GiB allocated GPU
memory; those figures include this offline harness, not production throughput.

An independent initialization fits R into the existing central and spatial
output heads without updating the DiT. Each output patch phase reads the
appropriate four neighboring hidden tokens. Randomized geometry and actual
model comparisons verify the scatter: six real forward closures have
MSE1.74e-12 to6.03e-12 against `old_prediction - R + fitted_R`.

Relative ridge.01 reduces calibration R MSE from1.706211 to.348537; fitting only
the central head leaves.769790. Weakening ridge to1e-4 or1e-6 marginally reduces
calibration error but worsens high-noise validation error. This is not simply
an overly strong ridge penalty. The spatially fitted R-free checkpoint also
fails all three pure generations in both FP32 and BF16 model execution.
Its ordinary save/reload is bit-identical, so the failure is not a lost weight
or declaration at serialization.

Mean target-velocity MSE across two held-out images and two noise seeds at
each sigma is:

| Readout/configuration | .0625 | .25 | .5 | .95 | Four-sigma mean |
|---|---:|---:|---:|---:|---:|
| Source133852, IO80 and R retained | .900111 | .412124 | .213770 | .349838 | .468961 |
| Native64, spatial R fit, R absent, no DiT updates | 1.012978 | .910957 | .865932 | 1.058891 | .962190 |
| Native64, lower-LR1000 updates, R absent | 1.114167 | .951140 | .874184 | 1.082061 | 1.005388 |

These are complete noisy-state forwards on held-out clean images, distinct
from the noise-to-image pure generations. No production candidate passes.

### Input and prediction-parameterization controls

The original133852 input is not using only its old16 coordinates. At sigma1,
the effective patch2 input operator includes the incoming Gaussian correction.
Old16 and additional64 kernel Frobenius norms are4.86745 and5.96438. Periodic
token-frequency matrices at(0,0),(.25,0),(.5,0),(.5,.5) have all256 nonzero
singular values: minimum.03786--.03793, maximum1.9307--1.9469. This interior,
input-only measurement does not establish invertibility of the transformer,
but rejects an absent or rank16-only input path as the explanation here.

Two inference-only prototypes use fixed source hidden features and new
least-squares64-channel heads on `[h, sigma*h]`:

- Clean/sample prediction: `q = x_clean`, converted for the existing sampler
  as `v = (x_t-q)/sigma` for strictly positive sigma.
- Unit state skip: `F = x_t-v`, converted as `v = x_t-F`.

Both physically remove the calibrated output R; input spatial/Gaussian
corrections remain. The second has an explicit unit state skip and must not be
described as a hidden-only velocity readout. The first also uses the ordinary
state/timestep conversion required by clean prediction. Neither consumes a
teacher image, actual exposure noise or old-model prediction during inference.
Source predictions are offline fitting targets only. Neither prototype is an
implemented production training/save format, and neither is promoted.

The clean prototype produces recognizable portraits and landscapes in FP32 and
BF16, but softens details and changes landscape colors. Its high-noise velocity
MSE is close to source while its clean-side velocity error is much larger:

| Inference-only prototype | .0625 | .25 | .5 | .95 |
|---|---:|---:|---:|---:|
| Clean/sample head | 10.348840 | .736631 | .253895 | .352205 |
| Unit state skip head | .981740 | .634938 | .360386 | .358076 |

For clean prediction, an error in q becomes an error divided by sigma in
velocity, explaining why small clean-image fit errors can still give large
low-sigma velocity error. The unit-skip prototype retains recognizable shapes
but has conspicuous colored speckles. Neither meets the requested preservation
of fine output detail. Clean-head fitting is a useful next initialization
candidate, not evidence that R removal has already solved the artifact.

### Acceptance and interpretation

Run184 remains stopped at133852. The original checkpoint, optimizer, data-state
hashes and API parameters are unchanged; no experimental artifact replaces them.
This fulfills the conditional decision to resume only after a sound migration:
the condition has not passed.

R removal is now supported as an explicit saved artifact and has been exercised
through normal loading, training and generation. The learned source function
depends strongly on R, however, and1000 updates in this bounded transfer do not
eliminate that dependency. This does not prove that R is necessary for a new
native64 model, that R caused the original detail artifact, or that insufficient
N/D is the cause. A further clean-head training control would require its own
saved prediction contract, objective/low-sigma treatment and acceptance checks.

## Reproduction and custody

`examples/anima_output_R_anneal.py` performs the opt-in copied-checkpoint trial;
`anima_output_R_anneal_report.py` renders intermediate/final matrices. Completed
updates can stop cooperatively with the existing pause-request mechanism.
`anima_output_R_spatial_fit.py` captures the frozen hidden states and sweeps
spatial ridge fits; `anima_output_R_spatial_probe.py` verifies the resulting
folded64 checkpoint through actual generation and normal reload. The two
prediction-parameterization prototypes are private exploratory scripts;
the supported runtime remains the explicitly declared velocity readout.
The private optimizer payload includes generators, RNG and clip histories;
completed R removal discards the retired base-R/fitted-head diagnostic tensors.
The original production data cursor is copied unchanged; offline initialization
does not consume the production dataset's batches.

All source files, production settings and run184's stopped133852 position stay
unchanged unless generation acceptance passes. Teacher pixels, reconstructions,
generated reproductions, crops, matrices, decodable latents and weights are
private/ignored and must not be included in Git.
