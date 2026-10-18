# Anima133852: bridge-free native64 migration

2026-10-19. This audit concerns a copy of the stopped production checkpoint,
not the random-image-DiT capacity control. It tests replacing legacy IO80 with
ordinary IO64 while retaining the learned image/text network and compatible
optimizer state. Runtime and optimizer migration are implemented, but all tested
plain bridge/R-free initializers fail pure-T2I generation acceptance. Run184
therefore remains stopped at133852 with its original files and settings.

## Runtime and preservation contract

Both variants use flat Anima ssDiT28, patch2, legacy 1/4N: N1024 and D2048 at
1024x1024. The frozen Qwen2.1 codec has 64 channels and W/H compression16.
The normalized diffusion state is `[1,64,1,64,64]`. Neither arm has a refiner,
token lift, U-Net or SDXL-like module. The inherited global adapter is retained
in native coordinates; these N1024 probes do not activate partitioned execution.

Source IO80 has a separate old16/target64 readout factorization, spatial bridge
and estimated-noise R. The candidate deletes the bridge module and every spatial
halo/noise coefficient. Its input maps 256 target patch values plus four padding
values to D2048; its head maps D2048 directly to 256 target values. There is no
separate old16 readout and no external state-dependent output correction.

Codec metadata is declarative only. The normal VAE facade still performs the
codec's own normalization. The normal model loader restores scale16/channels64;
generation does not monkeypatch geometry or use a retained computational bridge.
Wrong codec identity/compression, conflicting alignment metadata and stray bridge
weights are rejected. Saved/reloaded CPU forward equality and a real frozen-codec
encode/decode shape check cover this boundary.

Conversion hashes every shared state tensor before/after and checks equality.
The real named optimizer restore retains683 parameter states, with all
4,198,197,440 retained state-tensor elements bit-identical after device transfer;
eight old IO/bridge states are discarded. Seven live parameters have no saved
state: the two native IO projections and the five previously inactive global
adapter tensors. Reparameterized global K/V/Q must start fresh in any case.
The unused parked refiner is removed only from the converted optimizer copy.
The source training-state JSON is copied byte-for-byte, preserving step133852,
epoch and batch cursor. Source model SHA256 is
`ea268d004cfcf2afb475d70e1a77bcd5ab3825ccb0d9f2d710334ba733a7a52b`;
optimizer SHA256 is
`302c30bb1baaab465e3c95da922a6be1f614f9c73ab5609f9d38f54dd59b1790`.

## Calibration and evaluation

Eight general-rated training images from distinct artist groups are directly
resized to1024 with Lanczos through the real image-encoding path. None requires
upscaling. Two separately selected general images are reserved for evaluation.
VAE reconstruction references use the exact stored posterior samples. Stored
clean fixtures are canonical BF16; evaluation and calibration arithmetic are
FP32 with TF32 disabled and SDPA attention.

The initial input/global projections fit the old embeddings on six sigmas per
training image: .0625, .125, .25, .5, .8 and1. Output IO fits the old complete
prediction on those states, with both caption and null conditioning. These
temporary teacher outputs are offline initializer targets. They are not model
inputs, checkpoint runtime tensors or dependencies of subsequent training.
Each runtime forward receives only current noisy state, sigma and text.

Fixed-noise velocity MSE averages two independent noises per held-out image and
sigma. This single forward contains teacher signal through the usual noisy
training state; it is distinct from pure T2I. Pure T2I starts from noise only,
Euler40/shift3: portrait seed611809507/CFG3.5, landscape seed918273645/CFG3.5
and the second held-out caption seed611809507/CFG1. FP32 inference and
production-style BF16 model-input/timestep/autocast are separately generated.
Initial Gaussian noise, CFG and Euler integration state remain FP32 in both
arms, as in the actual sampler. Both use FP32 stored weights and frozen FP32
full-canvas VAE decode, with PNG output.

## Initial conversion results

Relative ridge .01 input/output fitting produces the following velocity MSE:

| Arm | Image | sigma .0625 | .25 | .5 | .95 |
|---|---|---:|---:|---:|---:|
| Source IO80 | A | .882108 | .371786 | .180424 | .314381 |
| Native IO64 | A | 1.091401 | .932161 | .853754 | 1.086813 |
| Source IO80 | B | .918114 | .452463 | .247117 | .385295 |
| Native IO64 | B | 1.091833 | .946428 | .877489 | 1.115257 |

All three pure generations collapse to colored noise in both inference dtypes.
This candidate therefore fails initial generation preservation.

A second initialization sweep floors input singular values at fractions
0/.1/.2/.4 of their maximum and fits output heads at relative ridge
1e-6/1e-4/1e-2. All12 candidates remain poor: mean held-out MSE .999392 to
1.076417. The best is the original no-floor/ridge.01 candidate. The original
native input's singular values span .037027 to1.580612; raising its weak
directions or reducing output regularization does not solve this failure.
Both native patch-IO matrices have rank256: the output head's smallest/largest
singular values are .167444/1.476160. These IO matrices have no fixed old16 rank
bottleneck. This does not establish that the nonlinear trunk retains every
input component or that its learned function is transferable by linear IO.

This result establishes a failure of this fitted bridge-removal initializer.
It does not establish that native64 or N1024 cannot learn the task, nor that
the old16 branch caused the original artifacts. R and the spatial/timestep
input transformations are part of the trained source function; removing them
requires relearning their contribution rather than an exact linear fold.

## Short training and production acceptance

The separate copied canary uses the actual Anima velocity training step,
FP32 master weights/BF16 compute, AdamW8bit and compatible saved moments.
Body LR is7.5e-7; native IO target LR is7.5e-6 with200-update warmup. New noise
is drawn each update and sigma visits eight stratified bins; image assignment
rotates independently of sigma bins. Per-parameter clipping is factor8/warmup200,
global clipping1. Only the eight calibration images train; held-out images do
not. This probe does not build the full production dataset's epoch plan.

The200-update production-LR arm completes without nonfinite loss or gradients.
Normal reload replays the converted FP32 portrait latent bit-for-bit before
training. Its held-out velocity MSE is:

| Image | sigma .0625 | .25 | .5 | .95 |
|---|---:|---:|---:|---:|
| A | 1.069052 | .913828 | .841637 | 1.060285 |
| B | 1.066996 | .931649 | .869721 | 1.099141 |

The mean changes from .999392 to .981539, still substantially worse than the
source's .468961. All three pure-T2I prompts remain colored noise under both
inference dtypes. Numerical stability and correct optimizer restoration do not
constitute generation acceptance. Peak allocated VRAM is25.190 GiB; the timed
training/evaluation section is194.125 seconds, excluding startup/final export.

A second copied arm completes1000 updates at body LR1e-5/IO LR1e-4, keeping the
inherited conditioner LR2e-7. It starts from the same converted checkpoint and
optimizer, not from the200-update arm. Every200 updates repeats fixed held-out
evaluation. Its final MSE is:

| Image | sigma .0625 | .25 | .5 | .95 |
|---|---:|---:|---:|---:|
| A | 1.172087 | 1.019741 | .931764 | 1.246205 |
| B | 1.202530 | 1.083686 | .992919 | 1.228825 |

Mean held-out MSE is1.109720. Calibration-image losses fall while held-out error
increases; this arm also produces colored noise in pure T2I. Short optimization
of ordinary velocity loss on this small subset does not restore the source
function. Saved200-update native input/output weight changes have Frobenius
norms .049525/.057187, and common block/final-modulation weights also change:
the new IO is actually updated rather than accidentally frozen or omitted.

A final copied initializer tests temporary source-prediction distillation.
This is explicitly different from normal clean-latent training. The old model
is frozen and receives exactly the student's captured current x_t/t and text.
Its complete velocity prediction is a loss target only. Neither a separate
clean latent nor old output enters the student forward, and the teacher is
deleted before pure generation/export. Runtime/save contains only native64, not a frozen old
network or analytic R shortcut. New noise is drawn each update; conditioning
is25% null,25% generic portrait/landscape and50% calibration caption. Held-out
images and their captions are excluded. This arm floors the existing input's
singular values at .2 of its maximum and uses body LR1e-4/IO LR1e-3, with the
same carried optimizer state, IO warmup and conditioner LR. It changes only
existing projection/DiT weights, adding no path or layer.

The1000-update distillation arm also completes but fails generation acceptance:

| Image | sigma .0625 | .25 | .5 | .95 |
|---|---:|---:|---:|---:|
| A | 1.449268 | 1.368072 | 1.266511 | 1.530099 |
| B | 1.426625 | 1.353221 | 1.219988 | 1.490021 |

All three pure-T2I prompts still produce colored noise in FP32 and BF16 model
inference. Six cached source predictions, covering three sigma values and both
caption/null conditions, replay bit-identically using the standalone teacher
loader; a different source function is not the explanation for this failure.
The timed section takes890.297 seconds and peak allocation is33.512 GiB.
These limits concern eight-image, bounded initialization trials; they do not
prove that longer continuation or a different initializer cannot work.

None of the plain-native candidates qualifies for production. Run184 remains
stopped at133852 and its source model, optimizer, training state and API settings
are unchanged. A numerically valid saved artifact is not an accepted migration.

## Distinguish channel selection from removing R

The earlier [target-channel control](ANIMA_TARGET_CHANNEL_IO_20261019.md)
preserved output by folding spatial bridge coefficients into native64 IO while
retaining trainable spatial halos and R. It was not a bridge/R-free preservation
result. The random-native64 control did remove those paths, but started from a
random image DiT and did not preserve the transferred initial image function.

The user's proposed contribution-based pruning is tested separately on the
frozen133852 source. Input processing, all28 blocks and the spatial output
bridge are unchanged. This deliberately optimistic output-only diagnostic is
not a physically64-channel native model. Every old16 output coordinate is
retained, plus the48 largest additional-channel contributions measured on the
48 calibration states. Each score is mean square of that channel's entire3x3
contribution to target velocity. This energy ranking excludes held-out images;
correlated terms and cancellations mean it is not optimal subset selection or
a causal importance decomposition. R is independently enabled or removed.

The decomposition closes against the unmodified source prediction with maximum
MSE4.35e-13, and unmodified held-out velocity errors replay the source values. At
sigma=.25, two held-out images and two noise seeds per image give:

| Readout intervention | Mean velocity MSE |
|---|---:|
| All80 output coordinates, R retained | .412124 |
| Old16 plus highest-contribution48, R retained | .545521 |
| All80 output coordinates, R removed | 1.775341 |
| Old16 plus highest-contribution48, R removed | 1.898159 |
| Old16 only, R retained | 1.174114 |
| Old16 only, R removed | 2.454048 |

Pruning the16 least energetic additional coordinates is a smaller intervention
than removing R in this measurement. However, the additional64 coordinates
are not negligible, and preserving high-contribution output coordinates does
not preserve the state-dependent R contribution. No channel is removed in the
all80/noR control, so its deterioration cannot be attributed to a64-coordinate
readout limit. The result does not prove that R is necessary in a newly trained
native model; it demonstrates dependency of this particular learned function.
All three pure-T2I prompts collapse to colored noise after R removal, even with
all80 output coordinates. Keeping old16 plus48 with R retains recognizable
faces/composition, with visible output changes. Keeping only old16 with R gives
coarse, blurred images. These are output ablations with original full input,
not final native64 migration candidates.

Keeping the folded spatial coefficients and R is a valid preservation-oriented
64-channel migration. Removing them is not a requirement for having64 native
output coordinates or for avoiding teacher leakage. The encouraging3000-update
random-native experiment has neither correction; the preserved folded64 control
has both, but its1000-update detail test did not improve the clothing artifact.
Those two results must not be combined into a claim that the same corrected
64-channel configuration both preserved output and demonstrated improved detail.
Their optimization, training duration and initialization also differ; neither
comparison proves that R causes the artifact or must be removed for learning.

## Reproduction and data custody

`examples/anima_direct_native_migration.py` creates a separate opt-in checkpoint,
`anima_direct_native_refit.py` sweeps native linear IO, and
`anima_direct_native_canary.py` verifies normal reload, actual named optimizer
restore and short training. `anima_direct_native_report.py` makes matrices
explicitly labeling architecture, codec, latent geometry, N/D, precision,
conditioning, seed and whether execution is single-forward or pure T2I.
`anima_channel_selection_probe.py` separates output pruning from R removal.

Verification covers25 new CPU cases and151 existing regression cases, including
real safetensors load, codec normalization, optimizer restore, training-path
teacher independence and actual txt2img/img2img/inpaint partition execution.
Backend syntax checks and real imports pass with CUDA initialization stubbed.
There is no API/default/frontend source change in this migration.

Teacher images, VAE reconstructions, reproductions, crops, matrices, decodable
latents and model/optimizer artifacts stay in ignored output directories or
private temporary storage. This audit contains methods, hashes and aggregate
numbers only; none of those teacher-derived payloads belongs in Git.
