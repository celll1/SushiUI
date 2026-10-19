# Native clean-prediction Anima migration

2026-10-19. The supported saved legacy80-to-native64 migration defaults to a
clean prediction head without output R. The requested source is run184's
133852 checkpoint, SHA256
`ea268d004cfcf2afb475d70e1a77bcd5ab3825ccb0d9f2d710334ba733a7a52b`.
This implements the clean-head prototype from the
[R-removal audit](ANIMA_OUTPUT_R_ANNEAL_20261019.md), whose moderate softening
the owner accepts for continuation. Existing saved velocity artifacts retain
their declared behavior; this is an explicit migration, not an implicit load
conversion or a new result for original16-to64 initialization.

## Saved model and objective

`component.vae.alignment` declares `output_prediction: sample_v1` and
`output_noise_disabled: true`. Its constructor allocates no output R parameter,
and the normal loader rejects stray R weights. The native central output head
and an additional sigma-weighted linear head initially implement
`q(h,sigma) = W0 h + sigma W1 h`. All64 output coordinates are target-codec
coordinates. Output spatial heads and bias initialize to zero and remain
trainable. Input spatial coefficients, bias and Gaussian noisy-state alignment
are folded and retained. No separate old16 activation/output branch, source
model, or clean teacher-image input exists in the resulting network.

The fit uses features `[h, sigma*h]`, ridge.01 and FP64 normal equations on
noisy states/text. Its offline targets are `x_t - sigma*v_source(x_t,text,sigma)`.
The source prediction is only an initialization target, never a runtime input.
A cached fit must identify the exact source SHA and the sample prediction mode.

For normal generation the model returns physical velocity
`v = (x_t-q)/sigma`, evaluated in FP32 at positive sigma. This is the usual clean
prediction conversion, not a restored calibrated R operator. Training requests
raw q through an explicit per-call argument and minimizes native target
`MSE(q,x_clean)` directly, including sigma0. It does not divide the training
error by sigma and therefore introduces no unintended `1/sigma^2` weighting.
The old model's velocity MSE and new model's clean MSE have different units and
must not be compared as a loss improvement.

Full-canvas and partition training use the same prediction contract. Guidance
targets are formed in the regressed coordinates. Crop/reconstruction losses
receive the raw clean prediction; debug velocity is derived separately. At
exact sigma0 this diagnostic velocity is recorded as zero because it is
undefined, while q still receives ordinary training gradients. Inference
rejects zero/nonfinite sigma rather than hiding it behind a denominator floor.
All outputs and targets retain the replacement VAE's native channel/grid format.

The current migration accepts flat Anima image patch2 without a refiner or
saved U-Net topology. Common runtime heads also honor native parent/spatial
readout hooks; this is not acceptance evidence for an untested new topology.
At1024x1024 the production geometry remains flat ssDiT28, N1024/D2048,
Qwen2.1 VAE64ch with W/H compression16 and state `[B,64,1,64,64]`.
There is no U-Net, SDXL-like module, refiner, or N-preserving lift.

## Parameters and continuation

The image DiT and text conditioner remain unchanged at conversion. Native IO,
spatial coefficients and global input projections are reparameterized; their
incompatible optimizer moments are reset. Named moments of common tensors are
retained and checked for exact equality through the real trainer restore.
The new time head joins the native IO LR group. Source model, optimizer and
data cursor remain separately recoverable.

`examples/anima_native_clean_migration.py` is the default clean migration entry
point. It writes a separate normal checkpoint/optimizer/state family, verifies
its loader/generation and runs a short ordinary training canary using eight
calibration images and two held-out images. It never starts production or
rebuilds the full production dataset plan. Its source fit is independent of the
canary's fresh-noise training. Canary updates do not advance the production
data cursor; the continuation artifact is the pre-canary conversion at133852.

The original run's FP32 weights/BF16 training, AdamW8bit, LR7.5e-7, IO factor10,
adapter LR2e-7, clipping and dataset settings are retained. The saved head
declaration selects the new objective automatically for both training and
training samples; no transient monkey patch or manually toggled sampler is
required.

## Verification and deployment record

The new14 CPU cases verify prototype algebra in FP32/BF16, exact saved tensor
restoration, strict R rejection, clean MSE at sigma0, actual gradients with
checkpointing, fixed-x_t teacher independence, partitioned loss/debug output
and actual partitioned generation with the native codec scale. A different-codec
reswap refuses before mutation because it needs a new clean-head calibration.
The combined regression passes243 tests; the final focused14-case run additionally
covers that reswap guard. Backend syntax checks and real imports pass with
CUDA initialization stubbed. The CPU tensor reader is exact; small FP32
arithmetic differences after reconstruction are bounded separately.

There is no API field/default or frontend source change. Source review confirms
that the checkpoint's component declaration, rather than a UI-only sampling
flag, owns prediction behavior. Historical plain-velocity migration/annealing
helpers remain explicit experimental controls and are not the continuation
method selected here.

GPU conversion, saved-generation replay, short training and production resume
are pending. Automatic permission review timed out before the first GPU launch,
and the system-permitted single retry also timed out. Explicit user guidance
for another attempt has been requested. Neither command ran. No production
file has been replaced and no quality claim follows from CPU verification alone.

All teacher images, reconstructions, generated reproductions, matrices,
decodable latents, fits and model/optimizer payloads stay private and ignored.
Only methods, source code, hashes and aggregate measurements belong in Git.
