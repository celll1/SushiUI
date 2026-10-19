# Native clean-prediction Anima migration

Run184's deployment below is historical. On2026-10-20 the owner selected the
pre-clean velocity133852 backup with N-preserved6F16C6F +SDXL-like execution;
see [the rollback audit](ANIMA_VELOCITY_PARENT_ROLLBACK_20261020.md). The clean
artifacts retain their declared behavior, but are no longer that run's selected
continuation. Prototype/save parity below is not old-velocity-to-clean equality.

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

The owner explicitly approved another attempt after two automatic permission
review timeouts. That GPU execution completed successfully, with exit code 0:

- Six cached FP32 source predictions replay bit-identically from the copied
  133852 checkpoint.
- Pure T2I portrait, landscape and held-out two-character generations match the
  approved clean-head prototype exactly in latent space in both FP32 and BF16
  compute: all six latent MSEs are 0. Euler 40, shift 3, 1024-square native states;
  seeds 611809507/918273645, CFG 3.5 for portrait/landscape and 1 for the pair.
  Initial noise, CFG arithmetic, integration and full-canvas VAE decode are FP32.
- Saving and normally reloading the converted artifact produces identical
  portrait latents, MSE 0. Output R is physically absent after reload.
- The actual named optimizer restore retains 683 common tensor states with
  4,198,197,440 tensor elements bit-identical; 16 current parameters start fresh.
- One hundred ordinary FP32-weight/BF16-compute AdamW8bit updates complete with
  finite loss and gradients, including sigma 0 and 1e-5. Clean MSE spans
  .0381821--.638811. Peak allocated GPU memory is 25.111 GiB for this small check;
  this is not a production batch 4 memory measurement.

The independent held-out check uses two images, two fixed noise seeds and
sigma .0625/.25/.5/.95. Average clean-space MSE is derived from physical velocity
MSE by multiplying by sigma squared:

| Sigma | Initial conversion | After 100 canary updates |
|---|---:|---:|
| .0625 | .0404252 | .0483937 |
| .25 | .0460394 | .0504018 |
| .5 | .0634737 | .0687917 |
| .95 | .3178652 | .3199286 |

The short canary demonstrates operation and retained recognizable generation,
not a held-out quality improvement. Color/detail drift remains visible after
the canary. The production candidate is the initial approved conversion,
without any canary update or advance of the original dataset cursor. Moderate
softening relative to the source80 remains an accepted migration tradeoff.

The pre-canary artifact SHA256 is
`c35c5f066b5f811f9bd7e791e7afe04db261a229f3fc5a3010e967cfa8e04511`;
filtered optimizer SHA256 is
`670ae99626a8018bfeb676d337fcaac6e5c4b01f5caf3f7af5620d826b2067a2`.
The state file remains byte-identical to the source, SHA256
`bffa43d216250dae42f5db237751c8f362450ebd68446c094d845fdb032729ee`.

Startup logging now distinguishes input-only noise alignment with output R
disabled and reports the saved clean-MSE objective explicitly. This is a
logging-only correction; syntax and real trainer import pass without CUDA
initialization. The already-started child may contain the earlier generic
input/output message; that text does not override its saved head declaration.

The production checkpoint, optimizer and state were backed up under the run's
`backup/pre_native_clean_133852_20261019/` directory and verified against their
original SHA256 values before replacement. All three installed files were also
verified against the migration receipt. The backend was restarted through
`POST /api/v1/system/restart-backend`; no model was auto-loaded at startup.
`POST /api/v1/training/runs/184/start` accepted continuation from 133852 at
05:24 UTC on 2026-10-19. Run parameters are unchanged. Production restored
epoch 0 / batch 45960 / step 133852 and 683 named optimizer states, with 16
fresh parameters. Only the three groups containing fresh moments received the
configured 200-update warmup; common body and conditioner rates retained their
schedule position. The API subsequently confirms running step 134134, finite
clean loss .0957758 and body LR 7.5e-7. This exceeds the fresh-group warmup.
The resumed production model is the pre-canary candidate, not the 100-update
validation model. Subsequent generalization work does not stop this child.

Startup reports the existing total-step remapping warnings while it calculates
plans using a newly drawn seed and then restores the checkpoint seed. The final
total is 3,886,887 versus the previous 3,886,888; the configured constant LR
remains continuous. These planning warnings do not indicate a model-load or
optimizer-restore failure.

All teacher images, reconstructions, generated reproductions, matrices,
decodable latents, fits and model/optimizer payloads stay private and ignored.
Only methods, source code, hashes and aggregate measurements belong in Git.
