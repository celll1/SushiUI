# Random native-channel Anima: one-image capacity control

2026-10-19. A 3000-update scratch control learns recognizable clothing ornament
from pure noise at legacy 1/4N, but does not reach exact one-image memorization.
It asks whether an Anima image DiT can learn a single Qwen2.1 latent without
inheriting the original image network or its VAE-swap bridge. It is separate
from the function-preserving
[IO80-to-64 control](ANIMA_TARGET_CHANNEL_IO_20261019.md).

## Question and interpretation

Successful memorization would demonstrate that this native64, legacy-1/4N
configuration can represent the tested detail. It would weaken a claim that
N1024 or the target codec inherently prevents that detail. It would not uniquely
identify the old16 branch as the cause of the production artifact: initialization,
bridge coefficients, learning rate and optimizer state also differ.

A bounded unsuccessful scratch run would not establish an architectural
impossibility. Optimization, initialization and iteration budget remain possible
explanations. A random original-Anima positive control would be needed before
attributing such a negative result specifically to the swapped geometry.

## Controlled geometry and initialization

The image network is a fresh Anima constructor with native `init_weights`,
seed373912. It has flat ssDiT28, patch2, N1024 and D2048 at 1024x1024. Qwen2.1
VAE uses 64 channels and 16x W/H compression; the normalized diffusion state is
`[1,64,1,64,64]`. This is legacy 1/4N, not source-N preservation.

Input and output are directly 64 channels. There is no old16 activation or
output branch, calibrated spatial bridge, noise correction R, latent refiner,
U-Net, SDXL-like module, token lifting or global adapter. Image-DiT parameter
objects are disjoint from the source model. Qwen TE and the inherited Anima
text conditioner are retained and frozen; neither supplies teacher-image features.
The trainable image network has 1,957,191,680 parameters.

Each patch contains four target latent cells, or 256 image values. The input
projection maps these plus four padding-mask values to D2048; the output head
maps D2048 directly to 256 values. There is no obligatory 16-channel bottleneck
between hidden features and the target. These dimensions allow a full-rank
local readout; they do not guarantee that optimization learns the required map.

Only the text conditioner and frozen codecs are taken from the pinned source
artifact, SHA256
`e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca`.
This is the separate 129000-step artifact, not production184's stopped
133852-step checkpoint. Sampling explicitly pins native scale16/channels64;
it does not install a computational bridge to obtain this geometry.

## Data, optimization and evaluation

One general-rated teacher is processed through the real `BaseTrainer.encode_image`
path: one direct Lanczos resize from 3774x3777 to 1024x1024, with exact pre-VAE
pixel equality. A fixed posterior sample, caption contexts and evaluation noises
are bit-identical to the prior old80 control. The stored clean target and fresh
training-noise draws use canonical BF16 values expanded to FP32; evaluation
noises are FP32. Frozen TE encoding uses BF16, as in the historical control,
with the stored context cast to the image compute dtype. These deliberate
fixture choices do not imply BF16 image-model arithmetic.

Image weights, training forward/backward, evaluation, latent/time boundaries,
Euler integration and whole-canvas VAE decoding use FP32. TF32 is off; attention
uses SDPA. Fresh AdamW has FP32 moments, betas .9/.99, epsilon1e-8 and weight
decay .01. All three image-parameter groups use LR1e-4 with 200-update linear
warmup. Per-parameter clipping uses factor8/warmup200 and global clipping uses1.
All trainable image parameters have finite gradient tensors on the first
backward; the text conditioner is excluded from this denominator and optimizer
groups.

The loss is the existing `anima_ops.train_step` velocity MSE with no auxiliary
or reconstruction loss. Sigma spans [0,1] in sequential eight-bin stratification;
fresh training noise uses seed817263. CFG dropout is off for this fixed-caption
memorization control. The first 1000 noise draws have SHA256
`744ec164ad6446d66ad36b2c1433df9a24af3055ffbddd9df3676eb35c33d01c`,
matching the historical control.

Fixed-noise denoising averages four noises at each of six sigmas. These are
single forwards from `(1-sigma)*teacher_latent + sigma*noise`, not pure T2I.
Separately, pure T2I starts only from noise, Euler40/shift3, seeds611809507 and
918273645. CFG1 is the acceptance condition. CFG3.5 is a diagnostic because
the empty-caption branch is never trained in this scratch test. PNG output and
frozen FP32 whole-canvas VAE decoding are used throughout.

Private matrices show teacher, frozen VAE reconstruction, historical old80
+1000, scratch update0 and scratch current update. All include architecture,
VAE, latent geometry, N/D, precision, optimizer, LR, seed/CFG and whether the
path is single-forward or pure T2I. The historical reference uses a different
LR and AdamW8bit; it is explicitly not a matched initialization/LR control.

## Results

The experiment completes 3000 updates. Fixed-noise velocity MSE:

| Updates | sigma .0625 | .125 | .25 | .5 | .75 | .95 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 4.054137 | 4.045000 | 4.020357 | 3.966734 | 3.981889 | 4.034145 |
| 100 | 1.286546 | 1.264691 | 1.221900 | 1.160163 | 1.361113 | 2.022026 |
| 300 | 1.160938 | 1.083344 | .908918 | .605457 | .697206 | 1.032466 |
| 600 | 1.188961 | 1.054188 | .782878 | .443663 | .355548 | .319709 |
| 1000 | .919169 | .646854 | .344636 | .203515 | .156835 | .126004 |
| 2000 | .611724 | .299491 | .142538 | .060241 | .035701 | .029938 |
| 3000 | .463171 | .204872 | .079800 | .036688 | .023934 | .020027 |

Pure T2I metrics below compare decoded RGB against the frozen VAE reconstruction
of the actual stored training target. Clothing ROI is `(175,470,335,630)`;
face ROI is `(270,105,430,265)`. SSIM and PSNR measure pixel agreement and can
penalize geometric shifts; they are not standalone measures of block severity.

| Updates | CFG1 seed | Full SSIM | Clothing SSIM | Face SSIM | Clothing PSNR dB |
|---|---:|---:|---:|---:|---:|
| 1000 | 611809507 | .649727 | .431099 | .374453 | 18.493 |
| 1000 | 918273645 | .651967 | .471984 | .379519 | 19.789 |
| 2000 | 611809507 | .894051 | .852523 | .793762 | 27.551 |
| 2000 | 918273645 | .893344 | .848173 | .789905 | 27.523 |
| 3000 | 611809507 | .887935 | .858180 | .786446 | 27.967 |
| 3000 | 918273645 | .889444 | .856318 | .780507 | 27.689 |

At update300, pure T2I is colored texture; by600, the two silhouettes emerge.
At1000, composition is recognizable but clothing is heavily corrupted. At2000,
pure T2I from both seeds reproduces the silhouette, hem boundaries and winding
ornament lines. Fine lines remain rough and displaced. The sigma=.25 single
forward has clothing SSIM .904245 at2000; it must not be confused with the
pure-T2I scores above. At3000, single-forward clothing SSIM improves to .940013
and velocity MSE falls at every tested sigma. Pure-T2I clothing improves only
slightly; full/face SSIM becomes slightly worse than2000. Fine ornament lines
are identifiable, but rough lines, small geometric shifts and residual artifacts
remain. The result is partial memorization, not a demonstrated artifact-free fit.

The historical old80+1000 pure-T2I clothing SSIM is .612357/.581036 for the two
seeds. Its poorer detail is a useful visual reference, not evidence isolating
old16: optimization and initialization differ as stated above.

Peak allocated VRAM is 35.682 GiB. Timed training/evaluation sections take
4185.172 seconds; this does not include all startup and final export work and
is not a production iteration benchmark.

A short inference-only control reloads the final model and compares Euler40
with Euler160 at the same two CFG1 seeds, shift3 and FP32 boundaries. Both
40-step latent replays are bit-identical to the main experiment. Increasing
steps does not remove the remaining detail error:

| CFG1 seed | Euler40 full SSIM | Euler160 full SSIM | Euler40 clothing SSIM | Euler160 clothing SSIM |
|---|---:|---:|---:|---:|
| 611809507 | .887935 | .879850 | .858180 | .847363 |
| 918273645 | .889444 | .881396 | .856318 | .845052 |

This does not exhaust sampler choices, but weakens a simple insufficient-step
explanation for this control's residual artifact.

## What follows from the result

The tested native64 Anima/Qwen2.1 combination can learn coherent fine ornament
without source-N preservation or an old16 output branch. A hard claim that
1/4N cannot represent this pattern is weakened. The earlier transferred model's
initial function, calibrated bridge/noise correction and optimization remain
plausible causes of its worse artifact.

Conversely, block-like corruption also appears in the bridge-free scratch model
at1000 updates. Its appearance alone is therefore not evidence that an old16
branch is required to produce that symptom. Both the residual error and its
subsequent improvement must be considered.

Neither exclusive old16 causality nor generalization to other images is
established. A matched LR/AdamW32bit comparison against old80 and folded64 would
be needed to separate initialization/bridge effects from optimization. Remaining
scratch artifacts do not establish an architectural impossibility: the learning
curve still improves, and this bounded run has not reached a zero-error fit.

## Safety and reproducibility

The opt-in entry point is `examples/anima_one_image_overfit_probe.py` with
`--model-profile native_random`; initialization and reporting are separated into
`examples/anima_random_native_control.py` and `examples/anima_random_native_report.py`.
The probe initializes only one teacher, without reconstructing production
dataset/batch plans. Cooperative pause requests preserve model, optimizer,
sigma/noise generators, Torch/CUDA RNG, scaler and clipping state at a completed
update boundary. Atomic manifests identify private snapshots every1000 updates.

An initial harness attempt stopped before the first optimizer update: gradient
coverage incorrectly included the deliberately frozen text conditioner. The
denominator was corrected to trainable parameters and the experiment restarted
with the same seeds. This was a harness assertion, not numerical divergence.

Production184 remains stopped. Experimental weights are never installed into
its run. Teacher pixels, reconstructions, crops, grids, decodable latents and
weights remain private and ignored; this tracked audit contains only conditions
and numerical findings.

All three private snapshots pass full model/state SHA256 verification. Their
optimizer moments are actually FP32, and the final snapshot model is bit-identical
to the final overlay. Source and production184 model/optimizer/state hashes and
production parameters are unchanged. The frozen conditioner is bit-identical
before/after, and VAE reconstruction differs by zero RGB values. The restarted
harness's initial predictions/generations also match the pre-update pilot exactly.

After GPU controls finish, the backend is restarted through its API. Health,
the restored previous model/profile, inactive training and production184's
stopped133852 status are verified. Runtime defaults and OpenAPI expose
`vae_swap_channel_policy` as `auto|target|legacy`, default `auto`. The production
parameter view gains only that materialized default; existing values are unchanged.
