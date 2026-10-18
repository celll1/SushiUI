# Anima native target-channel IO: preservation and learning control

2026-10-19. Native target-channel initialization is implemented for fresh paired
Anima swaps. The old image-channel activation and separately parameterized old
output branch are removed. Initial output is preserved in FP32, but a matched
1000-update learning control does **not** resolve the clothing artifact. This
change must not be described as a demonstrated image-quality fix.

The enduring contract is
[VAE_SWAP_TARGET_CHANNEL_IO.md](../decisions/VAE_SWAP_TARGET_CHANNEL_IO.md).
Run184 remains stopped at 133852; its parameters, saved model, optimizer and
training state are unchanged. The GPU controls use a separate 129000-step copy.

## Geometry and source

Both arms use Anima flat ssDiT28, patch2, N1024 and D2048 at 1024x1024. This is
the legacy 1/4N grid, not source-N preservation. The codec is Qwen2.1 VAE64ch,
W/H compression16x, normalized native diffusion state `[1,64,1,64,64]`.
U-Net, SDXL-like and latent refiner are off. A saved global adapter is retained
and converted, but whole-canvas evaluation does not invoke it.

The source artifact SHA256 is
`e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca`.
Its model IO is 80 channels: old16 plus target64. The separate converted artifact
has native IO64 and spatial halo coefficients; its SHA256 is
`1fceb4d55da76cb03dcad9e23aac8a1c8a22b9cd68ab39f4b22a85fdf0e63c30`.
Source files are verified unchanged after execution.

The image DiT and codec boundary contain 2,092,403,728 parameters before conversion
and 2,100,857,984 afterward, an increase of 8,454,256, about 0.404%. Spatial
composition removes a low-rank factorization and therefore needs more IO
coefficients despite reducing channel coordinates. It does not increase N/D or
the number of Transformer blocks. These counts exclude the frozen VAE/TE.

## Initial function preservation

`examples/anima_target_channel_probe.py` compares the same source before and
after folding, with no learning between them. It independently saves predicted
velocities and pure T2I latents. Euler40, shift3, SDPA and TF32 off are fixed.
Generations use seeds 611809507/918273645 at CFG1 and 611809507 at CFG3.5.
State, time, CFG, Euler integration and whole-canvas VAE decoding use FP32.

| Compute | Single-forward prediction difference MSE, sigma=.25 | T2I latent MSE range | T2I RGB SSIM range |
|---|---:|---:|---:|
| FP32 | 2.852e-12 | 1.23e-12–7.40e-12 | .999999627–.999999865 |
| BF16 autocast, FP32 stored weights | .00020238 | .00018556–.00059439 | .99397476–.99831913 |

FP32 RGB differs by at most 1/255 across all three generated images. BF16 is
close in aggregate but is not pixel-exact: maximum local RGB difference reaches
255/255 in one image. Reordering products changes reduced-precision rounding;
FP32 equivalence must not be presented as BF16 bit identity.

The final replay uses FP32 noise-correction coefficients and residual
accumulation, with the input correction cast to the actual embedding dtype.
An earlier BF16 preview ran before these precision guards were added. Both
measurements are retained privately; the table above uses the final code.
The initial converted checkpoint's coefficient tensors remain bit-identical.

## Matched one-image learning control

Both arms start from the same 129000-step parent and train for 1000 new updates.
One general-rated teacher, the encoded target, caption contexts and four
evaluation noises are bit-identical. The teacher passes through the existing
preprocessing/encode path: one direct Lanczos resize to 1024x1024, no small-image
upscale, exact pre-VAE pixel equality. The stored clean/noise fixtures are the
same BF16 values expanded to FP32. No teacher image/latent is a pure T2I input.

Training uses FP32 weights and compute, fresh AdamW8bit moments, uniform
eight-bin sigma stratification, warmup200, per-parameter clip8 and global clip1.
The 1000-noise-stream SHA256 is
`744ec164ad6446d66ad36b2c1433df9a24af3055ffbddd9df3676eb35c33d01c`
in both arms. Sigma sequence, LR multiplier sequence and clipping configuration
are identical. CFG dropout and auxiliary/reconstruction losses are off.

Body LR is 7.5e-7 and text adapter LR 2e-7. IO factor10 applies only to fresh
coordinates in the old80 layout, but to the whole central IO and spatial halo
in the native64 layout. Bias/noise correction LR is 7.5e-7. Thus this is a
combined factorization/optimization control, not a single-variable causal test.

The final evaluation uses the same saved weights with fully FP32 inference,
including state/time boundaries. Values below average four fixed noises from
`x_t=(1-sigma)x_clean+sigma*noise`; they are single-forwards, not T2I scores.

| sigma | old80 velocity MSE | native64 velocity MSE | Change |
|---|---:|---:|---:|
| .0625 | .877752 | .917217 | +4.50% |
| .125 | .654469 | .708952 | +8.32% |
| .25 | .330924 | .372697 | +12.62% |
| .5 | .109311 | .110061 | +0.69% |
| .75 | .048920 | .041612 | -14.94% |
| .95 | .073645 | .056437 | -23.37% |

Pure T2I matrices independently use Euler40/shift3, the same three seed/CFG
conditions and PNG output, with frozen FP32 full-canvas VAE decoding. Both
models retain irregular block-like clothing detail. The target VAE
reconstruction preserves the corresponding fine pattern. The new parameter
space improves high-noise error here but does not improve clean-side error or
meet the fine-detail acceptance condition.

All 64 central output-channel row groups update: per-channel update norm ranges
from .01944 to .03305. The central head's total update norm is .21193 and the
eight spatial heads' combined update norm is .65484. The trainable R tensor's
norm changes by .01604 from initial norm 13.67079. Therefore the new coordinates
are not unused, but inherited large noise-correction coefficients remain close
to initialization. Parameter use is not evidence of correct detail learning.

Peak allocated VRAM is 19.584 GiB for old80 and 19.663 GiB for native64 under
this probe. This is allocator peak with the fixed probe configuration, not a
production batch-size or iteration-speed benchmark.

## Integration and verification

The common coefficient module and Anima execution port are separate. Fresh
Anima auto/target uses native target channels; explicit legacy remains available.
Saved layouts restore without implicit conversion. Other architectures retain
their established auto path and reject explicit target until ported.

The initial numerical tests cover channel expansion, contraction and equality,
zero-padded spatial boundaries, Gaussian corrections, actual gradients, paired
dataset calibration, optimizer parameter identity, real codec encode/decode,
combined/sharded saves and real readers. Parent lifting and U-Net preservation
are tested alongside a converted nonzero global adapter. Common-parent spatial
heads share the central head's fine features and phase readout, including a
non-2x ratio. Saved common-parent conversion is rejected before mutation rather
than retaining incompatible source-coordinate fine-input weights.
Fresh target IO already allocated on a common parent grid is calibrated in place;
an actual dataset/optimizer/EMA test covers a 4x hidden-grid lift as well as legacy
initialization. This case is distinct from converting saved legacy parent weights.

Production training-path tests hold x_t/text fixed while changing clean/noise
decomposition, across FP32/BF16, checkpointing, flat, N-preserved, U-Net,
SDXL-like and common-parent layouts. Predictions remain identical while target
loss changes. Partition input/output estimates equal full-canvas estimate crops.

The combined regression run passes 350 tests. Additional calibration checks
cover fresh EMA shadows: calibrated IO and bridge values replace the pre-fit
shadow values without replacing optimizer parameter identities. A started EMA
cannot silently receive fresh codec calibration. Backend syntax checks and real
imports pass with CUDA initialization stubbed.

Frontend static review covers request types, default loading, saved parameter
whitelist and YAML round-trip. Switching away from Anima leaves an incompatible
explicit target choice visible with guidance to select auto/legacy. The isolated
type-check passes with zero diagnostics and the isolated production build exits
0. No serving frontend build directory is replaced.

Completed private snapshots include model, optimizer, exact sigma/noise generator
states, Torch/CUDA RNG, scaler and clip history. The final snapshot and overlay
model tensors are bit-identical; the VAE before/after reconstruction has maximum
RGB difference zero. Production184 model, optimizer, state and parameters are
hash-verified unchanged. No teacher pixels, reconstructions, crops, grids,
decodable latents or weights are included in Git.

## Interpretation

The former old16 route can provide an initial coarse image together with the
full target-state noise correction; it is not literally a standalone 16-channel
generator. Its extra64 route is used after learning: the earlier frozen ablation
in the [bridge audit](ANIMA_BRIDGE_GAIN_CONTROL_20261018.md) raises sigma=.25 MSE
from .3309 to 1.2172 when that contribution is removed.

The new implementation goes beyond changing 16+64 into 16+48. It eliminates the
independent old-channel coordinates and trains the full target-channel readout.
It still inherits the same initial function, large coefficients and trunk
Jacobian. The negative fine-detail result is consistent with the user's concern
that a channel-count change alone does not solve the optimization problem.
It does not prove that the legacy old16 route is the cause or that the N/D
capacity is insufficient. A separate randomly initialized image-DiT/native64
control removes the transferred image function and captured corrections; its
results must be reported separately from this completed control.
