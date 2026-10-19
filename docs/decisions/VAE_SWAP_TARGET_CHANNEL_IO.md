# Native target-channel VAE-swap initialization

Implemented 2026-10-19. The shared coefficient module is architecture neutral;
the execution ports support Anima image patch2 and MOSS channel-outer packed image patch2. It supports increasing,
decreasing and equal codec channel counts. Explicit use on other architectures
is rejected before loading, rather than silently running an unimplemented port.

## Contract

The replacement codec owns the diffusion state's channels and W/H compression.
For Anima with a 64-channel replacement codec, both native patch projections use
64 latent channels. The padding mask remains one separate input channel. The
Transformer blocks still operate on their original hidden width D; latent
channels are not persistent subdivisions of that hidden representation.

The previous expanded interface had `old_channels + new_channels` coordinates
when full passthrough was selected. Its pretrained output and learned target
output were mixed by a spatial output bridge. This is not teacher leakage,
but it leaves a separately parameterized pretrained output route. Merely
replacing the additional 64 coordinates with 48 complementary coordinates
would retain that factorization and does not guarantee improved optimization.

The new initialization composes the calibrated maps with the patch projections.
No old-channel activation or independent old-channel output branch remains.
Every output row is a freely trainable target-channel coefficient. Initialization
preserves the existing function in real arithmetic; it does not guarantee that
the function already contains accurate fine detail.

## Spatial composition

Write the previous input as

`u = A * x_t + (1-sigma) a + sigma DeltaA * estimate(x_t,sigma)`

and the previous output as

`v_hat = B * unpatch(L h) - b + R * estimate(x_t,sigma)`.

Here A and B are calibrated 3x3 cross-correlations, E is the native input patch
projection, L is the output projection, and h is the normalized, modulated
feature entering the output linear layer. R initially equals the captured
Gaussian correction `I - B_captured * W_white`. The estimate is the calibrated
Wiener estimate of exposure noise from the current state, never the exposure
noise supplied to the training objective.

`E(A*x)` spans a `(patch+2)` kernel at patch stride. Its central patch becomes
the ordinary native target-channel projection; a spatial halo represents the
remaining coefficients. The input mean and noise corrections are folded by
the same composition. The padding-mask projection is copied unchanged.

`B*unpatch(Lh)` requires nine phase-aware target-channel heads: the central
head stays in the native final linear layer, while eight off-center heads are
unpatched, shifted with the original zero-padding convention, and summed.
This preserves boundary pixels and neighboring patch phases. These are spatial
coefficients of a target-channel readout, not additional latent coordinates or
additional Transformer tokens.

The folded spatial coefficients, input/output biases and R coefficients are
trainable. The calibrated noise prior remains fixed. This removes both the
old-channel output factorization and the frozen R constraint. At initialization
the input/output function and its Jacobian with respect to unchanged trunk
parameters remain equivalent; the parameter-gradient geometry and available
readout updates change. This distinction prevents attributing a learning
improvement to a nonexistent initial change in the trunk Jacobian.

## Precision and state

Noise-correction coefficients retain FP32 storage across module dtype moves.
The output correction convolution and accumulation use FP32. With FP32 master
weights, prediction remains FP32 even under BF16 autocast. Input correction is
cast to the patch embedding dtype before addition, preserving the block compute
dtype. Reduced-precision arithmetic may differ after reordering multiplications;
FP32 parity and BF16 drift must be measured separately.

All parameters are allocated before optimizer construction. Paired calibration
fills them in place, preserving parameter identity and optimizer membership.
Fresh EMA shadows are synchronized to the calibrated IO/bridge coefficients;
calibration cannot silently overwrite an already started EMA history.
Temporary original IO weights and the source VAE are removed after calibration.
The declaration and coefficient tensors are saved together; a mismatched codec,
missing coefficients, nonfinite values or incomplete calibration is rejected.

`vae_swap_io_lr_factor` applies to the entire target input/output projection and
spatial halos. `vae_swap_bridge_lr_factor` applies to their bias/noise correction
parameters. Legacy full-passthrough runs retain their previous group semantics:
only the fresh IO coordinates receive the IO factor. Comparisons must disclose
this optimization difference.

## Token grid, U-Net and partitions

The channel policy is independent of `vae_swap_token_policy`. Parent-token
lifting can preserve source N/D while the diffusion state remains in the
replacement codec's native format; `target_native` keeps its smaller token
grid. Existing parent U-Net/SDXL-like topology is rebased against the new native
IO configuration. No refiner is required or implicitly attached.

Fresh common-parent topologies route every spatial head through the same
fine-feature expansion and phase readout as the central head. Conversion of a
saved common-parent IO is explicitly refused before mutation: its learned
source-coordinate fine-input weights require an additional spatial composition
port. Attach that topology after fresh target-channel initialization instead.
The established Anima 2x token-lift topology does not have this conversion limit.

Partitioned execution crops the full-canvas noise estimate for both local input
and output corrections, preserving the established estimated-noise contract.
The optional global adapter's key, value and query projections are composed
with the input map as well, including bias, noise and cross-patch halos. Its
version-2 declaration restores this format; ordinary native adapters remain
version 1. Local boundary behavior remains that of the corresponding legacy
partition, not a claim of equality between tiled and full-canvas attention.

## Selection and migration

`vae_swap_channel_policy` is `auto`, `target` or `legacy`, with its default owned
by `backend/api/param_defaults.py`. For a fresh paired Anima swap, auto and
target select this format. Other architectures keep their established auto
initialization until an execution port is implemented. Legacy zero initialization
is a separate choice and cannot be combined with explicit target mode.

Saved checkpoints restore their declared layout regardless of the setting.
Selecting target does not silently replace an existing 80-channel run. The
audit conversion helper is opt-in, writes a separate checkpoint, and preserves
shared DiT weights. Folding changes IO shapes and factorization; old IO optimizer
moments cannot be treated as moments of the new coefficients. The measured
one-image control deliberately starts fresh optimizer moments for both arms.

## Port requirements

An additional architecture port must specify patch/phase ordering, biases,
modulation features, padding and latent normalization. It must fold every
consumer of source coordinates, including global/reference inputs where
applicable, restore checkpoint declarations and optimizer membership, and test
real generation/training in supported dtypes. The common `TargetChannelIO`
module provides spatial kernels, corrections and restoration checks; it does
not imply that an arbitrary architecture can adopt Anima's execution hooks.

See the [implementation audit](../audits/ANIMA_TARGET_CHANNEL_IO_20261019.md)
for measured preservation and the learning control's limits.

## MOSS packed execution port

MOSS folds both patch projections in channel-outer 2x2 order. It retains native
input bias and modulated final-normalization features; output spatial heads use
the same parent fine-grid features and phase readout as the center head. The
shared normalized codec still owns W/H compression and external channel count.
Existing full-canvas summary key/value/query projections are also folded into
target-width centers, halos, bias and estimated-noise coefficients. Their saved
payloads declare the coefficient layout and remain source/codec-bound.

Fresh Full swaps preallocate all native IO, spatial and summary coefficients
before optimizer construction. Paired calibration fills existing Parameters;
source IO weights and summary modules are then released. Native IO/spatial
halos use the IO LR factor and correction coefficients use the bridge LR factor.
The new codec optimizer policy is bound on resume; historical MOSS optimizer
layouts that ignored these factors require a fresh run. Saved legacy model
weights still restore and generate in their declared layout.

See [MOSS acceptance](../audits/MOSS_IMAGE_TARGET_CHANNEL_IO_2026_10.md) for
numerical, actual-training and continuation scope. Official-weight GPU quality,
memory and throughput acceptance are pending.

## Optional exact-zero output R retirement

A calibrated Gaussian target-channel artifact may declare
`output_noise_disabled=true` after `remove_output_noise()` verifies its R is
exactly zero, frozen and has no pending gradient. Absence of the flag retains
R; any explicit value other than true is invalid. The declaration digest
changes and strict reload must find no R tensor. Input noise, its prior and
spatial halos remain; this is not plain bridge-free native IO.

MOSS's model-level offline helper also guards pending gradients, live swap
and adapters, invalidates cached codec identity, and rebinds an equipped
refiner without changing its parameter objects or values. Original resize
history stays intact; a same-width preserve event records the spec change.
Serialize updated metadata and reload before fresh training. Pre-edit
optimizer state is not migrated. See [MOSS CPU acceptance](../audits/MOSS_IMAGE_OUTPUT_R_RETIREMENT_2026_10.md);
nonzero-R annealing and official-weight quality remain unaccepted.
