# Native target-channel VAE-swap initialization

2026-10-21 update: fresh Anima auto/target swaps now additionally fit an R-free
clean head before training. Legacy channel creation is disabled; saved artifacts
retain their declaration. The folded velocity boundary described below remains
an offline initializer and historical compatibility path. See
[native U-Net and clean initialization](NATIVE_UNET_OUTPUT_INITIALIZATION.md).

Implemented 2026-10-19. Fresh paired swaps use the replacement codec's channel
count on every declared training codec port: 13 image architectures, LTX-2.3,
MiniMax-H3 and ACE-Step. Increasing, decreasing and equal channel counts are
supported. YuE2 planner training has no codec swap port; generation-only models
do not acquire a training port through this policy.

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

Anima's folded initialization composes calibrated maps with patch projections.
No old-channel activation or independent old-channel output branch remains.
Every output row is a freely trainable target-channel coefficient. Initialization
preserves the existing function in real arithmetic; it does not guarantee that
the function already contains accurate fine detail.

### Common native channel basis

Other architectures use `channel_io: native_channel_basis_v1`. Given calibrated
target-to-source A and source-to-target B, compute the polar factor M of A's
center matrix. M has shape `[C_before,C_after]`. Fold native input/output weights
as `E_native=E_source M` and `L_native=M.T L_source`, independently for every
patch phase and repeated latent input. Padding and coordinate columns remain
separate. Convolutional, packed linear and transposed temporal heads share
this coefficient implementation in `components/native_channel_basis.py`.

For increasing/equal channels, `M M.T=I`; let `P=M.T M`, `Q=I-P`. Allocate **only
C_after** latent coordinates, with trainable same-width spatial corrections
`A_native=M.T A + Q delta_center`, `B_native=B M + Q delta_center` and
`a_native=M.T a`. At initialization the native IO cancels Q, preserving the
calibrated input/body/readout function in real arithmetic, including padded
spatial edges. The output Q identity is essential: it supplies gradients to
new output directions on the first update. Omitting it traps two aligned
factors in the original readout subspace. Shared block Parameters retain their
identities; the operation allocates neither C_before+C_after activations nor
additional hidden width.

This preserves each architecture's existing prediction and noise definitions.
For Gaussian alignment the frozen noise snapshot uses `B M` without Q and a
native identity whitening map. In particular **this policy does not remove R**
on these ports. Anima's separately verified R-free clean head remains a saved,
explicit conversion described below; it is not silently applied to other
prediction conventions.

Decreasing channels projects the old subspace and is approximate. Pixel-to-latent
ports that change patch kernels/phases also approximate the spatial IO.
Chimera's source latent means are rotated into the new basis; its scalar moment
is retained. Nonlinear polar/preconditioned prediction contracts require their
own end-to-end quality check: linear projection parity alone is not a claim of
whole-sampler parity for those contracts. Video retains its native frame clock,
and ACE retains its original conditioning/RVQ codec while mapping reference
channels through the saved basis. ACE's uniform mask group is initialized by
summing old mask coefficients and distributing them over C_after channels.

Qwen/Ming global K/V/Q inputs and Ideogram's unconditional twin receive the same
basis. Existing saved common parent-token IO must be attached after fresh
initialization; attempting to initialize through it is rejected before IO
replacement. Fresh parent lifting/U-Net topology and its zero-initialized local
features can still be installed after allocation. Saved artifacts restore their
declared formats, including legacy layouts, without recalibration.

The [generalization audit](../audits/NATIVE_CHANNEL_GENERALIZATION_20261019.md)
records CPU, frontend and deferred GPU acceptance separately.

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
by `backend/api/param_defaults.py`. Fresh paired swaps select the architecture's
native target-channel format under auto or target. Legacy zero initialization
is a separate choice and cannot be combined with explicit target mode.

Saved checkpoints restore their declared layout regardless of the setting.
Selecting target does not silently replace an existing 80-channel run. The
audit conversion helper is opt-in, writes a separate checkpoint, and preserves
shared DiT weights. Folding changes IO shapes and factorization; old IO optimizer
moments cannot be treated as moments of the new coefficients. The measured
one-image control deliberately starts fresh optimizer moments for both arms.

### Plain native IO is a separate conversion

`anima/native_io_conversion.py` can instead remove the whole bridge, its spatial
halos and R, leaving only ordinary target-channel input/output patch projections.
Its `component.vae.native_io` metadata records codec identity, normalization and
physical W/H compression without introducing a computational adapter. The
normal loader and training resume restore this contract; a conflicting codec,
bridge declaration or bridge weights are rejected. Native64 means a 256-value
patch readout at patch2, not a 16-value output branch or a hidden-width change.

This conversion currently accepts flat Anima image patch2 with the estimated-noise
legacy bridge. It refuses saved token-grid lifts, U-Net topologies and refiners
before replacing IO. Central spatial composition is only an initialization seed.
Plain patch IO cannot algebraically reproduce the removed spatial and
state/timestep-dependent corrections, so exact initial preservation is not
claimed. The opt-in migration and canary examples measure this limitation before
any production promotion.

Common DiT/text parameters remain unchanged at conversion. Stable parameter-name
metadata carries their optimizer moments; reparameterized IO and global K/V/Q
moments start fresh. Old refiner moments are removed from the converted copy.
The entire native input/output projection receives the existing IO LR factor.
There is no bridge LR group. The source checkpoint, optimizer and data cursor
must remain separately recoverable until generation and short training pass.

The [133852-step migration audit](../audits/ANIMA_DIRECT_NATIVE_MIGRATION_20261019.md)
records failed generation acceptance for the initial fit and bounded training
controls. The helper is experimental and opt-in; these results do not authorize
silently replacing a learned legacy run. Output-channel pruning and removal of
the inherited R function are separate interventions.

### Retiring output R while retaining spatial coefficients

An offline continuation can keep native target-channel spatial/input
coefficients while annealing the output R contribution to zero. After its
coefficient is frozen and exactly zero, `remove_output_noise()` physically
removes that parameter and writes `output_noise_disabled: true` into the
versioned declaration. Normal readers restore this format without an output
R tensor. Input-side Gaussian alignment and its noisy-state prior remain;
this is different from the plain patch-only conversion above.

The flag is an artifact contract, not an API default or automatic conversion.
It does not by itself establish successful transfer. The
[output-R continuation audit](../audits/ANIMA_OUTPUT_R_ANNEAL_20261019.md)
records initialization, matched previews, optimizer restoration and acceptance.
The completed1000-update copied133852 continuation fails generation acceptance;
R-free checkpoint correctness must not be confused with preserved image quality.

### Default saved-model migration: native clean prediction

For the supported flat legacy80-to-native64 migration, use
`anima/clean_io_conversion.py` and `examples/anima_native_clean_migration.py`.
The versioned `output_prediction: sample_v1` contract removes output R and
initializes a native clean readout from `[h, sigma*h]`. Generation converts q
to physical velocity; training regresses q directly against target x_clean,
without a sigma denominator. Normal loading and training samples share this
contract. Saved velocity artifacts keep their explicit previous behavior.
See the [clean migration audit](../audits/ANIMA_NATIVE_CLEAN_IO_20261019.md)
for scope, controls and deployment status; the earlier velocity-readout failures
must not be counted as clean-head experiments.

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
