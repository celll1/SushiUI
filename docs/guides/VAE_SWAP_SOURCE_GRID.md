# Source-grid VAE swap and output-preserving U-Net

New swaps default to `vae_swap_token_policy: preserve_nd`. The diffusion state
uses a reversible replacement-codec view at the original token stride;
backbone width D is unchanged. `target_native` selects the previous grid.
Equipped checkpoints restore their saved declaration without recalibration or
an implicit migration. `dit_rewiring_mode` remains `inherit`.

This retains geometry and every replacement-latent value. It does not guarantee
the original codec's zero-shot images: paired initialization approximates two
nonlinear codecs. The U-Net preservation guarantee compares with the **same
swapped model running its flat native stream**.

## Reversible codec view

For source scale S, effective source patch p and selected model patch q, the
exposed scale is `R=S*p/q`. Thus `N=H*W/(S*p)^2` is retained on a shared valid
canvas. Current ports require positive integer R. Effective patches include
native packing and merge operations.

For replacement scale T, define `a=R/gcd(R,T)` and `b=T/gcd(R,T)`. After native
normalization, pixel-unshuffle by a, pad channels to a multiple of b squared,
then pixel-shuffle by b. Exposed channels are `ceil(C*a*a/(b*b))`. The inverse
discards only padding and reverses the permutation. There is no interpolation
or channel truncation. A 64-channel/16x codec viewed as 16-channel/8x retains
exactly the same latent values and number of scalar elements.

`SpatialGridTransport` owns this view. `NormalizedImageVAE` and
`NormalizedFrameVAE` apply it after normalization and undo it before decoding.
The portable VAE class, config and tensors keep their native identity.
Version-3 `paired_spatial` metadata declares `source_grid_v1` and the transport;
cache identity includes the view. Readers distinguish exposed and native
channels/scale instead of rebuilding the backbone from raw VAE geometry.

Trainable bridges work in the b-by-b phase domain on both sides. Each phase can
read the whole packed codec vector; a shared per-cell map would wrongly assume
the shuffled channel groups have identical semantics. IO growth remains owned
by each architecture's latent port. Native hidden widths, heads and blocks stay
unchanged. Geometry retention alone does not guarantee a full-rank prediction
head for an arbitrarily large replacement codec.

Spatial v3 bridges append every exposed target channel after the calibrated
source channels, even when the target is narrower. New input columns receive a
small deterministic initialization; new output rows start at zero. Thus target
information absent from the old codec remains observable and can train its own
output rows. These are latent-facing IO channels, not an increase to hidden D
or an optional refiner branch. The input gain is owned by
`VAE_SWAP_ALIGNMENT_DEFAULTS` and is applied only on first conversion.

Diffusion samples `x_t=alpha*z_view+sigma*noise` on the exposed grid. Loss,
guidance and sampling share that domain. Permutation commutes with epsilon,
clean-sample, VP-v and both flow velocity conventions. Padding has clean value
zero and normally sampled noise; decoding ignores those slots. Version 3
forbids the old exposure-noise and patch-noise correction fields. Denoising
receives x_t and native conditions, never a clean teacher image or the actual
noise as an extra input. Paired clean encodes initialize weights only.

## Video, audio and alignment

Video retains the source physical frame clock as well as its spatial grid.
Each native frame is assigned by pixel-time span to a source frame/channel
slot. Empty slots are clean zeros; inverse gathering restores every native
frame. The first frame stays separate. Declared slot capacity covers the
shared codec period. This supports causal first-frame codecs, independent
image codecs and H3 chunk clocks. Ming's ordered image-layer axis remains an
independent frame axis, not a video clock.

Moving clips use the intersection of both codecs' frame lattices, including
bucket and condition-clip selection. Single images remain valid. Native video
geometry stays separate from the normalized source-clock facade for strict
export and restoration.

ACE uses the 1D polyphase equivalent at the source hop. Codec methods expose
the view while native Oobleck config/weights remain portable. RVQ/conditioning
keeps the original codec. Audio padding uses the LCM of both hops, so frame
counts refer to the same padded physical duration.

Image dimensions must satisfy both codecs and the patch/topology alignment.
Native codec tiling occurs inside the facade. Model partition inputs align
with the saved phase domain; halos and full-canvas noise-estimation rules still
apply.

| Ports | Route |
|---|---|
| SD1.5, SDXL, Chimera | Shared facade/bridge; native convolutional U-Net widths and spatial grids |
| Anima, Z-Image, Krea2, Lens, Flux2, Ideogram4, MiniT2I, SenseNova | Shared image-swap factory and effective patch contract |
| Qwen-Image 2.1, Ming-Image 0.1 | Same view/bridge through frame/package factories and readers |
| LTX-2.3, MiniMax-H3 | Spatial view plus source-clock video slots |
| ACE-Step | Source-hop view and bundled native audio codec |
| YuE2 planner, generation-only Music3 | No training codec-swap path |

## Output-preserving U-Net initialization

New pooled presets carry `preserve_output: gated_teacher_v1` and nearest delta
restoration. Each region has one scalar gate and a persistent retirement flag
under `rewiring_preservation`. Let F be its flat native interval and C its
pooled residual-delta execution:

`Y = F(H) + tanh(g) * (C(H) - F(H))`.

At g=0 this equals F(H). Prefix text/reference tokens participate in the blend;
LTX captures/restores/blends the evolving audio stream too. RNG restoration
retains the flat dropout sequence. Nested regions have the same initial
property, and negative gates remain trainable.

The teacher uses the same native blocks, noisy state and conditions, not a
clean-image input. Average pooling/nearest restoration alone cannot preserve
an arbitrary nonlinear block on distinct tokens. Image-only duplication proofs
also do not directly apply to joint image/text softmax.

This mode initially costs the flat computation **plus** pooled branches. Gate
training does not guarantee a good coarse-only model or automatically retire
the teacher. `core.rewiring.preservation.retire_teacher` explicitly accepts the
coarse prediction at a stopped optimizer boundary and saves `coarse_only`
flags. Evaluate that prediction before using retirement for compute reduction.
After retirement the fine replay is skipped. Full FT is supported; teacher
replay with Block Swap or compressed-skip encoder replay is refused.
Training conservatively requires Block Swap off for this saved mode, including
retired regions. Inference permits Block Swap when every region is retired.

Residual presets cover all 13 pooled training ports. Supported Anima/Ming/Qwen
hybrid ports forward the same preservation contract. Existing legacy specs keep
their operators and hashes. Anima's tested `anima_parent_2x2_v1` remains the
optimized exact path for compatible v2 full-passthrough artifacts: duplicate
parent features/positions, one average-pool level and nearest restoration. It
needs no generic teacher replay. Fresh v3 swaps use the common codec view.

## Optional local refiner

`latent_refiner` defaults to `off`. Off/detach removes an equipped optional
branch before optimizer construction; inherit explicitly retains one and attach
adds it. Removing a trained branch removes its output contribution. Equipped
branch removal requires Full FT export and an optimizer boundary with no pending
accumulated gradients.

Detachment removes the module/manifest, branch optimizer records and branch EMA.
Base moments, EMA and counters survive, including parked base moments from a
refiner-only run. Joint, refiner-only and base-only sources are covered. Full
exports cannot reattach removed weights. Anima can explicitly attach to a v3
source-grid model. SenseNova's separate native refiner keeps its existing
explicit attach/detach contract.

## New architecture checklist and verification boundary

Supply `LatentIOSpec`, source scale, effective source patch and selected target
patch to `initialize_image_swap`. Pixel/merge ports pass `source_patch_size`.
Restore through `restored_image_codec`; use facade geometry for the backbone
and native geometry for portable VAE identity.

For a pooled port, install preservation modules before structural weights load
and pass them to `run_rewired_stream`. Blocks and position/mask builders remain
architecture-owned. Mutable auxiliary streams provide capture/restore/blend
callbacks, as LTX audio does. Use `build_preset_spec` for defaults and
`rebase_spec` for IO changes. Declare codec normalization/layout/clock rather
than inferring them from an architecture name.

Tests cover reversible FP32/BF16 grids, rational scale ratios, audio hops,
causal/chunk clocks, real forwards for all 13 pooled ports, new-swap calibration
and native checkpoint readers. `examples/vae_nd_preservation_smoke.py` is an
opt-in tiny Anima/Flux2 CUDA update/round-trip probe. These are wiring and
initial-preservation checks, not full-weight quality or convergence acceptance.
The [implementation audit](../audits/VAE_SWAP_SOURCE_GRID_20261017.md) records
the test totals, CUDA results and remaining acceptance boundary.
The [Anima before/after audit](../audits/VAE_SWAP_COMMONIZATION_PARITY_20261017.md)
records bit-identical real-weight predictions and generations for the saved v2
swap, parent lift and production U-Net across the commonization commit. That
comparison retains the trained refiner; it does not establish equivalence of a
fresh v3 source-grid initialization to the earlier parent-lift initialization.
