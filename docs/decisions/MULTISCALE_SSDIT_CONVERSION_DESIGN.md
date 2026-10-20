# Convert fixed-width DiTs into multiscale denoisers

Status: shared implementation and CPU/static verification complete; matched
real-checkpoint GPU validation pending. No production adoption.

## Problem and evidence

The objective is to preserve a trained denoiser while moving expensive work away
from high spatial resolutions. Reducing token count loses opportunities to
construct fine features; reducing only attention arithmetic leaves the high-N
FFN and its activations intact. Hidden width D and spatial token count N are
independent: changing D alone does not change pixels per token. Both affect the
capacity available to represent fine detail.

The phase-region comparison at step146102 retained all high-resolution positions
and native FFNs. Packing16 reduced counted forward MACs by9.01% relative to full
expansion but update time by only1.32%; both remained slower than the pooled
production U-Net. Its192-update fitting also degraded initially faithful packing
candidates. See `docs/audits/PHASE_REGION_BLOCK_OPERATORS_20261020.md`. Do not
repeat that construction and present it as a model-wide compression solution.

## What SDXL contributes

SDXL Base combines learned dense-convolution ResNets, resolution-dependent
channels, low-resolution Transformers, and encoder-to-decoder feature skips.
At1024 square, its latent grids are128,64,32 per axis and stage widths are
320,640,1280. SpatialTransformer runs at the latter two resolutions, with2/10
inner Transformer layers. Downsampling is learned and lossy; fine-detail
preservation relies on high-resolution features and a learned decoder, not an
invertible low-resolution representation. These are properties of a jointly
trained network, not a guarantee for changing pretrained DiT blocks.

Primary sources:
- https://github.com/Stability-AI/generative-models/blob/main/configs/inference/sd_xl_base.yaml
- https://github.com/Stability-AI/generative-models/blob/main/sgm/modules/diffusionmodules/openaimodel.py
- https://github.com/Stability-AI/generative-models/blob/main/sgm/modules/attention.py

For a factor2 change per axis with a doubled hidden width, logical NC halves,
NC-squared-style projection cost N*C^2 stays constant, and N^2*C attention
products fall by8. This arithmetic excludes implementation overhead and does
not predict measured time. The proposed conversion keeps pretrained coarse D
unchanged and gives the fine branch a separately chosen narrow width instead.

## Stage contract

A converted interval owns two evolving states:

1. **Coarse semantic state:** N/4 positions at the original D, executing inherited
   native DiT blocks, FFNs and text conditioning on that grid.
2. **Fine detail state:** N positions at configurable C_fine, initially256 or512,
   executing two dense3x3 convolutions with a timestep-conditioned residual
   block. This is a full learned local state, not just four separately attended
   phases or a final output refiner.

The stage encodes full-resolution detail into C_fine once and decodes once at
its boundary. It must not expand the fine state to D at every native block.
The entry's full-width bypass remains one stage-owned activation, rather than
feeding a full-width high-N FFN repeatedly. A learned low-resolution projection
feeds fine features into the coarse branch; a coarse-to-fine projection and
native timestep embedding condition every fine ResNet. These bidirectional
paths let fine features influence semantic computation as training proceeds.

The fine ResNet uses per-position channel LayerNorm in place of spatial
GroupNorm so its normalization remains compatible with partition halos.
Its dense3x3 kernels, additive timestep conditioning, narrow high-resolution
state and residual topology follow SDXL's multiscale principle; it is not an
unmodified SDXL ResNet transplant. The two architectures' semantics must remain
explicit in the UI and audit.

Source VAE, diffusion state, head, noise bridge and text encoders are unchanged.
No teacher clean latent or teacher prediction becomes a runtime input. Teacher
trajectories/features are allowed only as targets in offline conversion fitting.
No teacher replay is retained in a published candidate.

## Initialization and calibration

Adding the fine branch to an existing pooled region must preserve its output
exactly: initialize coarse feedback and the fine ResNet's last convolution to
zero; use a nonzero orthonormal encoder/decoder so the last convolution can
receive gradients immediately. Decode the fine state's change from its entry,
not the raw encoded entry. Other new convolutions and timestep projections
remain nonzero. Verify growth beyond the initially zero projections after
several updates.

Coarsening previously fine DiT intervals changes their function and is generally
approximate. Preserve their weights, full-resolution entry bypass and existing
compatible skip weights, then fit new fine states and selected coarse blocks
against native velocity predictions and, where available, teacher interval
features. A few-shot channel basis can initialize the boundary projections;
it cannot reconstruct information that was never retained by any branch.

Fitting must retain the best preservation candidate instead of blindly keeping
the final update. Use a fitting-only validation split for checkpoint selection;
reserve prompt-disjoint public holdout and its own rollout trajectory for final
acceptance. Reject nonfinite states and any default0.05 gate failure. RGB/latent
generation agreement is an additional gate because native prediction error
alone did not predict CNN16's visual failure in the previous experiment.

`keep_best` defaults true; `selection_interval` defaults32 updates. Reserve
early/middle/late examples from each fitting prompt when six or more exist,
otherwise one example. A single-example caller reuses that example and records
the limitation. Reserve matching rollout ordinals too. Selection never uses
public holdout prompts. One CPU snapshot contains only parameters that can
change during fitting; its actual byte count is recorded separately from the
native-example `max_cache_bytes` budget. Large all-block fitting can therefore
require several additional GiB of host RAM.

## Integration and supported scope

Implement compact stage state and dense local ResNets in common rewiring code.
An architecture port supplies native grid/position transport and its timestep
condition tensor. Refuse unsupported prefixes, video/group axes, nested compact
stages, teacher replay, or absent condition adapters rather than silently falling
back to high-N native execution. Anima images are the initial execution port;
do not claim other architectures verified merely because their block dimensions
match. Adding another port should not require copying the stage implementation.

Expose an offline `multiscale_regions` recipe with region ID, optional new
interval bounds, and fine width. Store it in the topology artifact, preserve
native shared-weight/optimizer names, remap per-block local modules on depth
edits, and validate missing/new structural parameters strictly on reload.
Defaults belong in `backend/api/param_defaults.py`; update OpenAPI and frontend
JSON editor contracts together. A running model is never converted in place.

Skip compatibility depends on actual grid scale and channel layout, rather
than requiring identical region IDs. Anima partition preview must account for
the fine ResNet's convolution halo and fine-state lifetime. Checkpoint placement
uses the native coarse grid and separately checkpoints the narrow fine work;
activation dispatch must see the real saved tensors. Report retained full-width
bypass memory explicitly. Do not promise every activation has become narrow.

## Experiment and acceptance

First verify exact branch-only augmentation of the existing pooled middle.
Then compare new coarse intervals in previously fine prefix/suffix blocks while
leaving input/output blocks and the pretrained middle intact. For the current
28-block source, a useful first candidate is original fine blocks2-5 and22-25
at N/4,D plus fine CNN states, with blocks0-1 and26-27 remaining native fine.
The original middle6-21 stays N/4,D. Existing compatible compressed skips and
adaptive detail gates are retained. Test C_fine256 and512 after a smaller pilot.

Run only small prompt-based calibration, not the full production dataset.
Compare source, raw initialization, analytic initialization if used, and selected
calibrated state on prompt-disjoint portrait/full-body/landscape generations.
Keep checkpoint, seed, solver, precision and VAE identical. Measure full
forward/backward/update time, allocated/reserved memory, parameter count and
compute; expose all failed cells. No public holdout prompt may enter fitting.

Finish CPU/import/API/frontend checks before one consolidated GPU interruption
if needed. Protect the normally stopped production source/optimizer/state,
never promote probe updates, and resume the unchanged production configuration
afterwards. A start receipt is not recovery: confirm a new finite training update
and named optimizer restoration before ending the recovery follow-up.
