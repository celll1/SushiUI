# Porting the exposure-noise leak fix to the other VAE-swap architectures

New swaps use native codec diffusion states and hidden parent-token alignment:
[VAE_SWAP_SOURCE_GRID.md](../guides/VAE_SWAP_SOURCE_GRID.md). The v3 source-grid
default is superseded. Gaussian corrections use the v2 estimated-noise contract
below; pixel patch corrections use their own calibrated x_t-only estimate.

Status: implemented for new native-codec swaps, 2026-10-17, including explicit
`target_native` initialization. Saved legacy contracts are not silently migrated.
See the [integration audit](../audits/VAE_SWAP_NATIVE_PARENT_20261017.md).
Background and evidence:
[VAE_SWAP_NOISE_LEAK.md](VAE_SWAP_NOISE_LEAK.md).

2026-10-17: the next VAE-swap design keeps the original token grid and hidden width,
then applies U-Net/coarse-middle optimization separately. See the implemented
[original-grid initialization experiment](VAE_SWAP_ORIGINAL_GRID_INITIALIZATION.md).
This document remains the leak-fix contract for the current target-native paths;
its reduced-token geometry is not the starting requirement for the new design.

## Invariant

The final prediction, including alignment input, learned output and frozen residual,
must be a function of `(x_t, t, c)` only, identical in training and inference.

Gaussian noise alignment may still correct the source channels toward native noise
statistics, but its **input** side must use `E[eps | x_t]` from the calibrated
`RadialNoisePrior`, never the exposure noise.

The **output** residual must also use the estimate from the current external `x_t`.
Keeping exposure noise on the output changes the MSE-optimal learned term; replacing
it with initial noise at inference produces a biased velocity field. See the Gaussian
oracle in the background decision. Step-0 appearance and input-only R2 cannot accept
an inconsistent objective.

A Gaussian declaration missing `noise_estimate` or `noise_output: estimated_residual_v1`
is refused at training start (`uses_exposure_noise` in `base_trainer`). This includes
equal-channel swaps and input-only Wiener checkpoints. Existing inference retains its
declared legacy behavior. Fresh calibration must create the revised contract.

## Reference implementation (Anima)

| Piece | Where |
|---|---|
| Prior: per-channel mean + radial power spectrum, `capture`, `estimate` | `core/models/components/noise_prior.py` |
| Declaration `version: 2`, `noise_estimate: wiener_radial_v1`, `noise_output: estimated_residual_v1`; `uses_exposure_noise`; prior included in `ready` | `core/models/components/latent_adapter.py` |
| `initialize_image_swap(..., noise_estimate=, noise_output=)` | `core/models/components/spatial_swap.py` |
| Calibration fills the prior from the normalised target latents (`calibrate_images`) | `core/models/components/spatial_swap.py` |
| Declares both estimates for every Gaussian swap | `core/models/anima/vae_alignment.py::initialize_swap` |
| Pair estimates input noise; forward retains external `x_t` and time for output; global canvas uses its own current state | `core/models/anima/anima_models.py::forward_mini_train_dit` |
| Tests | `backend/tests/vae_swap_noise_leak_test.py` |

`dd87890b` and `d0bef1ed` were the input-only implementation, superseded by the revised
output contract. Do not port their output-noise behavior. The revised Anima reference
is `1d9d9a7b`, including version 2 and the estimated final-output residual.

The [architecture/codec-neutral local refiner proposal](LOCAL_LATENT_REFINER_DESIGN.md)
is a separate capacity experiment, now implemented experimentally for Anima. It adds a residual to a declared
external prediction component, preserving the host's prediction/clock and any
analytic preconditioning. This noise-leak port remains a prerequisite for affected
bridges and does not implicitly install or enable a refiner on other architectures.

## Recipe per architecture

1. **Declare.** Where the init sets `noise_policy`, also set
   `version = 2`, `noise_estimate = NOISE_ESTIMATE` and `noise_output = NOISE_OUTPUT_ESTIMATE`.
   - Apply this to every Gaussian swap, not only wide backbones.
   - Shared-init archs pass both keys to `initialize_image_swap`.
   - Archs that build the declaration themselves set all three before `validate_declaration`.
   - Version 1 remains the legacy contract. The version bump prevents old readers from
     silently interpreting revised weights with an exposure-noise output residual.
2. **Calibrate.**
   - Archs using `calibrate_images` get `pair.noise_prior.capture(...)` for free.
   - Archs with their own calibration must call `pair.noise_prior.capture(targets)`
     with the normalised target-codec latents of the calibration images, on the
     external grid before any packing.
3. **Both boundaries.**
   - Input `flow_state` / `diffusion_state` now estimate internally from their external
     state and actual coefficients. `map_packed_image(..., output=False)` unpacks first.
   - Save the external `x_t` before mapping to native channels. Every output call to
     `flow_velocity`, `prediction` or `correct_diffusion_velocity` must supply that
     `x_t` and sigma. The native prediction is not the external noisy state.
   - Packed output callers pass the saved external packed state as `x_t=` and the
     actual sigma to `map_packed_image(..., output=True)`; the helper unpacks both grids
     using the same channel order. Do not reuse noise from an earlier solver stage.
   - Remove exposure/initial-noise arguments from the revised architecture's ordinary
     T2I forward path. Keep them only for explicit legacy inference compatibility.
   - Test the final prediction, not just the input bridge.
4. **DDPM paths** (`diffusion_state`, SD1.5/SDXL and Chimera):
   - The shared prior supports `estimate(x_t, sigma, alpha=alpha)` with gain
     `sigma / (alpha^2 P + sigma^2)` on `x_t - alpha * mean`.
   - Flow defaults to `alpha = 1 - sigma`. DDPM must supply its actual alpha/sigma to
     both `diffusion_state` and output `prediction`; polar velocity correction must
     also pass both coefficients alongside `noise_derivative`.
5. **Global / partition canvases.** Any second map of a full canvas (Ming
   `partition_training.py`, `partition_generation.py`; Qwen global payloads) uses the
   estimate from that canvas.
   - A tile's own input and output must use the full-canvas estimate cropped to the
     tile, not an estimate from the tile alone. The FFT filter is circular, so a
     tile-only estimate differs near tile edges from what unpartitioned training and
     inference see (measured on run 184's bridge at sigma 0.9: edge difference 0.079
     versus estimate error 0.050). Anima reference: `partition_noise_estimate` in
     `anima/vae_alignment.py`, passed as `estimate=` to `flow_state`/`flow_velocity`.
   - Estimate independent frames/layers on BCHW grids (flatten batch/frame first,
     then restore the axis); the prior's 5-D convenience form accepts one image frame.
     Ming's layer axis denotes ordered RGBA image layers, not video.
6. **Tests.**
   - Input and final prediction are identical for different `noise` arguments and
     can run with no exposure noise supplied; include CFG and global/partition paths.
   - Fresh Gaussian declarations carry both markers, including equal-channel swaps.
   - Calibration leaves the prior `_ready`.
   - Checkpoint round trips preserve both markers and FP32 statistics; legacy files
     remain loadable for inference and are refused for training. Never relabel them.
   - A Gaussian MSE oracle reconstructs target variance under the architecture's
     coefficient/sign conventions. An input-only implementation must fail this test.
   - Target-space loss must cover every target channel and latent position after
     unpatchification. When full passthrough is used, verify independent target IO
     remains trainable; a fixed original-latent-only output can restrict expressivity.
   - The existing Gaussian-swap tests that the training refusal now fails pass again:
     `ming_image_01_training_resume_test` (`gaussian_swap_pending_resume_*`) and
     `ming_image_01_partition_global_full_test` (`True-*`).

## Sites

| Architecture | Init (declaration) | Boundary sites (retain external state for matching output too) |
|---|---|---|
| Z-Image | `zimage_vae_alignment.py::apply_swap` | `batched_zimage_wrapper.py` and `zimage_transformer.py`: both `flow_state` and `flow_velocity` calls |
| FLUX.2 | `flux2/vae_alignment.py::apply_swap` | `alignment_context`, `_map`, `_enter`, `_leave`: save external packed states per layout segment before input hooks; use them in output hooks |
| Krea 2 | `krea2/vae_alignment.py::apply_swap` | `krea2/vendor/transformer.py`: both packed maps in `forward`; the init file owns no runtime map |
| Lens | `lens/vae_alignment.py::apply_swap` | `lens/vendor/transformer.py`: both packed maps in aligned forward |
| SD1.5 / SDXL | `components/sd_vae_alignment.py::initialize_swap` | `map_input` and `map_prediction`, plus their training/inference callers; retain external sample and actual alpha/sigma |
| SenseNova SDXL Chimera | `sensenova_sdxl_chimera/vae_alignment.py::initialize_swap` via SD init | `map_state`, `correct_velocity_noise`, `map_residual`; `polar_vae_alignment.py::transfer_prediction` / `forward_prediction`: retain target sample and actual coefficients |
| Qwen-Image 2.1 | `qwen_image_21/vae_alignment.py::configure_swap` (own declaration) | `map_input`, `map_output`, `map_global_grid`; extend output callers to carry external state and sigma |
| Ming-Image 0.1 | `ming_image_01/vae_alignment.py::configure_swap` (own declaration) | `aligned_forward`: retain each external layer grid for output; `partition_training.py` / `partition_generation.py`: full-canvas input |

Search for both `flow_state(` / `diffusion_state(` and `flow_velocity(` / `prediction(` /
`correct_diffusion_velocity(`; every revised output boundary must retain its external state.

Out of scope:

- Pixel-patch alignment was outside this Gaussian port. The
  [2026-10-18 re-audit](../audits/VAE_SWAP_TARGET_INDEPENDENCE_20261018.md) verifies fresh
  x_t-only patch estimates and extends the training refusal to unestimated legacy
  MiniT2I / SenseNova patch contracts.
- Audio and video alignments (no noise argument).
- Ideogram 4 (its swap sets no Gaussian policy).

## Acceptance

- Unit tests above. Compile and import (`python -c "import ..."`).
- Input R2 can diagnose the original shortcut, but cannot replace final-output noise
  independence and Gaussian-oracle acceptance. Deterministic filtering may improve a
  restricted linear readout without adding information beyond `x_t`.
- GPU, owner's call: evaluate initialization and longer adaptation from a fresh base
  and swap; include decoded samples at CFG 1 and the operating CFG. Good step-0
  appearance or falling training loss alone cannot validate the objective.
  Anima run 184 reached 16k with improving training metrics, but its one-prompt/seed
  sample review retains texture and pose issues; it is not general quality acceptance.
- One commit per architecture.
