# Native codec / parent-token audit, 2026-10-17

## Decision and delivered contract

The v3 source-grid default and default gated teacher replay are superseded.
New `preserve_nd` swaps keep the replacement codec's **native diffusion state**,
then adjust hidden token geometry without changing native block widths. Compatible
Anima swaps use the verified v2 parent lift. Other ports share parent/prefix
transport, zero local paths, phase readout and residual pooling. Generic local
paths have fixed phase carriers so identical initial children can learn different
features; the initial prediction stays unchanged.

The owner explicitly accepted approximate U-Net initialization when independent
tokens must be pooled. Exact initial output plus immediate compute reduction is
not generally possible in that case. New pooled execution runs each block once;
saved explicit `gated_teacher_v1` artifacts still restore their own behavior.

The current design and per-port boundary are in
[VAE_SWAP_SOURCE_GRID.md](../guides/VAE_SWAP_SOURCE_GRID.md). The filename is retained
for existing links. No training run or original checkpoint was rewritten.

## Real Anima → Qwen comparison

Reproduction uses `examples/vae_swap_commonization_parity.py`, the step-102624
full-passthrough checkpoint and its Anima base companion. Baseline is `a9f88584`,
also used by the earlier `823d2104` audit. Final output is under
`outputs/audits/native_parent_grid_20261017/anima_final/`.

| Check | Result |
|---|---|
| v2 swap, flat parent lift, production 2F/24C/2F | All compared |
| FP32/BF16, four sigma endpoints/interior values | 24 predictions bit-identical |
| Portrait/landscape, three structures | 6 final latents/images bit-identical |
| Cached text/noise inputs | 15 inputs bit-identical |
| Every MSE / max absolute difference | 0 |

This verifies commonization of the accepted Anima route. It is not a claim that
arbitrary codec swaps reproduce original-VAE generation, or that independent-token
pooling has zero error. Spatial external state for the landscape case remains
Qwen VAE `64x56x92` at 1472x896. Source-density hidden N is 5152, D=2048; the middle
24 blocks use N=1288. No fine teacher blocks are replayed.

## Integration coverage

The broad CPU suite ran 68 files: **1,077 passed, 8 skipped, 107 subtests passed**.
Log: `outputs/audits/native_parent_grid_20261017/final_suite.log`.
Additional targeted tests cover the final phase-carrier, cache/mask and audio-grid
changes: **62 passed, 20 subtests passed** (`final_delta2.log`). Explicit native-grid
initialization and prediction boundaries also passed **332 tests, 8 skipped**
(`explicit_native.log`). Counts overlap; they are separate verification runs.
Native compression rejection and fractional-ratio declaration tests passed
**99 tests** (`native_invariants.log`).
The final saved-Anima layout/common-parent recheck passed **46 tests**
(`anima_layout_final.log`).

Coverage includes:

- Actual small Anima, Flux2, Krea2, Lens, Ideogram4, Z-Image, MiniT2I, Qwen and
  Ming forwards; native/flat parent/one-level U-Net initialization and backward.
- Actual LTX AV, H3 packed AV, ACE decoder and SenseNova generation decoder with
  immutable prefix KV; native frame/audio clocks and checkpoint recomputation.
- Nonredundant equal-stride, contracted and fractional grids: finite predictions,
  differentiable local parameters and immediate coarse block token counts.
- New Anima FP32/BF16, video, audio and pixel-base swaps through bounded calibration,
  native encoder/decoder geometry, optimizer ownership and artifact restoration.
- Ming public Full FT with partition/global summaries for generation-edit and
  layer-decompose profiles: two optimizer steps, bundle reload and copied bundle.
- Qwen single-file/directory and SD structural-weight round trips; strict native
  state and parent parameter restoration.
- Epsilon, VP v, x0 and both flow conventions; Chimera endpoint/residual and polar
  paths; estimated boundaries ignore unavailable training noise.
- Qwen/Ming training and generation crop full-canvas noise estimates for both
  bridge directions. Qwen partition generation includes reference-image prefixes.
- Flex causal-mask metadata uses a dense reference test; it does not benchmark the
  GPU Flex kernel. Native Anima GPU generation is tested separately above.
- Refiner default remains off; existing detach, export and v2 refiner tests pass.

The strict frame facade rejects incorrect native W/H compression as well as
channels. Image/video runtime facades and ACE restoration reject v3 source-grid
views rather than treating them as native codec states. Pure legacy permutation
utilities and metadata inspection remain available.

## Static review and operational state

Frontend API types, training selector, editor grid/temporal preview, async stale
response handling and errors were reviewed statically. Parent-grid declarations
and empty flat layouts are represented in OpenAPI. Audio stride labels use samples;
image/video labels use pixels. Build/type-check are owner-run under AGENTS.md.

All changed Python files are checked by `py_compile` and real imports with CUDA
initialization stubbed, including the trainer and API routes. OpenAPI parses.
The final census is 73 compiled Python files and 63 imported backend modules;
the CUDA context remains uninitialized in this verification process.
After an idle-only restart through the official API, `/models/rewiring/inspect`
and `/models/rewiring/validate` returned the accepted Anima lift with block counts
`[5152]*2+[1288]*24+[5152]*2`. `/schema/training-defaults` returned `preserve_nd`
and refiner `off`.
Validation artifacts are in the ignored output directory; this note records their
locations and interpretation. Run 184 remains stopped; its weights/configuration
and ongoing-training state are not migrated by this change.
