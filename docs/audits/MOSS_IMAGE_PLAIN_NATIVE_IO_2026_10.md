# MOSS plain native codec IO

Date: 2026-10-19. Branch: `codex/moss-image`.

## Contract and scope

Reviewed main at `7ca04af2`, including `5e8a055a` and
`backend/core/models/anima/native_io_conversion.py`. Its plain native-channel
migration is approximate and opt-in. It is distinct from the already shipped
MOSS `target_channels_v1` folding, which retains spatial/noise correction heads
and has CPU full-function/trunk-gradient initialization oracles.

This change ports main's `component.vae.native_io` contract. The common helper
accepts an explicit model geometry protocol because MOSS stores four packed
features per raw VAE channel. It does not add misleading raw `in_channels` or
`out_channels` attributes to MOSS. Both projection widths and config are checked
again when exporting metadata or resolving the diffusion grid. Integer rank and
pixel-channel validation also excludes float and boolean lookalikes.

The converter consumes calibrated legacy bridges on native target grids. MOSS
uses channel-outer order on both patch projections; the independent test oracle
composes each phase separately. The input seed incorporates the source bridge's
bias. The native output head has no bias, so the output bridge bias is discarded,
as are spatial halo coefficients and noise R. Global-summary K/V/Q use central
seeds, retain their two spatial coordinates, and discard the unavailable affine
bridge offset. Summary output/query parameters and the complete trunk retain
the same Parameter objects. This is an initialization for further training;
**initial generation equality and quality are not promised**.

## Offline command

Use the repository virtualenv from this worktree:

```powershell
& <PRIVATE_PATH> tools/convert_moss_image_native_io.py <PRIVATE_PATH> <PRIVATE_PATH>
```

The output directory must not exist and its parent must exist. The command
loads local components on CPU, writes a separate indexed checkpoint, carries
embedded VAE/text tensors and resolves component locators to absolute paths.
It retains the original checkpoint and emits a migration report. It does not
copy optimizer/runtime sidecars: start a fresh training run from the output.
An export failure may leave its newly created output directory for inspection;
the command will not overwrite that directory on retry.

Conversion refuses an uncalibrated bridge, exposure-noise/source-grid layouts,
saved parent/U-Net/refiner topology, an already folded target-channel source,
live adapters/offload/compile wrappers, training mode, pending gradients and
nonfinite/overflowing replacement coefficients. The CLI also refuses frozen-FP8
and Schedule-Free artifacts. All replacement tensors are validated before
replacing source Parameters. Native codec metadata cannot coexist with spatial
alignment metadata. Loaders bind the actual codec identity, normalization and
physical stride; source metadata alone cannot override the resolved codec.

## Acceptance and remaining work

CPU evidence is recorded in `data/moss_plain_native_io_cpu_2026-10.json`: 296
unique selected cases passed, including 43 dedicated native IO cases. The final
296-case run passed, followed by 50 passing IO-LR/packed-source cases after the
last IO optimizer-policy extension. Explicit `-m py_compile` passed for 14 files;
13 real module imports and the CLI import retained CUDA uninitialized. Node
contract tests: 107 passed. Isolated type-check `check-zoHCtd`: exit 0, zero
diagnostics. Frontend sources were unchanged; production build was not rerun. The integration
matrix uses real tiny AutoencoderKL codecs at scales 2 and 16 with 1 and 3 raw
channels, both embedded and locator exports, and flat/residual/hybrid layouts.
Existing IO learning-rate factors also apply to plain patch projections, with
no empty bridge group and a strict saved optimizer policy. New U-Net topology is
attached after plain conversion; converting a previously
trained U-Net remains refused. Full run continuation is compared with an
uninterrupted run and separately reloaded weights. Generation metadata records
`plain_native_v1`; the existing gallery displays this receipt as JSON.

No REST parameters or defaults changed. Frontend source review covers the
existing JSON display; isolated type-check is run. No live browser/server or
GPU validation is claimed. Official model artifacts under `<PRIVATE_PATH>`
are not converted by this milestone, and main is not modified.

The CPU fitting follow-up is [recorded here](MOSS_IMAGE_NATIVE_IO_CALIBRATION_2026_10.md).
Still pending: official held-out acceptance, selective named
optimizer migration, public training migration controls, conversion of saved
parent/U-Net/refiner or target-channel layouts, new native-codec refiner attach,
adapter/ReLoRA/Control acceptance, and official-weight GPU/quality evaluation.
The broader MOSS implementation goal remains open, including learned vision /
reference conditioning and the detailed option matrix.


The wider regression exposed an existing target-channel U-Net transition bug:
`_rebind_alignment` changed the declaration but left `TargetChannelIO.identity`
and its restore expectation bound to the old grid. This affected residual/hybrid
to flat transitions and EMA continuation. The shared rebinder now synchronizes
only `hidden_grid`, `source_token_stride` and `rewiring_source_config_sha256`;
changing codec/noise geometry is refused. The declaration and tensor identity
travel together, with the original learned Parameter objects preserved. Dedicated
Gaussian/non-Gaussian reload and no-mutation rejection tests cover this repair.
The original three failures and their passing rerun are retained in verification
records, rather than counted as an initially green run.


Follow-up: public CPU migration API/UI controls are implemented in
[MOSS_IMAGE_NATIVE_IO_API_2026_10.md](MOSS_IMAGE_NATIVE_IO_API_2026_10.md). Earlier
statements here that those controls were pending describe this milestone's
original scope; the follow-up records its own verification and CUDA incident.


Training follow-up: selected native-codec adapter/ReLoRA/Control and Full refiner
CPU acceptance is recorded in [MOSS_IMAGE_NATIVE_IO_TRAINING_2026_10.md](MOSS_IMAGE_NATIVE_IO_TRAINING_2026_10.md),
including the CPU storage-alignment repair. Pending statements above describe
this audit's original milestone.
