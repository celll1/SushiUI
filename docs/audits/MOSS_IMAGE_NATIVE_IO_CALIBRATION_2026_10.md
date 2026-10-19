# MOSS plain native IO calibration

Date: 2026-10-19. Dedicated branch: `codex/moss-image`.
Base: `238c5759`. Main's `anima_direct_native_migration.py` and
`anima/native_io_conversion.py` provided the two-stage regression reference.
Main's migration is experimental/offline, with failed official generation
acceptance already documented there; it is not a public training API option.

## Implemented path

The existing explicit converter now optionally calibrates its plain input and
output projections against the legacy spatial-bridge teacher. FP32 CPU
parameters are required; frozen ConvRot code buffers may stay packed. It supports the same flat native-grid legacy sources,
including estimated Gaussian noise boundaries and existing global summaries.
Saved parent/U-Net/refiner and already folded target-channel sources remain
refused. No default conversion or deployed weight replacement is introduced.

1. Capture the actual teacher image embedding and final flow prediction over
   manifest-selected noisy states and text contexts. Input regression includes
   an unregularized affine intercept because MOSS's input Linear has a bias.
   Global-summary K/V/Q use target packed states plus their two normalized
   spatial coordinates, with no intercept because these Linears have no bias.
2. Perform the explicit plain conversion, record its held-out error, install
   the fitted input/global projections, then capture the student's actual
   final-head features. Regress these features onto the saved teacher flow
   output using MOSS's channel-outer packing. The native readout has no bias.
3. Measure final held-out error without fitting to those validation targets.
   Store raw MSE, relative MSE and sample counts for central and fitted IO.

Normal equations accumulate in FP64. Ridge is an explicit positive relative
fraction of mean feature energy; output and global projections regularize all
coordinates, while the input intercept is unpenalized. All destination
coefficients must remain finite after the FP64-to-FP32 cast.
Calibration errors/cancellation restore the working model's original IO,
bridge, config, global projections and codec attributes, with hooks removed.
The source checkpoint stays intact. File writing also checks cancellation.

## Manifest and CLI

Copy `examples/moss_native_io_calibration_manifest.example.json`, replace its
image paths/prompts, and explicitly select all manifest fields. Relative image
paths resolve against the manifest, not the current shell directory. All images
are RGB/Lanczos stretched to the declared dimensions, aligned to the active
codec's physical packed stride. Posterior mode is deterministic. The private
noise domain binds the explicit seed, fitted pixel hash and native sigma.
Sigmas are native noise fractions and become MOSS timestep `1000*sigma`.

At least one train and one validation image are required. Equal fitted pixels
across splits are refused even if file encodings differ. Actual encoded source
bytes and fitted pixels, prompt hashes, the manifest hash and the complete
sampling recipe travel in the checkpoint receipt. Labels/prompts may repeat
within the training split to cover additional contexts. There is no hidden
sampling/default choice in the manifest.

```powershell
& <PRIVATE_PATH> tools/convert_moss_image_native_io.py <PRIVATE_PATH> <PRIVATE_PATH> --calibration-manifest <PRIVATE_PATH> --ridge 0.001
```

Both new flags must be supplied together. Source and output behavior follow
`MOSS_IMAGE_PLAIN_NATIVE_IO_2026_10.md`: fresh output directory, separate model,
fresh optimizer. A failed write can leave that new directory for inspection.
No source checkpoint, old optimizer, running server or deployed <PRIVATE_PATH> artifact is
modified. The CLI performs CPU imports and asserts CUDA is uninitialized.

## Metadata and verification

Native codec metadata remains the execution contract. A separately validated
migration receipt records calibration provenance. The loader exposes only a
compact summary to generation metadata and PNGs, including the manifest hash
and metrics; it does not copy the image paths or prompt list into PNGs. Full
checkpoints retain the original detailed receipt through training/reload and
ConvRot export retains it. Metrics are explicitly marked
`measurement_stage: migration_initialization`, so subsequent training or
quantization does not turn them into measurements of the current weights.
Malformed/nonfinite receipts or receipts disagreeing with the actual codec are
refused. `quality_acceptance` remains `not-established`.

Final evidence is recorded in `data/moss_native_io_calibration_cpu_2026-10.json`:
153 unique selected CPU cases passed, including 44 dedicated calibration
cases. The 145-case regression was followed by 44 passing dedicated cases
covering packed-source input and FP32 destination overflow rollback. Explicit `-m py_compile`: 7 files;
7 real module imports plus CLI import: CUDA remained uninitialized. UI contract
tests: 107 passed. Isolated type-check `check-JTfTE2`: exit 0, zero diagnostics.
Frontend was unchanged and the production build was not rerun. CPU tests include an
independent normal-equation oracle, batch/ragged-text captures, Gaussian and
ordinary bridges, global K/V/Q, changed-validation/unchanged-weight checks,
early and post-conversion cancellation rollback, malformed manifests,
byte-distinct pixel overlap, a real venv CLI subprocess, real tiny VAE/TE
encoding, both codec storage modes, PNG receipts, and bitwise Full continuation
versus uninterrupted training. Existing plain conversion paths are regressed.

No official-weight/GPU/quality or live browser acceptance is claimed. This
fitting method can improve or worsen held-out error and does not reproduce
removed spatial or state-dependent operators exactly. The receipt reports the
outcome without promoting it to a production-quality model. Public migration
controls, named optimizer moment migration, saved-topology conversion,
native-codec adapter/ReLoRA/Control/refiner acceptance, learned reference/vision
training and the remaining detailed model matrix remain open.


Follow-up: public CPU migration API/UI controls are implemented in
[MOSS_IMAGE_NATIVE_IO_API_2026_10.md](MOSS_IMAGE_NATIVE_IO_API_2026_10.md). Earlier
statements here that those controls were pending describe this milestone's
original scope; the follow-up records its own verification and CUDA incident.


Training follow-up: selected native-codec adapter/ReLoRA/Control and Full refiner
CPU acceptance is recorded in [MOSS_IMAGE_NATIVE_IO_TRAINING_2026_10.md](MOSS_IMAGE_NATIVE_IO_TRAINING_2026_10.md),
including the CPU storage-alignment repair. Pending statements above describe
this audit's original milestone.
