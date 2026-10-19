# MOSS target-channel to plain codec conversion

Date: 2026-10-19. Branch: `codex/moss-image`. Base: `acf8fc07`.

## Source and mathematical boundary

The existing offline and run-scoped CPU conversion job now accepts calibrated
`MossTargetChannelIO` / `target_channels_v1` checkpoints, including the auto/target
VAE-swap format. No new request field or API default is introduced. Native and
preserve-N/D hidden Parent grids use the existing physical-stride validation.
Reversible source-grid transport remains outside this conversion.

For target codec width C and hidden width D, patch input stays D by 4C. The
learned central 2x2 portion of the input-halo kernel is added to that weight in
MOSS channel-outer order; the clean input bias is added to the existing bias.
The output projection retains its values. Spatial halos, output bias and input/
output noise corrections are discarded. Folding clean bias statically does not
preserve `(1-sigma)*bias` at every noise level. This is approximate conversion,
with measured initialization error and no visual-quality or convergence claim.

Parent fine input and phase already consume target-native coordinates, so their
Parameter identities and values are retained. The optional structure receipt
uses `moss-native-parent-retain-v1` / `unchanged-parent-retained`, distinguishes
this case from legacy Parent folding and validates equal channel geometry. Old
Parent receipts retain their existing interpretation. Migration provenance adds
`source_channel_io: target_channels_v1` and remains bound to native codec scale.

## Global summaries

A corrected target-channel summary becomes a plain summary. Each K/V/Q weight
absorbs its central input halo, retains its two position columns and receives a
clean bias. Summary queries and the output projection retain their Parameters.
The existing `moss-packed-global-v1` declaration optionally records
`projection_bias: true`; old declarations omit it and restore bias-free modules.
Biases, all summary weights and new payloads stay FP32 through module dtype moves,
checkpoint restoration, adapter/Control ownership and INT8 ConvRot export.

Already plain summaries preserve their bias policy and values. New K/V/Q modules
are allocated even in this case so calibration cannot mutate the original source
projections. This is required for transactional cancellation: restoring only
references would otherwise retain fitted weight changes. The original summary
module, projection/Parent Parameters, config/topology and refiner declarations
are restored exactly on failure. Pure cancellation cases cover both plain bias
policies; actual Hybrid/refiner/global cases cover calibrated target sources.

## Teacher fitting and optimizer policy

Teacher input capture includes the actual target-channel input correction at
each image's sigma, rather than only the raw Linear output. Corrected global
capture uses the same complete K/V/Q projection path as runtime, including
spatial, clean-bias and estimated-noise terms before attention. A separate
convolution/matrix oracle verifies those captured values. Global ridge fitting
uses an intercept when required; Parent readout uses the earlier phase-aware
regression. Refiner targets remain the base prediction and final held-out
metrics include the retained refiner.

The existing optional AdamW/Adafactor seed initializes a new Full run. All
IO-owner and global K/V/Q moments reset, including retained Parent moments and
unchanged output-head values; unchanged trunk, summary queries/output and
compatible refiner moments may transfer. This is a conservative owner policy,
not a claim that every reset tensor changed values. Run position, scheduler,
RNG, EMA and source pending gradients start fresh. Normal new-run resume uses
its own pending runtime and no longer requires the original seed file.

Source adapters/Control artifacts are not migrated by this tool. The inherited
method tests train new artifacts against the converted base and verify their
ordinary binding, continuation, loading/unloading and generation.

## CPU acceptance matrix

* Independent exact output/input/shared-gradient oracles cover channel growth,
  shrink and equality, corrected/no summary and Parent factors 2/3. They use
  central-only spatial kernels and either nonzero clean bias at sigma0 or zero
  bias at noisy timesteps; full-halo conversion is not claimed to be exact.
* Actual auto/target Full training produces source checkpoints at spatial scales
  2, 8 and 16, with native/preserve-N/D grids, nonempty Hybrid, local refiner,
  original corrected summaries and bundled/locator codecs. Reload/generation
  works after the original VAE fixture directory is moved out of its path.
* Actual CPU workers cover target source export with optional calibration and
  shared moments, verify terminal process state and preserve source file hashes.
* Real FP32 AdamW/Adafactor new runs cover global biases, live Qwen, refiner, EMA
  and MNT2/GAS3 pending continuation after seed deletion, matching uninterrupted
  weights, optimizer and EMA. Calibrated cancellation restores original module
  identities and values, clears Parent context and permits successful retry.
* LoRA, FP32 ReLoRA, native Control, LoHa, LoKr and floating-base DoRA use converted
  Hybrid/biased-summary bases at scales2/16. Partitioned MNT2/GAS4 continuation,
  postmerge ReLoRA state, artifact application/unload and manager generation are
  exercised. These are selected products, not exhaustive dtype/feature coverage.
* Retired zero/frozen output-R sources retain archived refiner resize history.
  Actual INT8 ConvRot export uses width256 blocks with real quantized linears;
  global FP32 weights/biases and Parent tensors restore exactly and CPU generation
  works. This is artifact/runtime evidence, not quantization quality acceptance.

## UI and remaining work

The existing UI and OpenAPI describe both source forms, approximation losses,
retained Parent coordinates and fresh IO-owner moments. Defaults, request state,
observed-job cancellation and result/seed paths keep their existing contract.
UI source review, contract tests, type-check/build and browser results are
reported separately in the acceptance receipt.

Reversible source-grid conversion, exact source-run continuation across codec
conversion, learned vision/reference training, remaining method/dtype/refiner/
streaming products and official-weight GPU quality/performance remain pending.
Verification uses tiny CPU fixtures and local CPU subprocesses. No GPU query,
server lifecycle action, live browser acceptance or deployment is performed.

## Verification results

The twenty-suite CPU regression passed 484 cases. A final global/target subset
passed 162 cases after the small feature-grid reuse change; those reports cover
484 unique latest passing cases, including 101 new target-conversion cases.
This is not a separate 484-case invocation after that final change. The receipt
records both source snapshots and exact commands. No final failures, errors or
skips remain. The guarded runner compiles the 15 changed Python files, imports
the real API/trainer stack and asserts CUDA is uninitialized before and after.

A separate CPU probe measured corrected-summary feature-grid builds per normal
forward: two before the final reuse change, one afterward. Offline calibration
still independently captures complete teacher projections. This is a call-count
constraint, not a GPU speed/VRAM measurement.

All 90 selected frontend contract tests passed. Isolated type-check and production
build exited 0; UI source review covered defaults, request/operation state,
cancellation, source-format explanation and model/seed result paths. No browser
or live-server validation was performed. OpenAPI parses and whitespace checks
pass. Machine-readable acceptance, hashes and reproduction runner（非公開証跡）.
