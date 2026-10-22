# MOSS native target-channel IO

Date: 2026-10-19. Branch: `codex/moss-image`.
Shared main changes through `47ab26d1` were merged in `6cb15d40` before this port.

## Implementation table

| Surface | Implemented behavior | CPU evidence / boundary |
|---|---|---|
| `vae_swap_channel_policy` | Fresh paired MOSS Full swaps select target-width IO under auto/target; legacy remains explicit | Growing, shrinking and equal channel counts; saved declarations restore without implicit conversion |
| Input projection | Fold the calibrated conv3 map into native channel-outer patch2 weights, halo, bias and estimated-noise coefficients | Independent full-model output and unchanged-trunk gradient comparison against the legacy function; native input bias retained |
| Output projection | Target-width center head plus eight spatial heads, bias and learned estimated-noise correction | Channel-outer output ordering, native modulated final features and boundary padding; no old-width activation/output route remains |
| Parent grids | Every spatial head uses the center head's fine features and phase readout | Factors2/3 with nonzero local features/phases and a shifted-center oracle; shared parent/U-Net/hybrid regression |
| Calibration | Allocate native IO/halo/global Parameters before optimizer construction; fill in place | Preallocated coefficient and existing global-summary identity checks, actual paired pixel calibration, saved/reloaded Full and exact continuation |
| EMA initialization | Copy fitted IO/correction/summary values into fresh FP32 EMA shadows after calibration | Actual Full calibration checks exact selected-shadow equality and unchanged other shadows; started EMA refuses before calibration |
| Full-canvas summary | Fold existing key/value/query maps into target centers, halos, bias and noise coefficients | Nonzero existing summary function preservation; actual Full/LoRA/ReLoRA/Control train/resume/artifact replay, plus strict saved-codec layout checks |
| Partition input | Compute halo and estimated noise on the actual full external canvas, then select the tile | Independent conv/bias/noise oracle, full-canvas prior spy and shared estimate reuse by summaries/readout; conservative codec halo2 |
| `vae_swap_io_lr_factor` | Scale both native packed IO projections and target input/output spatial halos | Complete/disjoint optimizer membership; actual factory input, scheduler base rates and saved/resumed rates |
| `vae_swap_bridge_lr_factor` | Scale legacy bridge parameters or target biases/noise corrections | Same optimizer/scheduler proof; positive finite <=1000 validation before loading, shared defaults unchanged |
| Continuation | Bind layout and both effective codec LR factors for Full runs | Missing/different codec optimizer policy refuses before training; ordinary/MNT/GAS and four-method inherited source continuation |
| Artifacts | Persist target declaration and all coefficients; preserve FP32 noise/prior tensors through export/load/dtype moves | Embedded/locator codecs, packed-source opt-in, strict identity/calibration/nonfinite/missing coefficient checks, actual generation without the old native VAE |
| Generation metadata | Effective codec layout, VAE/backbone/packed channels and pixel strides are recorded alongside actual generation | Trained target-codec generation and saved PNG readback; native nonaligned sources report no swap layout |
| Public settings | API/OpenAPI/SSOT/YAML and schema-based UI selection; IO/correction controls visible for MOSS | Node preset/edit/request transport and TSX syntax; owner semantic build/typecheck/browser pending |

## Function and ownership

For raw target state x, the legacy input was A*x plus its time-scaled bias and
estimated-noise correction. MOSS's channel-outer patch matrix E composes with A:
the center patch becomes the native weight, and its surrounding coefficients
become a stride2 halo convolution. The native projection bias is retained.
The calibrated output map B similarly composes with the modulated final linear
features in channel-outer order. The center head and eight shifted heads share
the parent fine-grid projection/readout, including its learned phase features.

The target codec owns external C/H/W, and native IO width is exactly 4*C for
MOSS's 2x2 packing; hidden DiT width D is retained. Target Parameters are freely
trainable. Their initialized function and unchanged-trunk Jacobian match the
legacy function within FP32 reorder tolerances. This provides a different IO
parameterization and capacity; it does not prove learned detail improvement.

Existing full-canvas key/value/query projections are consumers of source latent
coordinates too, so they are composed with A rather than truncated or merely
relabelled. Their centers retain coordinate columns; halos/bias/noise terms use
the full current native target canvas and current sigma. Saved global payloads
declare the coefficient layout and retain the existing source/codec checks.
Fresh summaries created after a swap already consume native target coordinates.
Legacy summary queries retain their local-only projection path.

Temporary original IO weights, the original summary module and the old VAE are
released after calibration. The original summary is not registered on the new
module tree or written into artifacts. Gaussian correction coefficients and
noise-prior state retain FP32 storage across output dtype export and runtime
moves. Fresh EMA shadows are synchronized to the fitted native IO, correction
and summary Parameters; other shadows are unchanged. An already started EMA
initializer is refused before any fresh calibration. Other coefficients follow the requested storage/compute precision.

The two codec learning-rate factors were previously not consumed by MOSS Full
optimizer groups. They now apply to both new target and legacy model layouts.
This changes the optimizer group layout and effective rates, so a versioned
codec optimizer policy binds continuation. Historical codec optimizer states
without this policy require a fresh run; their saved model weights still load
and generate, and can seed a new run. Changing the factors during exact resume
also requires a fresh run. Native noncodec runs and frozen inherited adapter
optimizer groups retain their existing behavior.

## Verification and remaining work

The CPU receipt（非公開証跡） records final
accepted logs, unique test nodes, source hashes and static checks. Focused tests
pass 64 cases and regression passes 280: 344 distinct CPU cases, with no skips.
Both process handles returned exit code0. Eighteen changed/new Python files
compile and all twelve changed production modules import with CUDA untouched.
Seventy-eight Node contracts and changed TSX syntax checks pass. Focused port
coverage includes 29 new cases and 16 existing actual VAE-swap cases, plus the existing generation
backend suite. The final focused run also verifies the metadata-only pipeline addition and
EMA-only initialization follow-up after the broad mathematical/optimizer
regression completed. Codec LR policy is inactive for Full caption/Qwen-only
runs that freeze the DiT. Independent
FP32 output comparisons use atol/rtol2e-5; unchanged-trunk gradients use
atol2e-6/rtol3e-4. Parent shifted-center output and FP32 coefficient preservation
have exact or 1e-6 checks. Noise/time, model and optimizer continuation use the
existing independent replay oracles, not successful return codes alone.

Actual Full constructor/setup and configured scheduler snapshots verify custom
IO factor7 and correction factor3 before and after resume. A trained source
summary is present before paired calibration in the four-method integration
matrix. Artifact output comparisons follow the existing 4e-4/1e-3 reduced-
precision acceptance where applicable. The source identity test hashes stored
coefficients before requested runtime dtype conversion.

Legacy-structure negative tests were updated to remove/corrupt the actual new
halo, calibrated flag or output bias when the checkpoint declares target IO.
Exposure-noise rejection now also accepts the stronger target-declaration guard
before any component loading. Assertions still require failure, finite values,
parameter identity, full state/key ownership and independent output/gradient
comparisons; no unsupported case is silently skipped.

Backend files pass explicit py_compile and real imports with CUDA uninitialized.
Public defaults and descriptions agree across API/OpenAPI/SSOT. Static UI review
covers schema defaults, method/source gating, policy/factor editing, clearing,
request/preset transport, existing submission/error/cancellation and generation
operation routes. No server or GPU workload was started. Frontend build,
semantic typecheck and browser acceptance remain owner work.

Tiny CPU components and selected BF16/mixed regression paths establish wiring
and numerical/continuation behavior. Official-size GPU convergence, image detail,
VRAM, throughput, CUDA transfers, all dtype/objective/optimizer combinations and
other unexhausted option cross-products remain unaccepted. CPU tests are not a
claim of training quality or performance improvement.

The census is 407 top-level defaults /447 rows after main's new channel policy,
with eight conditional VAE-swap rows, 39 shared/unexhausted rows and seven
pending/refused vision/reference controls. Other conditional rows retain their
sub-boundaries, including Full/ReLoRA/Control FP8. The full goal remains active.
