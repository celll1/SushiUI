# MOSS legacy spatial input to clean-head migration

Date: 2026-10-19. Baseline: `b01fc55d` on `codex/moss-image`.

## Delivered boundary

The existing offline CLI and `POST /api/v1/training/runs/{id}/native-io`
`output_prediction=sample` now accept calibrated legacy spatial velocity IO
without Parent. Flat, residual, gated and hybrid layouts are supported. The
manifest, explicit ridge, independent validation and fresh optimizer requirements
are unchanged. No API parameter or default is added.

Before fitting q, the conversion folds the complete source spatial input
operator into target-width input IO. Central coefficients, halos, clean bias,
Gaussian estimated-noise terms and full-canvas global summaries are retained.
This is the existing target-channel exact input fold, not the plain-codec
central approximation. The source teacher's physical velocity is therefore
preserved before output fitting. Output fitting remains an approximate
initialization, not an image-quality acceptance result.

Global summary projections can carry both an original constant Linear bias
and the separately clocked `(1-sigma)*input_bias`. They must not be collapsed
into a single time-scaled term during corrected execution. A later plain-codec
central seed sums the two offsets at sigma0. Legacy plain seeds also retain
existing constant projection bias and the folded clean affine offset.

The transaction retains hidden/body parameter identities, learned rewiring,
global summary output/query owners and RNG state. Rollback restores original
module references, config/topology objects, IO coefficients and codec identity
cache, including equal-channel folds that reuse original Linear parameters.

`moss_clean_io_migration.source_input_conversion` records source/target configs
and topologies, channel geometry, the full-spatial input operator and original
global bias policy. Receipt reading rejects malformed declarations, channel
mismatches, hidden-model changes and dropped topology. Normal restoration binds
the target configuration to the saved model. Generation provenance and later
Full saves retain this initialization evidence.

## Verification

CPU-only guards disable the CUDA initialization triggers and assert that CUDA
remains uninitialized after real API/trainer imports and test execution. Tests
use production modules with small synthetic model/codec packages.

- Exact before/after physical velocity at sigma0/1, growing/shrinking/equal
  channels, ordinary/Gaussian input, all four layouts, with and without constant
  global biases; retained hidden values/owners and RNG.
- Cancellation during teacher capture, ridge fit and held-out validation;
  original modules, parameter identities/values, config/topology and predictions
  are restored exactly.
- Real checkpoint export/reload, generation and new Full updates for all four
  layouts; source file SHA remains unchanged.
- A saved biased global summary retains both correction components after clean
  fitting and normal loading; a width256 model is actually exported as INT8 ConvRot, retains the floating time head and complete biased-summary state, and generates through the normal CPU pipeline.
- Public CPU subprocess completion, CUDA-false receipt and legacy source SHA;
  Parent/refiner source errors refuse before launching a worker (HTTP400).
- Full MNT2/GAS2 pending-gradient continuation reuses the real clean acceptance
  test against a legacy-derived artifact, including generation/PNG provenance.
- Existing clean samplers, LoRA variants, ReLoRA, Control, x0 refiners,
  partition/EMA/Qwen composition and actual INT8 ConvRot export are regression
  checks, not newly expanded official-weight acceptance.

Frontend types/defaults/state/API request fields and liveness/cancel/error paths
are unchanged; source review confirms the new source-boundary description agrees
with OpenAPI and server validation. The frontend contract suite passes 27/27.
Isolated TypeScript checking and production build both return exit0 in
`<PRIVATE_PATH>`.
An initial contract command used a nonexistent scripts path; rerunning the actual
`frontend/tests/moss-native-io.test.cjs` completed successfully. Browser operation
is not claimed.

Final reports contain **226 passing CPU cases** (59 new legacy cases and 167 existing compatibility cases), with no failures or skips in those reports. All 10 changed Python files compile and the production imports complete without CUDA initialization. CPU report counts and immutable frontend hashes are recorded in
data/moss_clean_io_legacy_cpu_2026-10.json（非公開証跡）.
The regenerated implementation table remains 408 top-level defaults / 448 rows.

## Follow-up and remaining work

The legacy Parent source boundary below was closed by the full spatial input port in [MOSS_IMAGE_CLEAN_IO_PARENT_SPATIAL_2026_10.md](MOSS_IMAGE_CLEAN_IO_PARENT_SPATIAL_2026_10.md). The following paragraph records the earlier boundary.

Legacy Parent clean conversion is explicitly refused: its fine-input path sees
the old mapped channels and needs complete spatial/noise folding. Reusing the
plain central fine-input approximation would silently lose learned corrections.
Target-channel Parent clean conversion from the preceding implementation remains
supported. Native-no-bridge/plain clean sources, velocity-refiner transfer,
shared optimizer warmstart, learned vision/reference training, remaining option
cross-products and official-weight GPU quality/speed/memory remain pending.

Main still resolves to `3aea3aff79bb792f2b950b20ee2a25888b9f9ae0` (native VAE
channel initialization). Its clean-head direction was adapted in the preceding
commit; this change extends the legacy input boundary without importing unrelated
main changes. GPU verification is deferred at the owner's request.
