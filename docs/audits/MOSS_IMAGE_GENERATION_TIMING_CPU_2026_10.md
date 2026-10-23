# MOSS generation timing CPU audit — 2026-10-23

Source basis: main99e1957f9. The plan was committed first as0228022d7 on
`codex/moss-generation-performance`. run185 stays running throughout this stage;
no server, training start/stop/restart or GPU probe operation was sent.

See the [measurement contract and grouped GPU checklist](../guides/MOSS_IMAGE_GENERATION_PERFORMANCE.md)
and sanitized CPU receipt（非公開証跡）.

## Implemented

Request-local host timers and call counts cover conditioning/tokenization/Qwen,
component stage/park, actual positive/null/SLG/regional DiT forwards, codec calls,
final decode, pixel postprocessing, callbacks and cleanup. First/remaining calls
are separate. The existing generic actual metadata retains the complete report
through PNG/DB/gallery, and canonical text/denoise/decode timer aggregates remain
available to the existing frontend. No REST parameter, default or UI control was
added. No model computation, solver, seed or optimization default was changed.

The standalone probe exposes explicit CUDA events and existing compile/keep-hot
settings, plus model-load/generation/PNG-save time. Save time includes image hash
collection. CUDA event waits happen only during final collection, not through
device-wide synchronization at each sampling step. Nested timings overlap;
stream elapsed includes launch gaps/dependencies and is not kernel-only time.
CPU requests cannot create events even under the diagnostic scope.

## Verification

- New timing tests:17 passed. Real tiny txt2img/img2img/inpaint/outpaint outputs
  and PyTorch RNG state match the uninstrumented path. Tests cover exact CFG/
  solver forward counts, cancellation/hook cleanup, passthrough, ContextVar
  isolation, reused parameter dictionaries, shared aggregates and PNG metadata.
- CPU CUDA-event stand-ins validate deferred collection and failure bookkeeping
  only. They do not establish CUDA duration accuracy, stream coverage or speed.
- Selected regression command covers `moss_image_performance_test`,
  `moss_image_generation_backend_test`, `moss_image_keep_hot_test`,
  `moss_image_results_test`, `moss_image_generation_offload_test`,
  `moss_image_generation_compile_test`, `moss_image_generation_tiling_test` and
  `moss_image_reference_generation_test`, using pytest `--maxfail=0`.
  Result:272 pass,2 fail,1 skip, exit1. The17 new cases are included in272.
- Both failures are existing `test_saved_aligned_codec_streaming[txt|mask]`:
  the saved aligned-codec training fixture raises `Disabled output noise requires
  target-channel Gaussian IO`. The exact two cases also fail on unchanged
  main99e1957f9 before generation; the baseline run exits1. No failure or skip
  is counted as a pass, and that unrelated codec contract was not relaxed.
- The skipped case is `test_physical_cpu_inductor_forward_and_restore`, whose
  installed-C++-toolchain test requires an explicit opt-in. Mocked/AOT compile
  lifecycle tests are not evidence that this physical Inductor case ran.
- Changed Python files compile and real API/BaseTrainer imports complete with
  narrow CUDA stubs; the runner asserts CUDA remains uninitialized before/after
  pytest. The standalone probe `--help` exits0 without loading a model.
- Installed-dependency frontend type-check passes with0 diagnostics in an
  isolated copy. Canonical `npm run test:contracts`:65 pass, exit0. Metadata
  defaults/types/persistence were reviewed; no frontend source or submit/state
  change was needed. Production build and browser operation were not run here.

Initial test-fixture operation labels and local dependency-link setup were
corrected before the final runs. Their failed diagnostic logs are kept locally.
The final full-suite failure boundary is the two baseline codec fixtures above.

## GPU boundary

No physical GPU or official-weight speed result is claimed. The guide lists
instrumentation overhead, stage attribution, resident cold/warm, compile cold/
warm, attention, ConvRot/BF16, Qwen fast-kernel availability and approximate
cache/step-quality checks. Same-process repeated-run and BF16 materialization
preparation remain explicit gates before a consolidated GPU window. No packages
were installed and no official-weight copy was created during this stage.
