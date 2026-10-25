# Production prefill analysis and CPU candidate plan

Baseline `3386247486c1b624384336a447656aa2e3fd8eab`. Work in a new `codex/production-prefill-analysis` worktree. Keep run185 running; no lifecycle POST, GPU execution, backend restart or main merge in this CPU stage. Preserve persisted CNN epsilon 1e-10, production params/sample/YAML and owner changes.

## Evidence and questions

The previous production startup encoded 497 text/latent occurrences; the latest encoded623. Initial VAE cache misses rose219→254, hits278→369. Logical latent buffers held220→254 sources. Inclusive latent spans rose91.468→123.691 seconds; the newer combined prefill parent took148.169 seconds. The old text/latent scopes owned two main/state round trips, while the new parent owns one. Compare equal boundaries and normalize occurrence/unique/geometry work before assigning a regression to code. Large cumulative eviction counts do not establish VAE cache thrashing when misses match unique work.

1. Extract only the startup prefix of the two retained production logs and preserve original source/settings and current running-state proof. Report exact observed counts and per-occurrence time; separate unmeasured image/bucket/I/O/kernel differences from established causes. Agent image inspection remains current rating:general plus exact path only; this stage needs no real image pixels.
2. Add bounded, host-only startup workload summaries for item/source/target-pixel counts, decode/wait, preprocessing, tensor staging, cache identity/hash/lookup, raw encode and result copy. Reuse the existing startup timing owner. Emit aggregate counts and times without paths/captions, CUDA synchronization or tensor telemetry. Explain overlap and GPU-wait boundaries.
3. Implement a shared one-image-ahead CPU decode iterator for ordinary file-backed initial image prefill. Keep preprocessing, crop RNG, scalar encoder order, posterior sampling and buffer writes on the consumer. Preserve PIL modes/metadata, ordered failures, bounded ownership and cancellation cleanup. Online bytes, video and native/reference owners keep their existing paths. CPU fixtures must exercise fallback, errors, early close and memory/reference release.
4. Remove eligible FP32 processed-input GPU→CPU key copies by binding a host fingerprint to the exact uploaded tensor and its value-preserving singleton views. Preserve the existing posterior cache, full producer invalidation, actual input shape/dtype and per-call sampling. Mutated/replaced inputs, dtype conversions or unsupported transforms fall back to the existing actual-pixel digest. No filename/mtime cache keys, sampled-noise cache or producer invalidation bypass.

## Validation and ownership

Commit this plan before backend edits. Use repo venv, changed-file py_compile and CUDA-stubbed real imports. Register CPU fixture/output paths before writing. Verify actual trainer integration plus synthetic JPEG/PNG/alpha/palette pixels, geometry/micro-conditioning, RNG and posterior/next-update equivalence. Review shared and native owners rather than promising all-architecture GPU acceptance. Frontend/API/default source should remain unchanged; use prior identical frontend evidence and type-check if appropriate.

Measure CPU hashing and decode overlap separately with explicit synthetic fixtures and repeated alternating baselines. Such results are not measured GPU speedups. Publish implementation ownership/reasons, causal evidence, CPU results, errors and a finite GPU queue before any future main adoption. Future GPU acceptance should use a minimal current-general fixture from fresh identical production weights/moments, matched geometry, baseline/candidate/fallback, VRAM and exact inputs/RNG/output checks, one grouped pause window and original full-data production recovery if separately authorized.

## Authorized cleanup

Delete only the two previously proposed derived numerical references (~12.03GiB), after fresh resolved-path/SHA/process/dependency checks. Preserve every other setting/source/log/image/cache/receipt and protected production source. Record exact bytes and preservation hashes in ignored local evidence and refresh the shared inventory. Any new derived CPU outputs require a separate future deletion authorization.

## CPU stage completed

Plan commit `ff26db4b7` precedes implementation `110b07207` and text-timing
completion `8b0ed61a7`. The final CPU stage
passed 377 regression tests and 65 focused tests (overlapping), including 12
comparisons against the actual baseline `encode_image`. Real imports left CUDA
uninitialized. Synthetic decode timing is a CPU-only result. The authorized two
reference files were deleted with 68 other files preserved by hash; production
continued with unchanged params/sample/YAML and CNN epsilon 1e-10.

See the [implementation ownership](../guides/PRODUCTION_PREFILL_ANALYSIS.md),
[CPU audit](../audits/PRODUCTION_PREFILL_CPU_2026_10_25.md) and
[finite GPU queue](PRODUCTION_PREFILL_GPU_QUEUE.md). No GPU test, production
pause, server restart or main merge was performed in this stage.
