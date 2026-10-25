# Production prefill executable acceptance preparation

Start from CPU candidate `81aea5e7e` on `codex/production-prefill-analysis`.
Keep run185 on main with its original full data, CNN epsilon 1e-10 and named
optimizer state. This preparation does not pause production, execute CUDA,
restart servers, merge main or schedule future execution.

1. Extend the existing isolated startup harness through optional probe hooks;
   preserve historical callers. Bind committed baseline `338624748` methods
   (`train`, image and caption encode) to the committed encoder-reuse module.
   Record complete refs, method/dependency hashes and profile flags. Restore
   process-local patches even on errors. Reject incompatible baseline sources.
2. Provide five Anima profiles: baseline, telemetry only, decode only, FP32
   input key only and combined. Detailed passes compare initial weights/moments,
   ordered encoded payloads, CPU/CUDA/Python RNG, train inputs, losses and all
   final weight tensors. Quiet alternating repeats omit heavy payload hashing;
   retain genuine raw first-update/prefill wall times. Diagnostics and quiet
   timings must never be pooled into one speed estimate.
3. Record host operation summaries, asynchronous stream-span CUDA events,
   allocator peaks, whole-driver samples and host RSS separately. CUDA event
   spans include idle/enqueue gaps and are not summed into kernel time. Wait
   for event results after the measured run. Synthetic upload-key microcases
   and existing shared SDXL ownership probe cover fallback/cancel/release.
4. Build a sequential, dry-run-by-default batch planner and finite collector.
   Preserve fresh output directories/failures, require source/fixture/state
   agreement, named942/0 and epsilon194 evidence for physical admission, and
   refuse execution while training/generation is active. No lifecycle POSTs.
   Seven categories contain five detailed profiles, three quiet alternating
   baseline/combined pairs, microcases and ownership; old/old calibration is
   conditional when independent backward differs. Do not add other GPU trials.
5. CPU-verify all switches and restoration through actual synthetic encode and
   prefill paths, CLI admission without models/pixels, malformed/missing receipts,
   nonfinite values, baseline/source mismatches, parity gates and quiet timing
   aggregation. Use repo venv, py_compile and CUDA-stubbed real imports. Register
   fixtures/evidence/output roots before writes; preserve existing evidence.

Publish commands, JSON/Markdown output contracts and CPU results. Distinguish
synthetic tests from physical acceptance; prepared commands are not executed
GPU evidence. A later authorized GPU window must protect fresh weights/moments
and current general-only fixture metadata, keep one pause across iterations,
then resume original full production settings and verify finite real updates.

## CPU preparation completed

Plan `72d2398e1` precedes implementation `d9174e0c2`. CPU regression116 passed;
the committed source passed five constructor profiles, a quiet constructor,
five synthetic microcases and six shared-ownership cases. Actual API idleness
guard refused the running production job through GET only. The collector also
refused the CPU batch as physical GPU evidence. Mutable metadata SHA rejection
and the explicit eight-item scalar refresh are retained in local history.

[Implementation/commands](../guides/PRODUCTION_PREFILL_PROBES.md) and
[acceptance receipt](../audits/PRODUCTION_PREFILL_PROBE_PREP_2026_10_25.md)
record completed CPU work and remaining physical limits. CUDA execution,
production lifecycle and main adoption remain outside this preparation.
