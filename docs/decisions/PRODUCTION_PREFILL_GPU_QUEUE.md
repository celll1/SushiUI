# Production prefill grouped GPU queue

**Zero CUDA cases executed; no production pause/main merge in this CPU stage.** Baseline `338624748`. Dedicated executable tools and CPU dry runs are documented in [PRODUCTION_PREFILL_PROBES](../guides/PRODUCTION_PREFILL_PROBES.md), with [preparation acceptance](../audits/PRODUCTION_PREFILL_PROBE_PREP_2026_10_25.md). Use fresh protected weights/named optimizer/config/sample/YAML including CNN epsilon1e-10/194FP32 and current exact-path rating:general admission before any agent-operated image read.

| Cases | Purpose | Required evidence |
|---|---|---|
| 1 | Committed baseline shared Anima prefill | Identical small ordered fixture with repeated sources, portrait/landscape buckets and original scalar encode order; record full prefill, first update, allocator/driver/RAM peaks and exact initial state. |
| 2 | Candidate telemetry only | Disable lookahead and host fingerprint through probe-local monkeypatches. Measure logging overhead and compare counts/target pixels, inputs, posterior samples, RNG, loss and first finite updates. |
| 3 | Candidate decode only | Keep original actual-pixel key. Measure decode worker/wait, CPU preprocessing, memory, order, per-source errors and cleanup; no sampled-latent deduplication. |
| 4 | Candidate FP32 host key only | Keep synchronous decode. Compare every old D2H-derived key against the host key for the exact tensor/view; record avoided copies, hit/miss/forward counts, upload/key costs and payload/RNG equality. |
| 5 | Combined candidate | Same workload/settings, repeated alternating quiet timing against baseline. Compare whole prefill/first-update and all numerical gates, not a sum of overlapping host phases. |
| 6 | Physical upload/key/cleanup microcases | NCHW and channels-last strides, 4D/single-frame views, aliases/in-place mutation/replacement, CPU/BF16/native-argument fallback, weak-reference release and ordered decoder failure/cancellation. Verify GPU memory release after all references/library pools are released. |
| 7 | Shared SD/SDXL CUDA ownership fixture | Real shared encode/residency wiring with a bounded synthetic codec and trained-TE2 latent-only ownership. Success/error/cancel, source metadata/pixel equality, original moment devices/values and next finite update. This is not official SDXL/Flux quality acceptance. |
| Conditional repeat | Old/old only if independent backward results differ | Require matching initial state/input/RNG/loss; calibrate all learned tensor errors against old/old2× with the existing max1e-7/RMS1e-9 floors. Raw INT8 optimizer codes are not dequantized numerical error. |

The existing `probe_training_startup_gpu.py` baseline overlay replaces `train` and count helpers only. It is **insufficient unchanged for this candidate**, because `encode_image` and `encoder_reuse` also changed. A future probe must bind the complete committed baseline encode path/cache helpers, or run the actual baseline checkout. Verify CPU constructor admission and source SHA for each variant before stopping production. Preserve all original failed attempts; do not reuse old stop/start receipts or the deleted numerical reference.

The dedicated `probe_prefill_gpu.py` now supplies that complete binding through
an optional extension, while preserving the historical harness path. The seven
categories expand to13 fixed subprocesses (five diagnostic profiles, three
alternating quiet baseline/combined pairs, microcases, ownership) and at most one
conditional old/old calibration. Only quiet repetitions supply speed medians.
No physical result is claimed by the preparation's CPU dry runs.

Use the same original weights/942named moments and smallest sufficient general fixture. For startup workload equivalence, freeze the ordered item/bucket manifest and processed-pixel hashes. If 256-batch behavior needs a larger exposure list, derive repeated occurrences from that admitted fixture rather than reading unadmitted dataset pixels. Warm/cold conditions and random state must be declared; use matched iteration counts and repeated order alternation.

Record host summaries, CUDA events in the probe only, allocator peaks and whole-driver sampling separately. Include CPU RAM because one-image lookahead can hold two full source images. Keep all images/settings/source/logs and exact admission proof. Register every output/source/reference path before creation and refresh capacity after saves.

Keep one authorized pause window through any necessary implementation/validation iterations. After all gates pass, safely reconcile latest main, preserve owner changes, and resume the original full production dataset/config/sample/epsilon once. Confirm actual finite updates, correct source checkpoint/optimizer, 942 restored/0 fresh and unchanged params/sample/YAML. Subset updates are not production recovery. No scheduled continuation or lifecycle action is created by this queue.

## Subsequent physical acceptance

[2026-10-26 GPU監査](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md) records the authorized combined window. An unchanged-baseline control and three deterministic causal controls were added only after the original numerical guard failed. The original failure remains explicit. The initial step90923 upload was a separate manual SDK operation; no fixed-step rule was added to training.

Completion: product commit `6f4b54d51` was integrated into main; run185 resumed
from step90923 with the original full dataset, CNN epsilon=1e-10 and 942 named
optimizer states (0 fresh). Actual update step90934 was verified. The separate
manual initial upload was replaced by the natural periodic step91000 upload,
with training at step91179, keep1 and main history1. No fixed-step training
exception or upload content copy was added. Final source-bound results and
numerical limits are in the audit above.
