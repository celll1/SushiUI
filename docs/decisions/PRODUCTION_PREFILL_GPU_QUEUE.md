# Production prefill grouped GPU queue

**Prepared requirements only: zero cases executed, no production pause/main merge authorized by this CPU stage.** Baseline `338624748`. Finish probe preparation and CPU dry runs before a separately authorized single GPU window. Use fresh protected weights/named optimizer/config/sample/YAML including CNN epsilon1e-10/194FP32 and current exact-path rating:general admission before any agent-operated image read.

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

Use the same original weights/942named moments and smallest sufficient general fixture. For startup workload equivalence, freeze the ordered item/bucket manifest and processed-pixel hashes. If 256-batch behavior needs a larger exposure list, derive repeated occurrences from that admitted fixture rather than reading unadmitted dataset pixels. Warm/cold conditions and random state must be declared; use matched iteration counts and repeated order alternation.

Record host summaries, CUDA events in the probe only, allocator peaks and whole-driver sampling separately. Include CPU RAM because one-image lookahead can hold two full source images. Keep all images/settings/source/logs and exact admission proof. Register every output/source/reference path before creation and refresh capacity after saves.

Keep one authorized pause window through any necessary implementation/validation iterations. After all gates pass, safely reconcile latest main, preserve owner changes, and resume the original full production dataset/config/sample/epsilon once. Confirm actual finite updates, correct source checkpoint/optimizer, 942 restored/0 fresh and unchanged params/sample/YAML. Subset updates are not production recovery. No scheduled continuation or lifecycle action is created by this queue.
