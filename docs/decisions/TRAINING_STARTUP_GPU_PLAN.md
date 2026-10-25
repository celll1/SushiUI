# Training startup GPU execution plan

Baseline is `a392d4d15`; the candidate extends `d38f1ed18`. Complete one authorized GPU window, then restore run185 once with original full data/config/sample, CNN epsilon 1e-10, all 942 named optimizer states and actual finite updates.

1. Protect the fresh stopped checkpoint/moments/state and exact API/YAML/sample bytes. Keep hardlinked original files in an inventoried source directory. Do not adopt probe weights or altered data.
2. Run matched baseline/candidate small GPU jobs using eight currently metadata-admitted general images, the same production Hybrid U-Net/CNN weights and named moments. These are dedicated initialized training probes: data counters are fresh, warmup zero, resolution 1024 and prefill intervals two. They do not impersonate strict full-dataset production resume. Compare initial/final tensors, optimizer state, input/RNG hashes, finite updates, startup wall time and peak allocator/driver VRAM. If CUDA updates differ, calibrate with an additional bounded old/old comparison in this same window.
3. Run baseline/candidate full-154304-metadata initializations with original 20 epochs, source checkpoint, original data order/admission and named restoration. Stop at the first pixel-prefill boundary before any unadmitted image is opened. Use frozen raw cache contents and main tag tables for both. This measures full metadata/plan/restore cost, not whole full-data GPU training.
4. Review exactness, failures and source/API compatibility. Commit accepted changes, preserve concurrent main history and owner files, then ff-only integrate if safe. Worker-only code and unchanged API defaults do not require backend restart.
5. Resume original production once; measure its actual complete startup/prefill/first updates, verify the protected source and 942 restored/0 fresh plus 194 FP32 CNN tensors. This is the full original-data recovery gate; subset updates cannot replace it.

All probe training writes target isolated output. Training DB writes are stubbed, dataset DB is query-only, and image opening is guarded against current general admissions. GPU trials require explicit --execute and stopped-owner guards. Preserve config/source/log/PNG and every failure/retry receipt. Record GPU timing scope, diagnostics overhead and nondeterminism limits honestly.

The separately authorized 5.18 GiB cleanup uses the exact fresh manifest, preserves external files by hash and archives build source/config/log/images before deletion. Do not broaden that authorization to new GPU outputs or protected production weights.

The initial subset pair has identical inputs/RNG and forward losses but different final hashes. Calibrate with bounded baseline/candidate/baseline subset repeats in the same stopped window. Save one final model as a reference, compare every tensor numerically, require maximum absolute error <= max(1e-7, twice old/old error) and RMS <= max(1e-9, twice old/old RMS), and retain all results. These checks do not claim bitwise CUDA trajectories. Serialization/comparison occurs after the startup timer ends.

## Completed acceptance

The fixed four cases and three numerical calibration cases passed. Original production resumed once with its full dataset/config/sample and named optimizer, then produced finite actual updates. Source/main integration, timing scopes, VRAM and numerical limits are recorded in the [GPU audit](../audits/TRAINING_STARTUP_GPU_2026_10_25.md). No probe configuration or learned probe payload was adopted in production.
