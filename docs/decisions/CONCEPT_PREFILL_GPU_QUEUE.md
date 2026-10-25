# Concept preview / prefill grouped GPU acceptance queue

The owner has authorized the grouped GPU stage, one run185 pause window, safe main integration and original-setting recovery. Baseline is `089611e5ff6825ab9c7caf71f1a1f0ef19e96465`. The prior 7.4-minute production restart is historical evidence for that baseline, not this candidate's measured result. Actual results will be recorded separately from the completed CPU audit.

| Cases | Owner / purpose | Required observations |
|---|---|---|
| 1–2 | Baseline/candidate full metadata with original 20 epochs | Fresh identical scalar snapshot/tag tables; exact counts, seed/RNG, admission, 942 named moments; wall/CPU by phase; stop before unadmitted pixels. |
| 3–4 | Baseline/candidate run185 Hybrid U-Net/CNN with both swap prefills | Fresh protected weights/moments, same small general-only fixture, CNN eps=1e-10 / 194 FP32 tensors. Time first update and encoder/transfer phases, count actual model/state round trips, peak allocator/driver VRAM, compare inputs/posteriors/RNG/loss/updates. |
| 5–6 | Candidate text-only and latent-only prefill | Preserve independent path device/state restoration and first finite update; same total encoding order and no additional residency overlap. |
| 7 | Synthetic SDXL paired-encoder ownership with two main optimizer groups and a second-encoder optimizer | Combined frozen-text prefill and latent-only prefill with resident trained TE2, each success/cancel/encode-failure. Trained TE uses the live path, so it is not combined with cached text prefill. Restore original moment devices/values and main residency; release all references and confirm allocator release. This is not official SDXL quality or speed acceptance. |
| Conditional 8 | Old/old CUDA repeat only if case 3/4 final hashes differ | Calibrate all learned weight tensor errors, retain optimizer/input hashes and loss components. Require max absolute error ≤ max(1e-7, twice old/old max) and RMS ≤ max(1e-9, twice old/old RMS), with matching initial state/inputs/RNG/loss components. Do not treat nonlinear CUDA trajectories as bitwise equal. |

Run these in one future authorized pause window, with implementation/validation iterations inside that window. Before any artifact write register its path in the common inventory. Protect a **fresh** latest production checkpoint/optimizer/state plus original params/sample/YAML; the old 71865 evidence and the deleted numerical comparison model are not a current restart source. Recheck current rating:general plus exact paths before any agent acceptance image read. Keep full-metadata work pixel-free.

The prepared probe accepts `--baseline 089611e5f` and defaults to CPU dry run. Its baseline replaces both the complete planner and the count helpers, and retains a single count timing decorator when the baseline already has instrumentation. `--execute` still requires an idle production owner and protected source evidence. Do not reuse old lifecycle scripts, old stop/start receipts or overwrite failed attempts.

```powershell
venv/Scripts/python.exe tools/probe_training_startup_gpu.py --baseline 089611e5f --variant baseline --case subset --owner-root <MAIN> --evidence <FRESH_EVIDENCE> --output <FRESH_BASELINE_OUTPUT>
venv/Scripts/python.exe tools/probe_training_startup_gpu.py --baseline 089611e5f --variant candidate --case subset --owner-root <MAIN> --evidence <FRESH_EVIDENCE> --output <FRESH_CANDIDATE_OUTPUT>
```

The commands above are constructor preflights, not CUDA acceptance. Actual execution adds `--execute` only after fresh production protection/stop gates. Case 5 uses `--prefill text` with an isolated latent disk cache. Case 6 uses `--prefill latent` with live per-exposure text: concept multiplication refuses text disk caching, and that guard is retained. Case 7 uses `tools/probe_initial_prefill_residency.py`. All default to CPU. The supervisor retains each attempt and never resumes production after a failed case. Transfer/encode diagnostics are recorded separately and subtracted from host timing; their GPU counters remain allocator peaks, not whole-driver measurements.

Record the new `initial_encoder_prefill` parent span as inclusive of main/optimizer parking and restoration. Its text/latent children overlap with that parent and should not be summed with it. Separate host time from CUDA-event/kernel time and whole-driver sampling from allocator peaks. Compare cold/warm cache conditions explicitly.

Only after the group passes should a safe main integration be considered. Resume production once with its original full dataset/config/sample, named optimizer and persisted CNN epsilon 1e-10. Confirm at least two real finite updates there; subset-only updates do not prove restoration. Use phase/progress-based scheduled follow-up only if separately authorized; no new automation is created by this document.

## Completed GPU gates

The seven cases and conditional old/old repeat passed. The invalid first latent-only derived configuration was preserved as a failed attempt, corrected to live text without weakening admission, and rerun into a fresh output. All probe children exited. Main integration and original full-data production recovery passed: step 73006, finite loss, 942 restored / 0 fresh, unchanged params/sample/YAML and CNN epsilon 1e-10 / 194 FP32 tensors. Exact data/counts/input/encoder RNG, bounded CUDA weight differences and the 325.797-second first production update are recorded in the [GPU audit](../audits/CONCEPT_PREFILL_GPU_2026_10_25.md).
