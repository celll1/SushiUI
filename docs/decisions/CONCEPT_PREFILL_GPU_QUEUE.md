# Concept preview / prefill grouped GPU acceptance queue

CPU stage only: **no GPU case has run, no production pause or main merge is authorized by this queue**. Baseline is `089611e5ff6825ab9c7caf71f1a1f0ef19e96465`. The prior 7.4-minute production restart is historical evidence for that baseline, not this candidate's measured result.

| Cases | Owner / purpose | Required observations |
|---|---|---|
| 1–2 | Baseline/candidate full metadata with original 20 epochs | Fresh identical scalar snapshot/tag tables; exact counts, seed/RNG, admission, 942 named moments; wall/CPU by phase; stop before unadmitted pixels. |
| 3–4 | Baseline/candidate run185 Hybrid U-Net/CNN with both swap prefills | Fresh protected weights/moments, same small general-only fixture, CNN eps=1e-10 / 194 FP32 tensors. Time first update and encoder/transfer phases, count actual model/state round trips, peak allocator/driver VRAM, compare inputs/posteriors/RNG/loss/updates. |
| 5–6 | Candidate text-only and latent-only prefill | Preserve independent path device/state restoration and first finite update; same total encoding order and no additional residency overlap. |
| 7 | Tiny SDXL shared prefill, including trained second text encoder and fused optimizer state | Success plus bounded cancellation/encode-failure subtests. Restore original devices/state, release encoder/model references and confirm allocator release; record expected failure history. |
| Conditional 8 | Old/old CUDA repeat only if case 3/4 final hashes differ | Calibrate all learned weight tensor errors, retain optimizer/input hashes and loss components. Require max absolute error ≤ max(1e-7, twice old/old max) and RMS ≤ max(1e-9, twice old/old RMS), with matching initial state/inputs/RNG/loss components. Do not treat nonlinear CUDA trajectories as bitwise equal. |

Run these in one future authorized pause window, with implementation/validation iterations inside that window. Before any artifact write register its path in the common inventory. Protect a **fresh** latest production checkpoint/optimizer/state plus original params/sample/YAML; the old 71865 evidence and the deleted numerical comparison model are not a current restart source. Recheck current rating:general plus exact paths before any agent acceptance image read. Keep full-metadata work pixel-free.

The prepared probe accepts `--baseline 089611e5f` and defaults to CPU dry run. Its baseline replaces both the complete planner and the count helpers, and retains a single count timing decorator when the baseline already has instrumentation. `--execute` still requires an idle production owner and protected source evidence. Do not reuse old lifecycle scripts, old stop/start receipts or overwrite failed attempts.

```powershell
venv/Scripts/python.exe tools/probe_training_startup_gpu.py --baseline 089611e5f --variant baseline --case subset --owner-root <MAIN> --evidence <FRESH_EVIDENCE> --output <FRESH_BASELINE_OUTPUT>
venv/Scripts/python.exe tools/probe_training_startup_gpu.py --baseline 089611e5f --variant candidate --case subset --owner-root <MAIN> --evidence <FRESH_EVIDENCE> --output <FRESH_CANDIDATE_OUTPUT>
```

The commands above are constructor preflights, not CUDA acceptance. Actual execution adds `--execute` only after the future production protection/stop gates. Cases 5–7 need derived fixture configuration and explicit failure/cancellation injection; they are a documented gate, not a claim that all cases are automated today.

Record the new `initial_encoder_prefill` parent span as inclusive of main/optimizer parking and restoration. Its text/latent children overlap with that parent and should not be summed with it. Separate host time from CUDA-event/kernel time and whole-driver sampling from allocator peaks. Compare cold/warm cache conditions explicitly.

Only after the group passes should a safe main integration be considered. Resume production once with its original full dataset/config/sample, named optimizer and persisted CNN epsilon 1e-10. Confirm at least two real finite updates there; subset-only updates do not prove restoration. Use phase/progress-based scheduled follow-up only if separately authorized; no new automation is created by this document.
