# Persistent planning restore: grouped physical acceptance

CPU stage only; no case below has run. Keep run185 running until a separately
authorized GPU window. Combine these gates with the existing
[prefill queue](PRODUCTION_PREFILL_GPU_QUEUE.md) in one pause; do not resume
between likely implementation/validation iterations.

## Three fixed restart profiles

Use one fresh protected run185 source: same Hybrid U-Net/CNN topology, weights,
942 named optimizer states, CNN epsilon=1e-10 /194 FP32 tensors, admitted dataset
metadata, concept settings, seed, epoch and restart cursor. Use a minimal
representative image subset for numerical updates and full scalar metadata for
production-sized plan timing. Preserve params/sample/YAML outside derived runs.
Inspect real dataset pixels only after current rating:general/exact-path proof.

| Profile | Planning policy | Purpose |
|---|---|---|
| recompute | candidate source with `concept_plan_cache.suppressed()` | Original recomputation timing and update reference |
| cold/write | fresh run-local derived directory | Measure first-use calculation, serialization, CPU RAM/disk and whole restart penalty |
| restored | fresh output, only validated derived plan entries copied from the cold case | Prove counts/epoch hits and actual model/optimizer restart without reusing tensors or RNG |

Keep all other encoder/disk/pixel cache policies identical. The memo key does not
include output directory, but inputs/seed/geometry/code must match exactly.
Do not copy checkpoints, optimizer results or sampled encoder noise from an
already updated probe. Each profile starts from the same protected original.
The existing prefill runner suppresses planning caches intentionally; it cannot
be relabelled as this acceptance. Prepare a separately scoped wrapper and
admission checks before executing these physical profiles.

## Required proof

- Actual hit/miss events, count vectors, ordered source/exposure/group identities,
  classification/plan digests, caption/buffer keys, CPU/CUDA/Python/NumPy RNG and
  prepared inputs must match; input mutations must miss without weakening strict
  checkpoint admission.
- Measure startup first-update and host key/read/write/rebind spans separately
  from VAE/TE prefill. Record allocator peaks, whole-driver VRAM and process RSS
  as distinct quantities. Cache restore creates CPU objects; VRAM savings are
  not assumed. Compare negative-seed provisional versus admitted-seed preview.
- Require finite real updates, 942 restored/0 fresh and correct source optimizer,
  epsilon and FP32 scope. Compare weights/moments/outputs using prior old/old
  calibrated bounds; do not substitute raw UINT8 optimizer storage difference for
  dequantized numerical error. Repeat baseline only if existing calibration is
  insufficient; preserve failures rather than widening gates.
- Judge warm benefit against first-write cost and small-plan regressions before
  main adoption. CPU synthetic parity alone is not production acceptance.

After the full combined window, reconcile current main and preserve owner
changes. Resume run185 once with its full original dataset/params/sample/YAML,
CNN epsilon=1e-10, protected original weights and named optimizer. Verify at
least two finite production updates and original-state restoration. No new
stop/start, backend restart, automation or production change is authorized by
this CPU-stage document.

## Subsequent physical acceptance

[2026-10-26 GPU監査](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md) records the authorized combined window. An unchanged-baseline control and three deterministic causal controls were added only after the original numerical guard failed. The original failure remains explicit. The initial step90923 upload was a separate manual SDK operation; no fixed-step rule was added to training.

Completion: product commit `6f4b54d51` was integrated into main; run185 resumed
from step90923 with the original full dataset, CNN epsilon=1e-10 and 942 named
optimizer states (0 fresh). Actual update step90934 was verified. The separate
manual initial upload was replaced by the natural periodic step91000 upload,
with training at step91179, keep1 and main history1. No fixed-step training
exception or upload content copy was added. Final source-bound results and
numerical limits are in the audit above.
