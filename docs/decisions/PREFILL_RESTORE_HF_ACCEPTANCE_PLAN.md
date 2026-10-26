# Prefill / planning GPU acceptance and asynchronous Hub checkpoints

Start from `e3ec039cf` on `codex/production-prefill-analysis`. User authorizes
one run185 pause across implementation/validation iterations, safe latest-main
integration and original full-data resume with CNN epsilon=1e-10, followed by
finite actual updates. Implement Hub upload before that final resume. Keep the
run running while CPU implementation/preparation remains useful.

## Shared Hub checkpoint feature

1. Add opt-in central defaults, OpenAPI-first request/edit/preset/YAML/frontend
   wiring: enabled, explicit account, optional repository name (run-name fallback),
   retained checkpoint count, public/private on creation, off/auto/manual gating
   on creation, retry limit/cooldown and history compaction. Existing repository
   visibility/gating is preserved. Missing account disables uploads with a notice;
   it must never reject/stop the training run. Use cached HF authentication and
   never serialize tokens into params/YAML/receipts/logs.
2. A shared stdlib checkpoint publisher stages immutable completed model artifacts
   through same-volume hard links and a bounded durable outbox. Network/hash/Hub
   work runs in a separate CPU-only process, surviving trainer exit. Keep one
   active and one latest pending checkpoint; coalesce superseded pending work.
   Training never waits for network/backoff. Refuse incomplete/emergency partial
   saves and do not upload optimizer, datasets, raw configs/secrets or images.
   Wire shared BaseTrainer completion and native YuE2 ownership explicitly; record
   boundaries for standalone trainers and architecture-specific checkpoint bundles.
3. Publish every checkpoint under its own subdirectory, including keep=1. Use an
   owned manifest, atomic add/delete commit with parent-head admission and
   owner-scoped pruning. Preserve unrelated files. After successful publication,
   compact dedicated main history, refusing other branches/tags/PR refs or unsafe
   repository ownership. Unknown commit outcomes must be reconciled by manifest
   identity before retry; never remove the last known good remote checkpoint on
   an unsuccessful upload. Retry transient errors with bounded exponential
   cooldown, classify auth/quota/validation failures and expose durable status.
4. Official HF storage documentation says history compaction removes obsolete
   versions, but quota reflection may take36h; do not promise instantaneous
   physical storage reclamation. Retained count is exact at the managed main
   tree after a completed transaction. Concurrent/shared repositories retain
   explicit safety boundaries rather than silently rewriting unrelated history.

Target run185: `celstk/Anima_Original_UNet6F16C6F_CNN256`, account `celstk`,
repo-name fallback matching the run, remote keep=1. Read-only preflight found
`.gitattributes` only, main only, public/manual-gated. Preserve those settings.
Persist only the authorized upload-field delta to DB/YAML; retain the original
all-data/training/sample settings and CNN epsilon, and prove that delta exactly.

## One physical window

Prepare the existing13 fixed prefill subprocesses (+conditional old/old only if
needed) and three planning profiles recompute/cold-write/restored. Protect a
fresh common production source and942 named optimizer states, freeze current
general-rated subset scalar metadata, register all outputs and ensure capacity.
Do not reuse stale production steps/source receipts. Planning reuse is suppressed
in prefill profiles. A separate wrapper restores only derived planning entries.
Use full scalar metadata for plan timing and minimal same-source updates for GPU
equivalence. Distinguish host spans, stream timing, allocator/driver VRAM and RSS.

After all cases pass and children release, collect speed/memory/parity, select
only justified candidates, reconcile latest main while preserving owner changes
and merge safely. Publish updated API/UI/default contracts through the dedicated
backend restart API only if needed, once while stopped. Validate Hub behavior
with mocks plus the explicitly requested real run185 model publication; defer
large network traffic until quiet GPU timing is complete. Verify its artifact
manifest/remote count/history without exposing credentials.

Resume once from protected original weights/moments using the full original
dataset/params/sample/YAML except the authorized upload settings. Require actual
finite updates,942 restored/0 fresh, correct source, CNN eps1e-10/194FP32 and
first_optimizer_update. Preserve all failures/settings/source/logs/images, update
sanitized docs/receipts/census and commit final results. Long non-actionable waits
follow AGENTS ETA-based handoff, with no repeated stop/start or tight polling.

## CPU / UI gates

Test request/edit/preset/YAML defaults and scope; completed-checkpoint admission,
hard-link immutability/local pruning, latest-pending bounds/restart recovery,
retry/cooldown/exhaustion/auth/offline/unknown outcomes, safe retention/history,
creation-only settings and missing-account behavior. Exercise real tiny shared
and native ownership. Run py_compile and CUDA-stubbed real imports, relevant
regressions, frontend type/contracts/isolated build and browser controls when
authenticated. Test doubles are not proof of remote quota reclamation or all
official model training. Refresh shared probe inventory throughout.

Sources: [HF storage/history](https://huggingface.co/docs/hub/en/storage-limits),
[HF repository settings](https://huggingface.co/docs/huggingface_hub/main/guides/repository),
[prefill specification](../guides/PRODUCTION_PREFILL_PROBES.md),
[planning specification](../guides/STARTUP_PLAN_RESTORE.md).

## Subsequent physical acceptance

[2026-10-26 GPU監査](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md) records the authorized combined window. An unchanged-baseline control and three deterministic causal controls were added only after the original numerical guard failed. The original failure remains explicit. The initial step90923 upload was a separate manual SDK operation; no fixed-step rule was added to training.

Completion: product commit `6f4b54d51` was integrated into main; run185 resumed
from step90923 with the original full dataset, CNN epsilon=1e-10 and 942 named
optimizer states (0 fresh). Actual update step90934 was verified. The separate
manual initial upload was replaced by the natural periodic step91000 upload,
with training at step91179, keep1 and main history1. No fixed-step training
exception or upload content copy was added. Final source-bound results and
numerical limits are in the audit above.
