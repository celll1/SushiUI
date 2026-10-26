# HF LFS object retention and run185 save cadence

Baseline `10b3bddd9`, branch `codex/hf-lfs-retention` (2026-10-26).
The owner requests run185 save_every=5000 steps and restart. Keep every other
original training setting, full dataset, CNN epsilon=1e-10 and named moments.

## Problem and shared owner

The existing publisher verifies one checkpoint tree and squashed main history,
but does not verify the Hub LFS object inventory. Old OIDs can remain there.
Extend the shared CPU-only `checkpoint_upload.HubRemote` rather than changing
architecture save loops or copying model artifacts.

Record evicted owned model OIDs durably before the remote commit. After the new
checkpoint is verified and dedicated-main history compacted, inspect all retained
files and LFS inventory. Permanently delete only recorded obsolete OIDs absent
from every retained/current file, using the installed SDK's deletion API.
Never sweep unowned or unknown LFS objects based on age/path alone. Shared OIDs,
other refs, ownership conflicts, changed heads and incomplete metadata refuse
deletion. Lost responses reconcile the object inventory before a retry. Keep the
existing finite retry/cooldown and training-independent CPU worker. Completed
upload status must distinguish tree/history verification from LFS verification.
Existing squash-history opt-out continues to retain old storage intentionally.

The already orphaned90923 OID is handled by a separate owner-authorized repair,
seeded from the verified manual receipt and checked against the live kept model.
Do not hardcode90923 in training or silently delete unrelated orphan objects.

## Verification and deployment

CPU fault injection: keep1/keepN, identical/shared OIDs, unowned objects,
retained hash mismatches, refs/head races, missing SDK support, deletion failure,
lost commit/delete responses and durable retries. Compile and real import without
CUDA initialization, existing Hub/API/YAML/frontend contracts as applicable.
OpenAPI descriptions and docs must reflect explicit LFS reclamation.

Keep run185 running during CPU work. Integrate latest main safely, preserving
the owner's frontend/.package_hash. In one authorized pause, protect the latest
actual checkpoint/moments, persist only save_every=5000 (steps), retire the old
idle uploader safely if necessary, perform the exact remote orphan cleanup and
resume once with full original settings/data. Verify finite real updates,
942 restored/0 fresh, correct source and CNN epsilon/194 FP32 tensors.
No new GPU benchmark matrix or model copy is needed. Record exact OID inventory,
current model hash, retry behavior and recovery; do not equate quota-display
delay with verified object deletion.

Sources: [HF LFS APIs](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api#huggingface_hub.HfApi.permanently_delete_lfs_files),
[HF storage](https://huggingface.co/docs/hub/en/storage-limits).

## Completed acceptance

Implemented in `48fb7098d`, safely integrated into main. CPU59 and frontend89
contracts, type-check and isolated build passed; imports did not initialize CUDA.
The old manual90923 OID was deleted from the actual LFS inventory while the
current model hash, single commit and existing public/manual settings remained.
Run185 resumed once from step91699 with save_every5000/steps
and the original full dataset/CNN epsilon/named states. Actual step91717
was verified (942 restored,0 fresh). No model copy, manual reupload, new GPU
benchmark or fixed-step training exception was introduced.
See the [final audit](../audits/HF_LFS_RETENTION_2026_10_26.md) for measured
object inventory and recovery evidence; the next natural periodic save is not
forced early by this acceptance.
