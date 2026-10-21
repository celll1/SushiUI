# MOSS Schedule-Free save-pair integrity

Baseline `d25c1a357`, branch `codex/moss-image`. CPU-only continuation.

## Problem and contract

A same-step save writes training y before publishing evaluation x. If the new x write or directory replacement fails, the previous x bundle survives physically while y has already changed. Size, step and policy checks alone cannot identify that stale pair.

Each new Schedule-Free save now carries one random checkpoint_pair ID in y metadata, x metadata and the evaluation manifest. Publication requires all three IDs to match, including on a same-step retry. The temporary trainer field restores on success and any writer/publication failure. Failed replacement preserves previous x bytes but hides them from listing, download and materialization. Successful retry publishes a new pair. Quarantine and ordinary non-Schedule-Free saves keep their existing behavior.

The optional field extends the existing v1 artifact record. All-unpaired legacy bundles remain readable with their historical, weaker checks; mixed paired/unpaired bundles refuse. This ID distinguishes save generations and is not a content hash or authentication mechanism. Existing materialization hashes still bind the observed y/x/manifest snapshot before and after writing. V3 history verifies matching optional y/x IDs before tensor payload reads. No optimizer, learning or API default changes.

## Verification

CPU suites exercise changed-y save failures at writer/publication stages, successful same-step replacement, malformed/missing/mismatched pair IDs, all-unpaired compatibility and temporary-field restoration. Existing real Full/LoRA/Control single/sharded export, retention, REST download, conversion workers and fresh Full/ReLoRA continuation run with the new metadata. The receipt（非公開証跡） records 112 distinct passing CPU cases (110 initial and 51 retry/API cases, deduplicated). All changed Python compiled and actual API/trainer/pipeline/model imports passed with CUDA uninitialized. Only the existing pytest anyio rewrite warning was emitted.

Frontend source review: the API schema keeps the existing response/request fields and canonical defaults. An incomplete bundle uses the existing unavailable-evaluation path; no new control or client state is introduced. Type-check/build/browser are separate evidence. Physical GPU, official-weight quality and unlisted combinations remain pending.


## Results and retention

Frontend contracts: 63 passed. Isolated type-check exited 0 with zero diagnostics; production build exited 0. Browser and GPU acceptance remain pending. No servers or dependencies were changed.

Removed 2,041 owner-authorized synthetic/build payloads, totaling 2,786,422,142 logical bytes. All 1,868 protected paths survived and 1,867 regular-file hashes matched. Registered roots retain 13,801,175 logical bytes, plus the ignored archive. Preserved 1,725 tensor-file metadata headers and 169 optimizer metadata records without final read errors. Two deliberately invalid traversal fixtures found during the first header pass were excluded from deletion and retained raw. Configuration/source/baseline snapshots, logs/XML, build trace, metadata and lifecycle scripts remain under ignored main local/moss-sf-pair-20261021 and registered roots. Both ledger entries are cleaned; production models and other owners' artifacts were untouched.
