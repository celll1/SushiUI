# MOSS Schedule-Free evaluation-base materialization

Baseline `3618a6c1b`, branch `codex/moss-image`. CPU only; no production model conversion, server lifecycle change or dependency installation.

## Contract

The existing materialization API/CLI/UI now selects published evaluation x when a complete Schedule-Free training-y checkpoint is requested. A direct CLI x entry must resolve to the same y and the exact published entry. The existing bundle verifier enforces ownership/manifest/member sizes; the new selector additionally checks policy, training-checkpoint identity, step/epoch/config/INT8-history flags and tensor dtype/shape inventories. It never reconstructs x by guessing optimizer state.

Floating x without packed targets, ConvRot and E4M3FN/E5M2 complements are supported. Stored x values are preserved except the existing explicit packed-to-FP32 decoding. Structural/U-Net/refiner/VAE declarations and payloads retain their contract. The active Schedule-Free artifact declaration is removed, and schedule-free-evaluation-v3 lineage records the x/y policies, requested mode, relative selection and separate hash namespaces for original y/x and the evaluation manifest. The new source is for fresh Full/FP32 ReLoRA ownership; optimizer, EMA, gradients, scheduler, RNG and data position are not migrated. Original resumable y, x and optimizer remain intact.

Output inside a verified evaluation bundle refuses before staging. Hashes are checked after writing and bundle membership is revalidated before publication, so modified y/x/manifest or extra members cannot publish a mixed snapshot. Failure/cancellation uses existing owned staging cleanup. Old ConvRot/FP8 receipts remain readable and retain their formats.

## Verification

Fixtures produce real y/x differences with the actual CPU Schedule-Free optimizer and save real optimizer/state companions. The first fixture omitted those companions and latest-checkpoint selection correctly chose its earlier ordinary checkpoint; this was corrected before testing the transition. Checks cover floating/ConvRot/FP8 kinds, Native/Parent-hybrid, single/sharded, y/direct-x selection, x tensor witnesses, original file retention, production generation and fresh Full/ReLoRA pending MNT2/GAS3/EMA continuation. Invalid bundle/policy/identity/config/step/shape and post-write source/manifest/member changes refuse. Additional checks cover BF16 prediction, PNG lineage, malformed receipt refusal before tensor IO and actual ASGI/isolated CPU-worker execution. Final results follow after terminal verification.

Frontend source review covers broadened selection semantics with unchanged canonical defaults, input/request handling, stale/uncertain async replies, cancellation identity and liveness/mutation guards. Contracts/type/build/browser are reported separately. Physical GPU, official-weight quality/performance, browser and unlisted codec/precision/optimizer migration products remain pending.

## Results

Receipt（非公開証跡）: 177 distinct CPU cases passed (59 new, 118 existing). The base 143-case run preceded an additional INT8-history equality guard; later history/worker checks and a genuine owned-INT8-materialization source covered that guard. Repeated IDs count once. A read-only probe initially assumed a frozen ConvRot fixture carried true materialization history; it did not. The genuine owned case and final import/selection verification passed. All changed Python compiled; actual API/job/model/CLI/audit-tool imports passed with CUDA uninitialized.

Frontend contracts: 149 passed; isolated type-check exit 0 with zero diagnostics; production build exit 0. Source review and browser acceptance are separate. Browser and physical GPU/official-weight acceptance remain pending. No dependency installation, compiler/lint relaxation or serving-output changes.

After verified terminal jobs, synthetic/build payloads are owner-authorized deletion candidates. Settings/source/baseline snapshots, logs/XML, trace, checkpoint headers and optimizer non-tensor/scalar metadata are retained in the ignored archive/registered roots. Final measured deletion and hash-retention counts follow after fresh checks.

## Retention result

Removed 4,484 authorized synthetic/build payload files (7,429,454,439 logical bytes). All 3,964 protected paths survived; 3,963 regular-file hashes remained identical. Registered roots retain 28,119,513 logical bytes, plus the ignored archive. Preserved 3,861 model headers and 476 optimizer metadata records with no final read errors. The initial header pass encountered one intentionally invalid three-byte SF bundle fixture; it was retained raw and excluded before deletion, alongside raw publication fixtures. Settings/source/baseline snapshots, logs/XML, trace, metadata and lifecycle scripts remain under ignored main-checkout `local/moss-sf-materialization-20261021` and registered roots. Both ledger entries are cleaned. No production model or other owner's artifacts were removed.
