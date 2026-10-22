# MOSS BF16 partial visual Control and execution conflicts

Baseline `65255aa5a`, branch `codex/moss-image`. CPU only.

## Changes and contract

Generation validation now includes active visual artifacts that declare decoded execution on loaded packed DiT targets when checking requested base functions. An overlapping optimized ConvRot declaration, in the same artifact or a separate adapter, refuses before branch installation. Previously these requests passed validation and failed in the first Composite forward. TE-only decoded requests, zero-strength/disabled visual selection and compatible decoded functions remain accepted by the policy tests. This follows the existing request-wide single-function contract across strength windows. Compatible requests retain their arithmetic.

OpenAPI describes the conflict boundary. No defaults or new API fields are introduced. The existing API/UI error path carries the validation failure. Source review checks load_session ordering, Control automatic conditioning metadata, request/reference transport and cleanup/error propagation; no frontend source is changed. The route wraps ValueError in GenerationError and runs its existing cleanup; the API wrapper clears its watchdog, and the queue publishes failure, releases busy/current/progress state and schedules the next item. These are source-review findings; browser operation remains separate.

## CPU acceptance

The visual matrix covers all six nonempty proper subsets of caption, Qwen language and Qwen visual components, Native/Parent-hybrid, floating/ConvRot DiT and language, and shared LoRA/LoHa/LoKr. Twelve floating DoRA cases cover the same scopes/topologies. Visual Linear targets remain floating in the packed fixtures. Model/training use BF16 with mixed precision; source factors are FP32 and selected factors BF16. Other factor precision products are not inferred from this matrix.

Every selected component must update. Frozen factors retain original bytes/dtypes and remain outside optimizer groups; all frozen DiT/Qwen state entries, including ConvRot codes/scales, stay unchanged. Reference-conditioned embeddings, masks and complete Control velocities match cold reload at zero absolute/relative tolerance. Releasing the session restores base tensor values and parameter pointers. Native LoRA cases execute production generation and read component/dtype receipts back from PNG metadata.

Twelve MNT2/GAS3 pending continuations cover each single selected component on both topologies and both base formats, after deleting the initializer. Model/buffer values, named AdamW state, EMA shadows, and final reference embeddings/masks/velocities match exactly. Frozen factor parameter IDs must be absent from EMA ownership. The production generation conflict test intercepts Composite attachment and requires failure before any attachment, preserving base values and pointers.

The first visual probe passed a 1-D item mask to a batched model; the fixture now adds the batch axis. A separate red test reproduced missing early conflict detection before the production fix. Those failed logs remain retained. The receipt（非公開証跡） records 289 unique passing CPU cases (105 new and 184 existing; 310 total executions including targeted reruns). All 84 retained cold comparison reports have zero maximum absolute differences. Final suite counts are 104 acceptance, 13 focused, 184 regression and nine final checks. Changed Python is compiled and actual API/trainer/pipeline imports run with CUDA uninitialized.

Frontend contracts, standalone type-check, production build and browser operation are reported separately. All 64 frontend contracts pass; isolated type-check exits 0 with zero diagnostics and production build exits 0. Browser operation was not run. No packages or server lifecycle are changed.

## Retention and limits

Synthetic/build outputs are registered before creation. Settings, source/baseline snapshots, logs/XML, images, comparison metrics, trace, complete logical tensor headers and optimizer metadata are preserved under ignored main `local/moss-control-partial-visual-20261021` and registered roots before authorized cleanup. Fresh dry-run path/owner/link/file-identity/size/hash/process checks precede deletion; protected paths/hashes are verified afterward. Removed 3,146 synthetic/build payload files / 2,610,466,840 logical bytes. All 5,824 protected paths survive and 5,823 regular-file hashes match. Registered roots retain 28,364,900 logical bytes, plus the separately protected archive. Complete logical headers for 1,856 tensor files and 1,143 optimizer metadata records are retained without final read errors. Both probe entries are cleaned; the archive remains protected.

The visual packed matrix uses CPU decoded execution; existing ConvRot regression uses its CPU substitutes. Physical GPU/optimized kernels, official-weight quality/convergence, browser operation and unlisted precision/optimizer/codec/residency combinations remain pending. Overlapping decoded/optimized declarations are explicitly incompatible. This bounded change does not complete the entire MOSS goal.
