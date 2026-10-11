# Public Iris reference ReLoRA CPU audit — 2026-10-11

Reference-conditioned ReLoRA now follows the public API/YAML/runner and shared
trainer. This supersedes earlier reference-ReLoRA refusal notes. Dense Vision
updates remain Full-only; reference Control and external Vision routing remain
pending. ReLoRA retains its existing ordinary-LoRA/floating-base requirements.

## Implementation table

| Surface | Implemented behavior | Scope / evidence |
|---|---|---|
| Admission | Full, LoRA and ReLoRA accept reference conditioning; only Full accepts dense Vision updates | Strict public request, real generated method YAML and runner preflight; no admission bypass |
| Shared training | Frozen Vision plus optional transformer/decoder ordinary LoRA targets; merge/reset/restart warmup | Actual ReLoRATrainer with tiny Iris/local Qwen, native and learned-Vision source bundles, MNT2/GAS2, CFG dropout and three optimizer-reset strategies across transformer-only, decoder-only and mixed scopes |
| Complete merged bases | Reference decoder, frozen Vision and strict processor/prefix recipe persist in ordinary and EMA base companions | Native-base contexts unwrap adapter targets only while exporting; source ownership is restored on failure or success |
| Decoder identity | Reference-bundle loading carries the same merged-base digest onto the decoder | Generation validates both merged transformer and decoder bases before installing saved branches |
| Generation | Merge-previous base + nonzero pre-merge branches recreate prefix embeddings and seeded RGB output | Actual saved pre-merge adapter/base loaded by ordinary loader and generation adapter context; compared against shared-trainer state at export; EMA prefix/RGB output is also replayed against the EMA export context |
| Semantic continuation | Method, conditioning recipe, frozen Vision identity/precision and selected trainable layout persist | Missing/method/budget/Vision/layout mismatches reject before scheduler/RNG/optimizer restoration |
| Latest continuation | Model/decoder parameters, optimizer moments, effective-weight EMA/counter, merge count and RNG | Uninterrupted planned-step8 versus real stop at4 + latest to8 with the same planned horizon; MNT2 advances global step in increments of2; merge interval4 provides two optimizer updates per cycle |
| Capacity | Initial save estimate includes full reference decoder and Vision for ordinary and EMA companions | Independent size-difference oracle with EMA off/on; subsequent complete bundle sizes use existing measured-file accounting |
| Preview transport | Ordered run-owned references through create/edit/live configuration and shared preview | Actual ASGI request + shared ReLoRA preview; existing process-manager state stub retained |
| Frontend | ReLoRA preserves ordered prefix images and uses reference panel; dense Vision remains disabled | Static contract/state/operation review, save-space help and syntax-only parsing; owner build/type-check/browser pending |

## Validation record

`iris_reference_relora_compatibility.tmp.log`: 97 passed, one warning, 140.99 seconds.
Covers native ReLoRA artifacts/text/bundles/EMA plus reference LoRA, Full semantic
resume and reference-adapter generation budgets. `iris_reference_relora_shared_ema_verified.tmp.log`:
54 passed, four warnings, 44.16 seconds for native-source shared reference ReLoRA,
ordinary and EMA generation replay, public scopes and HTTP previews. The final
pass adds learned-Vision source bundles and malformed native receipt methods:
`iris_reference_relora_final_verified.tmp.log`, 69 passed, four warnings,
67.74 seconds. All passes leave CUDA uninitialized.
Changed backend files receive py_compile and real API-first imports with CUDA
initialization explicitly stubbed; CUDA must remain uninitialized. TSX syntax
parsing and static review are separate from owner-run frontend build/type-check.

The first test drafts assumed a step3 boundary under MNT2 and attributes that
only exist after training initialization. They were corrected to actual shared
step boundaries and constructor state. Continuation preserves the same planned
total: ReLoRA restart schedules depend on that horizon. The existing
`.stop_training` protocol interrupts the actual loop at step4; it is not replaced
by an admission or training-loop stub. A merge interval of4 is intentional:
interval2 with MNT2 and restart warmup2 may reset before a nonzero post-restart
update. Generation is checked using nonzero pre-merge branches, not a trivial
zero-branch checkpoint. Capacity fixtures explicitly initialize the EMA state
that real shared training sets before saving.

## Costs and remaining gates

Reference ReLoRA base companions now include dense frozen decoder and Vision,
including transformer-only runs. Each EMA companion duplicates these components;
this adds substantial disk/I/O cost at official scale, with dense effective-weight
EMA also consuming FP32 shadow storage. The initial space estimate includes the
added components. No official-weight GPU memory, quality or performance claim is
made here.

Public HTTP receipts use ASGI and a process-state stub; real training subprocess,
live TCP, owner UI/build/type-check, complete dataset/content/window receipts,
reference Control, external Vision paths/routing and broad GPU/composition
acceptance remain pending. Existing option census status counts do not change:
reference conditioning was already CPU-partially verified for Full/LoRA.

OpenAPI YAML, the unchanged 386-row census JSON, `git diff --check` and
syntax-only TSX parsing pass. Frontend static review includes existing field
types/defaults, method capability gating, ordered create/edit/live serialization,
upload-token/save waiting, restoration guards and server error handling.

Later acceptance: the reference-Control pending boundary above is superseded by [the reference Control audit](IRIS_3B_PUBLIC_REFERENCE_CONTROL_CPU_AUDIT_2026_10.md); GPU/process/owner UI gates remain.
