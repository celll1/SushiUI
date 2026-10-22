# Iris public reference Control CPU implementation table

2026-10-11. Bounded tiny real Iris/Qwen CPU acceptance on codex/iris-3b.

| Surface | Implemented behavior | Evidence / boundary |
|---|---|---|
| Public API/YAML/runner/UI | Standard/LLLite accept use_reference_images; ordered create/edit/live sample references retained | Public request/generator/runner and ASGI transport; owner build/browser pending |
| Training ownership | Control branch plus optional dense Qwen decoder; RGB transformer and Vision frozen | Both kinds × decoder off/on × original/learned Vision |
| Shared loop | MNT2/GAS2, checkpoint replay, CFG dropout, live encoding, actual scheduled RGB previews | Real shared trainer, active branch/decoder gradients and frozen Vision checks |
| Artifact | Strict native caption recipe + reference recipe/frozen Vision identity; optional dense decoder | Ordinary/EMA seeded prefix/RGB generation replay |
| Continuation | Schema-v4 complete receipts even with decoder frozen; actual stop at step2, latest resume to step4 | Same planned horizon; optimizer, EMA, counters, losses, input/RNG/LR and final state parity |
| Invalid resume | Reject wrong Vision/budget/selection, missing marker, corrupted semantic method/layout and incomplete members | Before branch/decoder/optimizer/RNG mutation; latest never silently starts from scratch |
| Generation | Txt2Img/Img2Img/Inpaint/Outpaint with saved reference Control and gallery | Actual multipart ASGI + real Control manager/pipeline; private decoder/parent restored |
| Mixed selection | One compatible reference recipe across LoRA and Control | Header-first budget validation; Style/ReferenceGuide skipped |
| Legacy compatibility | Native text Control receipts v1/v2/v3 retained | Native Control and reference LoRA/ReLoRA regression suite |

## Artifact cost and source ownership

Control saves a reference identity declaration, not Vision tensors. Retain the
matching original local Qwen source or learned reference bundle. A trained or
inherited learned decoder is bundled according to existing Control ownership
rules; this adds dense decoder disk/I/O. Vision source identity checks can add
CPU hashing cost; official-scale timing is unmeasured. ReLoRA's full Vision base
companions are a separate artifact format.

## Verification

The focused public/continuation suite passed 73 tests in 84.79s; the preceding
shared-loop/native-artifact/public suite passed 87 tests in 72.41s. Every run
kept CUDA uninitialized. The native Control/decoder receipts, public text runner, reference LoRA/ReLoRA,
semantic resume and prefix-budget regression suite passed 152 tests in 176.93s.
The added mixed Control/LoRA budget and built-in skip test passed separately
(1 test, 1.15s). Changed Python files passed py_compile and API-first real imports
with CUDA stubs. OpenAPI YAML, 386-row review JSON, git diff --check and
syntax-only TSX parsing passed. Tests use actual CPU modules, gradients and local
fixtures; ASGI sample transports use a process-state stub. No real training
subprocess or live TCP receipt is claimed.

Frontend static review covers capability/required values, method gating,
ordered serialization, upload-token waiting, restored state guards and errors.
API/OpenAPI descriptions include all four supported reference training methods.
Control YAML now preserves Iris reference flags; other Control architectures
retain their existing generator behavior. Defaults remain central. Frontend
build/type-check and browser acceptance are owner-run and pending.

Official-weight GPU memory/quality/performance, external Vision paths/routing,
full option compositions and complete content/window receipts remain pending.
Dense Vision updates remain Full-only. The 386-option census status counts do
not change, because reference conditioning was already CPU-partially verified.

Follow-up: [the real-worker audit](IRIS_3B_REFERENCE_CONTROL_WORKER_CPU_AUDIT_2026_10.md) found and corrected Control main runner reference-flag forwarding. Earlier request/constructor/shared-loop receipts did not verify runner.main invocation. Its actual subprocess evidence supersedes the Control-specific process-state-stub boundary; other methods/live TCP/GPU/owner UI remain pending.
