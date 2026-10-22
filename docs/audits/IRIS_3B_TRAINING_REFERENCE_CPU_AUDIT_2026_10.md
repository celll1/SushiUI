# Iris shared training reference CPU foundation (2026-10-11)

Later dense Full Vision ownership is recorded in [the Full Vision audit](IRIS_3B_FULL_VISION_CPU_AUDIT_2026_10.md).
Public admission and complete semantic receipts remain pending.

## Current boundary

Ordered reference paths now reach Iris conditioning through the actual shared
caption and Full/MNT loop. This extends the
[encoder](IRIS_3B_REFERENCE_ENCODER_CPU_AUDIT_2026_10.md) and
[bundle](IRIS_3B_REFERENCE_ARTIFACT_CPU_AUDIT_2026_10.md) foundations. The public
constructor/runner still refuses the reference/Vision flags because selection,
complete continuation and generation/UI ownership are pending. Loop integration
is real production code; the acceptance fixture explicitly installs the completed
local reference encoder after ordinary Full construction. It is not evidence
that public construction is enabled.

## Implemented contract and evidence

| Surface | Implemented behavior | CPU evidence |
|---|---|---|
| Ordered path rows | Validate the complete row/null structure before image IO; retain order and per-item alignment | Real RGBA files, mixed reference/plain rows and direct encoder oracle |
| Caption CFG null | Drop both caption and references before opening null paths | Missing null-reference file is never opened; output equals native null |
| Image ownership | Own decoded RGB copies and close them after encoding, errors or cancellation | IO, cancellation and forward-failure checks; source files remain byte-identical |
| Gradient ownership | Use live encoding when either decoder or Vision is trainable; frozen decoder does not detach Vision gradients | All four decoder/Vision trainable combinations feed actual Iris RGB loss |
| Shared Full/MNT | Forward surviving items' references during assembly or fresh per-MNT encoding; preserve null labels | Actual Full loop with mixed items, MNT1/2 and full null drop |
| Frozen conditioning | Reference-capable encoders resolve every stored text mode to live conditioning | Frozen and trained decoders; cache/prefetch/swap cannot replace reference states with caption-only caches |
| Residency | Move the shared multimodal encoder together through the existing staging hooks; reject split Vision/decoder devices | CPU execution only; physical CUDA transfers remain pending |
| Full weight save | A retained reference encoder owns the complete Vision/decoder bundle | Real shared-loop step2 output loads through the private bundle loader and matches both components |
| Native compatibility | Native encoding keeps the same call/output path and skips optional multimodal imports | Existing native Full/LoRA/ReLoRA/Control and shared caption/MNT regression |

Implementation lives in
[training_references.py](../../backend/core/models/iris_3b/training_references.py),
[iris_3b_ops.py](../../backend/core/training/ops/iris_3b_ops.py),
[the architecture hook](../../backend/core/training/arch/iris_3b.py),
[base_trainer.py](../../backend/core/training/base_trainer.py), and
[the Full writer](../../backend/core/training/adapters/iris_3b_adapter.py).
The real encoder/loop evidence is
[iris_3b_training_references_test.py](../../backend/tests/iris_3b_training_references_test.py).

## Verification

Changed backend/test files passed py_compile and actual imports of api.routes,
the reference helper, Iris ops, handler and adapter using the prescribed CUDA
trigger stubs. The final combined run passed **243 cases in 120.24 seconds**, with the two
confirmed baseline fixture failures deselected and one anyio assertion-rewrite
warning. A separate fresh process passed the 12 previously failing native
Full/LoRA cases in 19.53 seconds (31 unrelated cases deselected, existing
Pydantic/SWIG dependency warnings). Both processes kept CUDA uninitialized.

The first targeted run passed 94 cases and failed one fixture whose MNT null
settings violated the existing stable-label contract. Setting
cfg_uncond_drop_per_mnt=false corrected the fixture. The next run passed 97 cases
in 40.64 seconds, including 23 new reference cases, 25 native Full text cases and
49 bundle cases.

The broader run initially passed 134 and failed 14. Twelve native-fixture
failures exposed an unnecessary optional multimodal import while the native
encoder constructor was replaced with a fixture factory. The helper now returns
false before importing the reference class when its multimodal parent is absent.
The other two failures are pre-existing Qwen fixtures: the fake caption handler
omits requires_grad, and the fake generation backend omits
qwen_image_21_components. A separate process compiled the committed HEAD's
encode_caption AST with its unchanged globals and confirmed both failures
(2 failed in .94 seconds); the Qwen generation backend has no working-tree diff.
These two cases are deselected only in the final combined run and remain open
fixture drift, not claimed as passing checks. CUDA remained uninitialized.

## Frontend/API review and remaining work

TrainingConfig.tsx still capability-gates references, resets unsupported state,
and submits Vision path/training/routing only for SD/SDXL. api.ts already declares
the shared fields. This slice changes no REST field, default, OpenAPI or frontend
contract. Controls must be extended together with public runner admission;
no owner browser/build/type-check was run.

Before public promotion, implement constructor/package selection, compatible
Vision-path binding and reference budgets; Full dense Vision optimizer/LR,
initial capacity, semantic resume identity, optimizer/EMA/pending gradients/RNG
and complete receipts; LoRA/ReLoRA/Control companion or adapter ownership;
preview and public generation; and API/frontend contracts. Conditioning cache
reuse is deliberately bypassed until reference content and component identities
are complete. The private loop saves complete weights but does not prove latest
reference continuation or public Vision training. Official-weight GPU memory,
quality/performance and U-net reference-loop compositions remain pending.
The requested integration remains active.
