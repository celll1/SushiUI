# Iris dense Full Vision CPU ownership (2026-10-11)

> Current public Full reference/Vision admission supersedes historical refusal notes below; see [the public Full audit](IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md). Other-method, generation and GPU gates remain open.

## Current boundary

Dense Vision is now a distinct Iris Full optimizer component, with disjoint
parameters, independent LR (existing TE/global fallback) and stable module names for EMA and pending gradients.
This extends [shared reference conditioning](IRIS_3B_TRAINING_REFERENCE_CPU_AUDIT_2026_10.md).
Public constructor/runner admission and package selection are still pending.
The acceptance fixture substitutes only that admission/selection boundary: it
constructs the real local reference encoder for a native fixture base and calls
the production reference-bundle loader for saved bundles. Actual ops, Full
preparation, optimizer, shared loop, save/EMA/state/RNG and continuation run
without numerical substitutes. This is internal lifecycle evidence, not public
API, frontend or official-weight acceptance.

## Implemented and exercised

| Surface | Behavior and bounded CPU evidence |
|---|---|
| Selection | Dense Vision requires a reference-capable encoder and use_reference_images=true; preparation selects Vision independently of decoder/DiT |
| Optimizer/LR | Disjoint vision_encoder group, explicit .0003, global fallback .0002, explicit zero and shared-call LR override; malformed active rates are rejected |
| Gradients/checkpointing | Real Vision-only, Vision+decoder, Vision+DiT and all-three updates; nonreentrant Vision checkpointing; frozen companions remain unchanged |
| EMA | Stable iris_3b_vision dotted names, real shadow values and complete Vision/decoder EMA bundles |
| Latest continuation | Real step2-to4 latest restoration, MNT1/2 and GAS1/2, matching final weights, optimizer moments, counters, EMA and CPU RNG |
| External pending gradients | Named Vision gradients restore bit-exactly from the source run directory to a separately constructed owner |
| Grad metrics | Vision-only gradients report under the Vision metric without contaminating decoder/DiT norms |
| Save capacity | Full first-save budget includes frozen backbone/decoder/Vision weights, output dtype, optimizer state, EMA and pending gradients; measured weight/state maxima remain conservative |
| Preview cleanup | Independent parent/decoder/Vision modes and residency restore after success or owner cancellation |
| No gradient path | A Vision-only update with unreferenced/CFG-null detached conditioning is rejected before flow noise or backward |

The implementation is
[full_vision_training.py](../../backend/core/models/iris_3b/full_vision_training.py),
[the Full adapter](../../backend/core/training/adapters/iris_3b_adapter.py),
[FullParameterTrainer](../../backend/core/training/full_parameter_trainer.py), and
[shared Iris ops](../../backend/core/training/ops/iris_3b_ops.py).
The real lifecycle fixture is
[iris_3b_full_vision_training_test.py](../../backend/tests/iris_3b_full_vision_training_test.py).
The Vision module uses its own trainer alias rather than the generic SigLIP2
vision_encoder attribute, so Qwen image-prefix states do not enter SD's separate
Vision embedding injection or sidecar writer.

## Receipts

Changed backend/test files passed py_compile and real imports of api.routes,
FullParameterTrainer, Iris ops and the Vision ownership helper with the prescribed
CUDA trigger stubs. The first run passed 57 and failed five sample-file assertions:
real samples were saved under samples/, while the assertions searched only the
run root. Recursive checks corrected the fixture. The next run passed 64 cases
in52.75 seconds, including16 new Vision cases,23 shared-reference cases and25
native Full text cases. CUDA remained uninitialized.

The final combined run passed **192 cases in145.17 seconds**, including the
Vision/reference/native Full suites, dormant native component ownership, native
LoRA/ReLoRA/Control text training and strict reference bundles. The only warning
was the existing anyio assertion-rewrite warning. CUDA remained uninitialized.
The final fixture compares all saved/restored optimizer moment tensors, not only
counters.
The earlier Qwen baseline fixture failures documented in the shared-reference
audit are not part of this run; no claim is made that those fixtures were fixed.

## Remaining acceptance work

Public reference flags remain refused; no REST field/default/OpenAPI or frontend
contract changes occur in this slice. TrainingConfig.tsx still restricts Vision
submission to SD/SDXL. Public Iris selection, compatible external Vision sources
and budgets, complete semantic receipts and mismatch refusal must be implemented
before enabling the controls. The pending-gradient check explicitly exercises
the real gradient sidecar restore; it does not prove an interrupted concept/GAS
window's complete public continuation receipt.

Reference-conditioned preview/public generation, LoRA/ReLoRA/Control Vision
ownership, ref-free/null-only Vision-only batch policy, U-net/swap/fused/compile
compositions and official-weight GPU memory/quality/performance remain required.
Preview tests here use native text-only sample prompts while retaining trained
Vision modes and weights; they do not claim an image-conditioned preview.
First-save accounting is conservative CPU arithmetic, not an ENOSPC fault receipt
or measured official checkpoint disk cost. Native frozen Vision remains dormant
unless the reference-capable Full preparation selects it. Owner browser/build/
type-check are pending. The complete requested integration remains active.

## Later source-selection update

The [reference loading audit](IRIS_3B_REFERENCE_LOADING_CPU_AUDIT_2026_10.md)
supersedes the loader-substitution boundary above. Full Vision tests now use the
production native/decoder/Vision factory and substitute only public flag
admission. The nullable budget contract is implemented; public flag admission,
external Vision sources, complete receipts and reference preview/generation
remain open.
