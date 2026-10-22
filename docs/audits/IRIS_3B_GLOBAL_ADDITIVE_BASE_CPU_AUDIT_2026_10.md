# Iris additive summaries on a saved Full base

Date: 2026-10-12. This supersedes the earlier saved-global Full base LoRA refusal.

## Implementation

With global summaries explicitly enabled and dimensions matching the saved base,
LoRA freezes the existing summary module and creates a separate zero-output
summary module. Both are added to the native patch embedding. The additional
module is owned by the existing architecture-neutral FullModulePayload alongside
ordinary adapter branches. The original summary weights never enter optimizer
groups; the additional parameters are owned exactly once. Full and Control keep
their existing summary behavior. ReLoRA's previous global-summary limits remain.

The LoRA artifact retains the existing summary declaration and payload key names
for its additional module, plus sushi.iris.partition_global_base identifying the
frozen base summary weights. Identity hashes sorted tensor names, shapes and
canonical FP32 values. Loading a Full artifact records the original source digest
and the loaded precision's fingerprint: inference casts preserve source identity,
but subsequent tensor changes invalidate that association. The identity binds
the global-summary component, not the entire denoiser file.

Generation validates the required saved summary identity, leaves the original
module intact and adds the payload using request strength/step range. Missing,
wrong or changed-base identity is refused atomically for generation and training
resume. A payload trained without a saved summary retains its original behavior;
it cannot silently replace a saved summary. Hybrid structural payload strength/
range restrictions remain unchanged.

## CPU evidence

- Six adapter families: LoRA/LoHa/LoKr and their decomposed variants. Actual
  updates, frozen base tensors, unique optimizer ownership, saved delta values,
  generation equivalence, zero/half/negative/duplicate strength, step range,
  checkpoint restoration and wrong/missing/changed base atomicity pass.
- FP32 and BF16 loading of the same Full source retains its identity and admits
  the recorded adapter. This is loading precision, not republishing a different
  precision's weights as the same source.
- Native/residual/hybrid, two/four regions: actual LoRA trainer updates,
  checkpoint/generation rollback, optimizer continuation and uninterrupted
  comparison pass from saved nonzero summary bases.
- A separate native case genuinely trains/saves/resumes a Full summary model,
  then runs LoRA partition training, saved-adapter generation and optimizer
  continuation from its trained step-4 artifact.
- Public request/header preflight (single/sharded), canonical/legacy YAML and
  runner/edit restoration admit the new LoRA boundary and retain invalid-rank,
  disabled-summary and missing-ownership refusals.

Initial run: 55 passed,6 failed (127.89s). The six new partition cases hit the
older test helper's expectation that the original summary was trainable. The
helper now explicitly verifies additional-module optimizer ownership and frozen,
unchanged original weights. Final native/LoRA/global regression:
**91 passed,2 deselected (130.53s)**. The excluded two AOT cases had passed in the
initial run. Final public contract and genuine Full-to-LoRA follow-up:
**13 passed,49 deselected (15.34s)**. These are separate scoped runs.

All changed backend files compile and genuinely import after API routes with
CUDA triggers stubbed. OpenAPI parses and the updated global-summary Field
and spec descriptions match exactly. TrainingConfig explains additive ownership,
matching dimensions/base and existing hybrid limitations. Its TSX syntax passes;
static review retains method/training gates, API types, canonical/default/legacy
fields and submission behavior. No owner build/type-check/browser receipt.

## Remaining gates

CPU tiny FP32 training and scoped BF16 source loading only. Official-weight
GPU/memory/quality, public subprocess/live TCP, reference-conditioner combinations,
packed saved-summary base conversion, broader precision/swap compositions and
owner UI/build remain pending. Existing Iris U-Net/hybrid implementation is reused;
main's ongoing work is untouched.
