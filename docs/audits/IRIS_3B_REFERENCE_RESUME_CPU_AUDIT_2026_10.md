# Iris reference Full semantic continuation (2026-10-11)

> Current public Full reference/Vision admission supersedes historical refusal notes below; see [the public Full audit](IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md). Other-method, generation and GPU gates remain open.

## Implemented contract

Reference-capable Full training now stores a versioned iris_reference_resume
record in its normal training state JSON. The record contains the complete
validated reference recipe (native tokenizer/template/hidden-layer identity,
processor/Vision configuration, special IDs, budget/order/null policy), its
SHA-256, actual reference ON/OFF and sorted names/shapes of all trainable
transformer, decoder and Vision parameters. Residency and export dtype do not
change this semantic identity; learning-rate edits remain supported.

[reference_resume.py](../../backend/core/models/iris_3b/reference_resume.py)
captures and validates the record. [BaseTrainer](../../backend/core/training/base_trainer.py)
validates immediately after reading state, before publishing checkpoint scheduler
attributes or restoring checkpoint RNG/optimizer/EMA state. Missing state or
receipt is refused for reference Full continuation. A reference receipt cannot
be reused by a native/text-only selection. Native legacy continuation without
this record remains supported.

The actual train-call reference flag is recorded separately from constructor
config, so a train-call override cannot silently retain a stale recipe switch.
Trainable layout comes from actual requires_grad parameters, including bridge-only
selection, rather than assuming that configuration booleans describe ownership.

## Bounded verification

[iris_3b_reference_resume_test.py](../../backend/tests/iris_3b_reference_resume_test.py)
uses the actual source loader and Full training lifecycle; only public reference
admission is substituted. It exercises real state publication, external-output
owner restoration, missing state/receipt, strict version/method/unknown keys,
digest mismatch, changed normalization/budget/order/null policy, changed actual
Vision/decoder ownership and constructor/train-call reference switches. Invalid
load_training_state calls leave checkpoint scheduler attributes and Python/Torch
RNG unchanged. The existing real Full Vision suite checks same-recipe latest
weights, optimizer moments, EMA and RNG continuation across MNT/GAS variants.

The combined verification passed **122 cases in69.86 seconds**, covering the new
receipt tests, real Full Vision/latest continuation, native Full resume/text,
shared references and native component boundaries. Changed backend/test files
compiled and real BaseTrainer/reference/API imports left CUDA uninitialized.
Only the existing anyio assertion-rewrite warning was emitted. The final strengthened receipt suite passed **8 cases in4.75 seconds**, including
an actual shared train() resume with an invalid recipe digest and a fail-on-call
optimizer restoration hook. The runner refused before optimizer restore or
publishing a new step4 checkpoint. CUDA remained uninitialized.

The first combined run passed54 cases and exposed one fixture error: processor
image_mean is a tuple, so the mutation fixture must assign a replaced sequence.
The fixture was corrected; no production failure was masked.

## Remaining work

This record is a semantic conditioning/ownership receipt, not a cryptographic
binding of all model/optimizer files or a complete reference-dataset content
manifest. The shared strict batch ledger already records ordered reference
paths, but same-path file replacement and interrupted concept/GAS reference
continuation need specific acceptance. Public reference/Vision admission,
external Vision path/routing, reference-conditioned preview/generation,
LoRA/ReLoRA/Control Vision ownership, official-weight GPU and owner UI/build
acceptance remain required. No API/default/OpenAPI/frontend changes occur here.
The overall integration remains active.
