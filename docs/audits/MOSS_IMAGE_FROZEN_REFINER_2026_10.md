# MOSS frozen refiner-only H2D streaming

MOSS Full with an attached or inherited local refiner can select
`latent_refiner_training_mode=refiner_only` and `block_swap_h2d_only=true`.
All DiT weights stay frozen; refiner and owned conditioner leaves stay resident.
Native joint layers stream through the existing frozen conductor and conventional
checkpointed backward. This adds no CPU gradient masters and no mutable-base
writeback. Shared loading, depth dispatch and preflight use one scope predicate.

The actual model must have a refiner, effective refiner_only mode and no
trainable DiT parameters outside that branch. Setup validates this before
conductor allocation; a root pre-hook checks it again before every model call,
including unswapped weights that the layer-local guard cannot see. Checkpoints
bind resident-refiner-and-conditioners ownership and the refiner mode in the
ordinary runtime recipe. Joint/base_only Full and ReLoRA still refuse frozen
H2D streaming. Optimizer warmstart remains resident or host-gradient only.

CPU acceptance uses actual Full trainers, optimizers, conductor, checkpoint
and partition infrastructure with transfer/event/device substitutes.
The matrix uses AdamW/Transformers Adafactor, native/Parent/recomputed hybrid
structures, full-frame/complete-coverage partition execution and frozen/live
Qwen. Resident comparisons cover all model/Qwen/VAE tensors, optimizer states,
EMA, parked owners and resumed LR state. Native masters and every base tensor
must remain unchanged. MNT2/GAS3 checkpoints contain pending gradients and
resume through the real named-state path. Public in-process HTTP create/edit
and YAML preflight cover explicit attach; runtime mode/trainability/missing
branch mutations must be refused before model execution.

No API fields or defaults are added. OpenAPI explains the selectable mode;
the existing training form uses a shared eligibility predicate for both checkbox
visibility and sanitation. Switching to a mutable mode or disabling the branch
clears the frozen setting; selected valid refiner_only values survive editing.
Eleven AST-executed form-state cases cover these transitions. Submit/cancel/error paths
and enum types are unchanged. Physical CUDA memory/transfer/performance,
official-weight quality, browser operation, packed or mixed-precision training
and unlisted depth/compile/precision products remain unaccepted.

Final test/build and retained cleanup evidence are recorded in
data/moss_frozen_refiner_cpu_2026-10.json（非公開証跡）.

Initial CPU runs exposed remaining runtime-refiner and shared-hybrid admission
guards, which now use the actual frozen-refiner conductor and common streaming
scope. Subsequent numerical comparisons exposed an oracle setup error: both
trainers were constructed before the first run, letting its consumed global RNG
reach the second training invocation. Constructing each run immediately before
training restores the same configured seed; initial model state equality is also
asserted. The initial final-UI type check rejected an unknown defaults value
passed to string-array includes; explicit equality guards fix the type boundary
without casts or relaxed checks. Diagnostic logs are preserved.

Final acceptance combines 272 distinct CPU cases (the 25 corrected full-training
cases plus 65 other final cases, 181 shared regressions and census reproducibility).
The UI has 49 contract and 11 state-transition cases, zero type diagnostics and
an exit-0 isolated production build. There is no GPU/browser claim. The final
source-derived option table contains 410 defaults and 450 nested/member rows.

Owner-authorized cleanup removed 2,869 synthetic-weight and isolated
build payload files (5,258,926,126 logical bytes). All
4,400 protected paths remain; 4,397 regular-file hashes match
before/after. Retained configuration/source/input/log/report files measure
38,560,181 bytes. All five owner-specific main tmp roots are marked
cleaned in the ignored shared ledger/CSV. Detailed dry-run and removal manifests
remain at `<PRIVATE_PATH>`.
Main remains read-only at f88332a61; shared dependencies/worktrees and deployed
MOSS weights are preserved.
