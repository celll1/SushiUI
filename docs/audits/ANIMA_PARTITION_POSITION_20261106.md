# Anima direct position conditioning — 2026-11-06

The owner requested an architecture improvement that can continue from the
existing partition-trained model. The identified gap is that local self-attention
RoPE preserves relative geometry while a common coordinate offset cancels from
QK scores. Absolute coordinates previously reached the image stream only through
global-summary attention. Similar summaries can therefore weaken the spatial
signal, especially at the initial noisy state.

## Implemented boundary

An opt-in direct coordinate projection runs beside the existing global adapter.
It adds global normalized xy and four fixed sine/cosine frequency pairs per axis
through a zero-initialized `18 -> D` Linear. It reads no image content and does
not depend on summary diversity, text or noise level. Local input boxes use
full-canvas coordinates, including halo. Identical global patches receive the
same features across different region plans.

The first forward after attachment retains the legacy prediction. Existing
parameter identities, names, shapes and values are retained. Named optimizer
restoration matches every existing tensor and marks only the new projection
fresh. New saves declare schema 3 and restore the branch in partitioned
generation. A declared but absent or nonfinite position weight fails loading.
Legacy schema 1/2 artifacts retain their old behavior without opting in.

The training option is `anima_partition_position_enabled`, false by default.
API/YAML preflight requires Anima Full fine-tuning, `train_unet`, region training
and global summaries. The training editor exposes the option and states that
saved architecture survives clearing the request flag. Generation needs no
request flag because the checkpoint owns the architecture. No running production
configuration or process was changed during implementation.

At D2048 the new tensor has 36,864 elements, or 144 KiB of FP32 weights. Local
features and projection results add runtime work and allocations; CUDA speed and
memory improvements are not claimed. This change does not establish image-quality
recovery or introduce semantic layout assignment between regions.

## Verification

Verification uses synthetic CPU inputs and tiny checkpoints, with CUDA
initialization stubbed. The tests cover legacy zero-start equivalence, parameter
identity and RNG preservation, FP32/BF16/FP16 and CPU BF16 autocast, position
distinction with collapsed summaries, independence from noise content, overlap
consistency, nonzero new-weight gradients and strict metadata restoration.
The final combined CPU regression suite passed 1,111 cases, including the
position and [condition-composition checks](IMAGE_CONDITION_COMPOSITION_20261106.md).

The continuation test loads a legacy checkpoint, adds the branch, restores
AdamW moments by name with deliberately reordered live parameters, checks every
old state tensor exactly, and executes an update with only the added tensor
starting at optimizer age one. Combined U-Net partition backward, full checkpoint
writing, native-IO conversion and target-channel folding are also exercised.

Frontend checks use an isolated working copy and the existing dependencies.
Type-checking and the production build passed. The initial sandbox attempt could
not create its dependency junction; the same command passed with execution
permission. Browser interaction and production CUDA generation were not run.

Private command logs, small synthetic checkpoint round trips and isolated build
outputs remain in the registered ignored probe directory. Per-item images,
captions, tags and production paths are excluded from this report.

## Production activation attempt

The owner subsequently authorized a normal stop, activation and production
resume. Training saved normally at step 274322. The only saved YAML change was
`anima_partition_position_enabled: true`; all other settings were preserved.
The restarted trainer restored all 942 existing named optimizer states and
marked only the added position weight fresh, with its configured 200-update
warmup. Existing parameter learning rates retained their configured values.

The attempt failed before the first backward: the saved concept-exposure
priority decision did not match the rebuilt plan. The strict admission check
was retained. This is not evidence of a position-gradient or CUDA failure, and
production updates and saved position moments have not yet passed acceptance.

The initialization exception also exposed a shared save defect: emergency save
overwrote the same-step checkpoint's training-state sidecar before the batch
plan was admitted, replacing its completed cursor and plan with incomplete
initialization state. No training update occurred, but the latest exact batch
order could not be recovered from the retained evidence. A complete copy of
that sidecar had not been made before the activation attempt. The owner then
explicitly authorized a new dataset epoch, preserving weights, optimizer moments
and exposure history.

The shared interrupt and exception handlers now preserve the selected source
bundle when no backward has completed after resume. Partial-update quarantine
keeps precedence. Tests execute both actual handlers against a synthetic
on-disk bundle and assert that its files remain unchanged. The focused
checkpoint, priority and admission suite passes 50 CPU cases; compile and real
import checks leave CUDA uninitialized. A broader legacy suite has 15 failures
that also reproduce against the unmodified pre-fix source, including outdated
architecture census and recovery harness assumptions; it is not reported as
passing. Future activation probes must retain
the complete state sidecar before dispatching resume, alongside configuration
and named-optimizer evidence.

## Durable state protection and approved recovery

The shared trainer now backs up complete raw state bytes before restoration and
same-step replacement. Atomic content-addressed snapshots are verified, reused
for identical bytes and kept in protected local history. A failed snapshot aborts
the operation. This complements the admission guard: one prevents the known
overwrite, while the other preserves recovery data for other save failures.
Neither copies model/optimizer weights or runs inside a training iteration.

The recovery request is bound to the complete failed state by a canonical digest.
It explicitly rebuilds epoch/batch bookkeeping from zero, retaining step 274322,
the existing seed, exposure history, scheduler/optimizer state, saved configuration
and stop target 7829039. Pending gradients/runtime, strict/ledger policies and
nonstatic crop/packing cases refuse recovery. The receipt is consumed once and
persisted as provenance; it is not an implicit admission bypass.

The final related CPU suite passed 160 cases. It covers complete raw-state
preservation, failed and corrupt snapshots, same-step overwrite, receipt tampering,
one-time consumption, history retention and actual shared admission. Production
state metadata also passed CPU admission without loading images or CUDA; count
preview was stubbed, so live plan rebuilding and position updates remain pending
production acceptance.
