# MOSS compact Full optimizer carry

MOSS compact region conversion can publish paired Full weights, named optimizer,
training-state and optional EMA sidecars at an optimizer boundary. It supports
new compact branches on aligned flat sources, augmentation of existing pooled
regions and insertion of native/fine steps into equipped compact sources.

## New owners and preserved state

Fresh fine parameters inherit only their optimizer group policy from the native
block at the corresponding source interval. Inserted fine steps prefer their
existing fine-step counterpart's group. No donor moments, per-parameter age or
clip scales are copied. Surviving native and structural moments remain mapped
by persistent names. Gradient-history owners use the actual target shape/dtype;
new owners start without historical clip values. New EMA entries start from the
actual initialized parameter while existing shadows and update cadence remain.

The sidecars retain the run's source RNG, scheduler, dataset/MNT/GAS position and
strict recipe. Exact continuation does not authorize unrelated setting changes.
A newly pooled interval changes model execution and may need fitting; successful
state carry is not a claim that its denoising function matches the flat source.

Saved latent buffers must be BCHW and aligned with the target packed grid.
Unaligned buffers fail before publication; they are not silently resized or
regenerated. Future inputs also need to satisfy the target topology's spatial
alignment. Source model and optimizer files remain unchanged by publication.

## Full transition before the first carried update

A carried checkpoint can enter the existing explicit Full flatten/width-change
path before its first new update. The depth marker still validates the original
carried owner set, optimizer algorithm, converted source recipe and EMA cadence.
Hash-bound structural shapes validate source EMA tensors even when the target
has removed or resized those modules. Only structural owner differences are
accepted. Existing Full named-state and source-recipe validation then restores
compatible moments and creates fresh branch slots. Ordinary continuation after
the resulting checkpoint needs no transition flag.

## Verification and limits

The CPU receipt（非公開証跡） records exact tests,
failures and corrections. Existing independent AdamW and Schedule-Free update
oracles run against actual trained source checkpoints. Tests compare surviving
moments, newly empty slots, EMA, RNG, next updates and later ordinary replay.
Grouped AdamW/Adafactor use the established CPU transfer substitution; this does
not establish physical GPU offload behavior. Schedule-Free checks use the CPU
nonquantized implementation and retain averaging-group split/merge refusals.
Schedule-Free topology transitions before the first carried update, other
precision/offload/optimizer products, official-model quality/speed/VRAM and
browser operation remain pending.

Changed backend files pass py_compile and actual API/trainer imports with CUDA
triggers stubbed. CUDA remains uninitialized. Existing API fields/defaults are
used; this change adds no frontend code and claims no new frontend build or
browser verification. Probe configuration, source and logs are retained; new
payload candidates are measured in the shared ignored ledger.

Latest distinct CPU outcomes: 54 passed, including 13 new compact carry cases.
Final combined run: 52 passed; source fine-EMA refusal run: 2 passed.
The first 3 failures identified unsupported fresh owners; a later flat-source
failure exposed incompatible saved-grid geometry. Both corrections and
independent negative tests are retained in the receipt.

New cleanup proposal: 1,230 payload files / 1,358,856,598 logical bytes;
1,690 configuration/source/log files protected. No deletion occurred.

Schedule-Free immediate Full topology transitions were subsequently implemented
and CPU verified in [the follow-up](MOSS_IMAGE_COMPACT_SF_TRANSITIONS_2026_10.md).
