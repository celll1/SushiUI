# Iris native folded regions with Block Swap (2026-10-12)

## Implementation

Native Iris region Full/LoRA and Standard/LLLite Control can combine Folded
BlockSkip with Block Swap. The no-grad full trunk pass captures the detached
leading/trailing residuals; the middle gradient pass trains only the retained
trunk. Pixel refinement remains trainable. The existing region accumulation
scope holds weights fixed until the conventional optimizer boundary and moves
managed gradients to host buffers. Skipped leaves do not participate in the
backward graph and do not delay the existing mutable update fence. Standard
uses matching folded spans in its independently streamed branch.

The Iris-only validator and shared trainer constructor permit this combination
only when region training is enabled, including its token-threshold full-frame
fallback. The shared constructor checks the model architecture before allowing
its exception. Other architectures and ordinary non-region folded swap retain
the previous refusal. Native topology is required; residual/hybrid folding,
TREAD, stochastic depth and fused region updates remain refused. REPA taps must
lie in the retained middle. Existing CUDA, checkpointing, mutable transfers,
CPU-capable conventional optimizer and zero-group conditions remain mandatory.
No new parameter/default/optimizer path or transfer engine is introduced.
Host gradient buffers and blocking copies retain the extra-RAM/transfer cost
recorded in the earlier region Block Swap audit. No physical CUDA speed/memory
or quality benefit is claimed.

## CPU evidence

The tests use the actual shared mutable CPU engine/fences, ring sizes1/2,
explicitly observed transfers and clean cache/active/backward ownership.
Full oracles compare model/bridge/text gradients, main/auxiliary losses, crop
metrics and RNG with an independent resident stitched-core objective. They
cover count2/4, front/back/both/neither folded edges, crop plus SNR/Energy.
Control oracles cover both kinds and all four edge policies with crop,
regularization, aligned condition gradients and nonzero full-canvas seam loss.
The Standard branch also has real mutable ownership.

Actual native Full/LoRA AdamW cases exercise front/back folding, MNT2/GAS2,
save2/latest continuation to4 and compare against uninterrupted step4. The same
matrix covers threshold full-frame fallback. Additional actual cases train and
restore global summaries with crop/regularization and REPA projectors with
sidecar/latest/optimizer loading. Actual public Standard/LLLite request/YAML/
runner cases combine folded swap with REPA, MNT2/GAS2, save/latest and exact
optimizer/projector restoration. Full/LoRA canonical/legacy aliases are checked
through public request/YAML/edit restoration. Shared-constructor foreign-model
checks retain the old rejection before model weights load.

The initial scope had18 fixture failures and30 passes: the Full comparison
fixture reset the original checkpoint prefix during conductor setup, while
Control REPA used a correctly refused tap in the skipped front span. Preserving
the original prefix and selecting a retained middle tap yielded **48 passes in
46.01s**. The initial extended run had370 passes and3 failures in238.61s:
two legacy-alias cases and the existing stale capability example. A selected
rerun passed70 backend cases and exposed the frontend fixture's missing frozen
Vision value. After correcting the alias/example/fixture and adding explicit
alias-conflict checks, the final scope passed **375 tests in236.40s**:
**58 new and317 existing**. Existing scopes include floating/packed folded
outputs/gradients/RNG/ownership, actual Full/LoRA/Control continuation and
preload gates, ordinary folded regions, conventional region swap and served
capabilities. The served test executes **8 frontend adjustment cases**, all
passed with zero skips. Expected anyio rewrite warning remains in the run log.
The387-default census check retains288 CPU partial,5 GPU partial,3 shared
notices,86 foreign-architecture,1 nonapplicable and4 tested refusals.

The first extended regression found a public legacy-alias error: the depth-aware
folded validator included unset canonical defaults before alias normalization.
It now uses explicit request fields, preserving real explicit conflicts while
accepting legacy region settings. The served capability regression also exposed
a missing dense Vision freeze entry in the OpenAPI example. The example is
synchronized, and the frontend fixture includes the existing frozen component
value. Eight actual capability-driven frontend adjustment cases now cover
folded swap preservation, dense Vision freeze, invalid geometry/encoding
correction and deferred/restored state. They do not accept illegal folded
TREAD/dropout combinations or replace owner build/type-check/browser checks.

OpenAPI was updated before opening the gate. The Folded BlockSkip and region
help now describe the same native-only conventional-optimizer exception.
The stale frontend instruction to disable Iris region training is removed.
Central defaults and API/frontend types are unchanged; option transport,
canonical/legacy restoration, capability visibility, selection/save and error/
cancellation paths were statically reviewed. Backend compilation and real
API-first imports use the repo venv with CUDA untouched. API/OpenAPI description
parity and TS/TSX syntax parsing pass. Owner build/type-check/browser acceptance
is a separate pending gate. No server was started/restarted; main is untouched.

These are tiny FP32/synthetic teacher fixtures and CPU transfer emulation.
Official-weight CUDA/BF16/packed, reference, broader outpaint/summary/REPA
compositions and live worker/UI acceptance remain open. CPU evidence does not
accept the physical CUDA implementation or every exposed optimizer.

## Subsequent actual REPA auxiliary acceptance

The native Full/LoRA folded+swap projector continuation cases now explicitly
enable crop MSE and both absolute-mode regularizers and observe positive
whole-canvas losses through the corrected common driver. Projector ownership,
sidecar/latest and optimizer-load assertions remain. This is a two-case CPU
MNT1/GAS1 composition, separate from the earlier gradient and MNT/GAS receipts.
See [common REPA auxiliary audit](IRIS_3B_COMMON_REPA_AUXILIARY_CPU_AUDIT_2026_10.md).
