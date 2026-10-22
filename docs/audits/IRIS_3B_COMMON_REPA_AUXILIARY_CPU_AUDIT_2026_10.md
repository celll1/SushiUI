# Iris common REPA helper auxiliary-loss CPU acceptance (2026-10-12)

## Coverage correction

The common `iris_3b_repa_test.py` actual Full/LoRA helper accepted region crop
and SNR/Energy configuration but its direct train call did not initialize the
regularizers or forward the crop arguments. Earlier REPA projector update,
sidecar and optimizer observations retain their scope; they did not establish
that those auxiliaries were active in that helper. Independent loss/gradient
oracles and the separate actual region MNT/GAS continuation helper are unaffected.
Production train_runner already initializes these losses and forwards crop
arguments. This patch changes tests and receipts, not the production algorithm.

The Full/LoRA helper now uses the real regularizer initializer and configured
CROP_LOSS_KEYS. When enabled, it requires positive crop loss and finite calls
to both regularizers on complete32px RGB canvases. Existing projector ownership,
LR, sidecar, latest/explicit resume and optimizer-load assertions remain.
The public region Control helper now enables crop MSE and both absolute-mode
regularizers, uses the same initializer/argument forwarding and requires
positive crop/SNR/Energy execution. It covers Standard/LLLite native, residual
and hybrid, with conventional native/residual swap and native folded subsets.
Full/LoRA and public Control use a frozen synthetic16px teacher and FP32 CPU.
No official teacher, physical CUDA or quality claim follows from these fixtures.

Packed Control reuses the corrected common helper instead of duplicating
regularizer initialization in an observer wrapper. Its own positive-call spies,
frozen packed-byte, learned generation and complete-bundle checks remain.
This keeps actual loss execution a property of the shared test driver.

## Validation

Related regression scope:74 passed in262.96s. After that run, the two native
Full/LoRA folded+swap REPA cases were extended to explicitly enable crop MSE and
both absolute-mode regularizers; the focused rerun passed2 cases in4.07s.
The Full/LoRA helper additionally requires positive regularizer calls for
explicit absolute penalty modes. Those two cases establish this additional
auxiliary composition with projector/LR/sidecar/latest and optimizer loading;
they do not establish MNT2/GAS2 numerical parity for Full/LoRA with that
composition. The public Control cases retain their stated MNT2/GAS2 lifecycle.
Four packed native-folded LLLite cases emit the known output-gradient backward
hook warning; the remaining warning is anyio assertion rewriting.
Changed tests compile and real API/training imports use repository Python with
CUDA-trigger stubs. CUDA remains uninitialized. No frontend or API/default
changes are made. Owner frontend build/type-check/browser acceptance stays open.

This extends bounded actual-trainer auxiliary acceptance. It does not supersede
the separate packed Control numerical continuation receipt or establish every
REPA/routing/folding/swap/reference/summary/decoder/EMA combination. Hybrid swap
and residual/hybrid folding retain their existing refusal. Physical CUDA/BF16,
full-worker and official-weight extended composition gates remain open.
Main's checkout is unchanged.
