# MOSS Cautious updates and VE optimizer residency

## Changes

Cautious RingBuffer AdamW and Lion now consume the flag in their floating
fallbacks. AdamW masks only the update direction; its persistent first moment
remains the raw exponential average. The CUDA source follows the same ownership
rule before quantization. Lion masks its update direction and keeps a zero
sign at zero, including in the CUDA source; previously the ternary turned masked
zeros into negative updates. These shared optimizer corrections affect all
architectures using these paths, including ordinary Lion zero directions.

AdamW retains the existing CUDA kernel's normalization within each 256-element
block, using the valid element count in a short final block and a 1e-3 clamp.
This is a block-normalized variant, not the authors' whole-tensor normalization.
The independent NumPy oracle intentionally models that declared variant.
The [authors' AdamW implementation](https://github.com/kyleliang919/C-Optim/blob/main/c_adamw.py)
and [Lion implementation](https://github.com/kyleliang919/C-Optim/blob/main/c_lion.py)
provide the update/moment distinction; see also the
[Cautious paper](https://arxiv.org/abs/2411.16085).

Active MOSS Cautious runs bind `moss-cautious-update-v2` into the architecture
runtime recipe. Legacy active-Cautious checkpoints have a different recipe and
require a fresh run. Inactive Cautious adds no recipe member. This does not
establish continuation compatibility for legacy runs of other architectures.
Schedule-Free and Cautious remain mutually exclusive. No API field or default
was added; OpenAPI describes the corrected behavior and continuation boundary.

VE temporary offload now uses the existing component optimizer parking scope.
It considers every fused optimizer, recursively parks only owned CUDA tensor
state, and restores each original device. CPU bulk buffers and CPU scalar steps
retain their objects; unrelated components remain untouched. Repeated CPU
requests reuse the same scope. Transfer errors propagate instead of being
silently ignored. This is a paired temporary offload, not arbitrary device
migration for an optimizer.

## Evidence and limits

`moss_image_optimizer_residency_cautious_test.py` contains 30 CPU cases:

- Twenty independent AdamW/Lion numerical oracles: Cautious on/off, sizes
  1/255/256/257/513, four signed/zero-gradient steps, decay and stored moments.
- Two symbolic VE residency cases: single/fused ownership, nested scale state,
  host buffer identity, scalar placement, original device restoration and
  unrelated-component isolation. Symbolic devices perform no CUDA transfers.
- Eight actual parent-hybrid MOSS Full/LoRA/FP32 ReLoRA/Control training cases
  with AdamW/Lion floating RingBuffer fallback. MNT2/GAS3 checkpoints resume
  from a pending accumulation boundary; final parameters, optimizer state,
  applicable EMA and preview generation are checked. The saved/current recipe
  validator rejects a missing corrected policy.

The CUDA extension factory is stubbed and `use_8bit=False` in numerical and
MOSS integration cases. Thus these tests establish floating update semantics
and architecture wiring, not quantized CUDA trajectories. Existing shared
host-state tests separately check allocator/resume ownership and dispatch.
Physical pinning, DMA, quantized kernels, official-weight quality/performance
and remaining combinations require GPU acceptance. No GPU was used.

Frontend source review checked API types, serialized fields, RingBuffer-only
visibility, optimizer-switch reset and Cautious/Schedule-Free mutual exclusion.
No frontend source changed. The installed TypeScript no-emit check passed
with exit code 0; production build and browser acceptance were not rerun for
this backend-only patch. Previous build results remain separate. Earlier four warmstart required-values baseline failures remain
recorded in the external-structure audit; this patch does not repair or suppress
them.

Final command results and file hashes are recorded in the
CPU receipt（非公開証跡）.
The training census retains 410 top-level defaults and 450 rows; only the two
optimizer assessments change from `shared_unexhausted` to conditional CPU
acceptance. This does not mean every option combination is accepted.

The initial broad command reported 314 passed, 15 failed, 9 skipped and 8
subtests passed. Ten host-state failures reproduce with identical messages on
an independent archive of unchanged HEAD `16ee46e8b`: that CPU harness uses
unpinned buffers, while the current production census requires pinned bulk
state. The baseline command reports 25 passed, 10 failed and 8 subtests passed.
Production pinning checks remain strict. Four other failures came from an older
floating-path test constructing the CUDA extension without a stub; its fixture
now stubs the extension factory. One source assertion now follows the separate
masked direction while retaining the once-only bias-correction check. Numerical
tolerances and reference equations are unchanged. Final rerun counts are in
the receipt; skipped physical-CUDA tests are not accepted as passes.

The final broad command reports **319 passed / 10 failed / 9 skipped**, plus
8 passing subtests. All ten failures match the independent HEAD baseline by
fully qualified test name and exact failure message. The overall broad command
therefore exits nonzero; it is not a successful full-suite result. All 30 new
cases pass, and the five updated bias-correction tests pass. Changed Python
compilation and actual guarded imports complete before pytest; CUDA remains
uninitialized after it. Frontend `npm.cmd run type-check` exits 0; OpenAPI YAML
parses and census comparison proves only the two intended rows changed.

After both Python processes ended, seven existing dedicated fixture/archive
roots were inventoried as literal children of the workspace tmp directory,
checked for reparse points, and removed. Logs/XML and their hashed receipt were
retained. Three older named roots were already absent. No deployed model or
user data was removed.
