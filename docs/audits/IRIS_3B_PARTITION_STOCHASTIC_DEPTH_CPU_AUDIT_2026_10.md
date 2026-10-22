# Iris region stochastic depth (2026-10-12)

Native Iris region training now accepts stochastic depth. One trunk mask is drawn
per full-canvas training pair and reused by every region, the Standard Control
branch, and both passes of seam backward. Pixel blocks always execute. Existing
protected bounds, inverted keep scaling and the trainer's 0.35 rate cap apply.
Mask state is local to the call; it does not change sampling configuration.
Ordinary sample/null-guidance forwards execute the full trunk. Null guidance keeps
the existing deterministic teacher policy; the positive region passes share dropout.

The initial gradient oracle exposed a Standard Control seam error: the frozen eval
RGB base honored an explicit mask under no_grad, while its independent Control
branch ran without the mask. The native dispatch now forwards an explicitly supplied
mask in this mode too. Sampling without an explicit mask still executes every block.
The vendored modification is recorded in `vendor/UPSTREAM.md`.

## Verified CPU scope

`iris_3b_partition_stochastic_depth_test.py` has **32 passing cases**:

- Six independent loss/all-parameter/bridge-gradient oracles: 2/4 regions and
  velocity/reconstruction blend weights 0/.35/1. Exactly one mask draw is asserted.
- Eight Control condition/bridge/branch gradient oracles: Standard/LLLite,
  checkpointing off/on and seam weight 0/.3, four regions and weighted outpaint
  normalization. They compare to an independently stitched full-canvas objective.
- Four seam replay probes: both Control kinds, normal/injected failure. RNG,
  scaler application count, input gradients and checkpoint policy restoration
  are checked. Every region and replay uses the shared mask.
- Four actual Full/LoRA lifecycles: 2/4 regions, checkpointing, saved weights,
  sampling, optimizer/RNG continuation versus uninterrupted training. Requested
  .9 is verified to resolve to .35; .2 remains .2.
- Four public request → YAML → runner admission → restored-settings cases:
  Full/LoRA with canonical and legacy region fields; rate/protection fields persist.
- Four actual Standard/LLLite Control lifecycles: 2/4 regions, guidance, seam loss,
  MNT2/GAS2, saved samples, frozen RGB base and latest continuation.
- Two actual native Full/LoRA lifecycles with newly trained global summaries:
  updates, summary artifact restoration, optimizer/RNG continuation and generation.

Run receipts:

- Initial 26-case matrix: 23 passed, three Standard seam-gradient failures in
  12.50s. These failures led to the dispatch fix above; tolerances were not relaxed.
- New matrix's first 26 cases plus existing stochastic-depth and Control-partition
  suites: **117 passed in 63.38s** after the fix.
- The four actual Control follow-ups: **4 passed in 6.31s**.
- Final complete 32-case matrix plus existing region-training suite:
  **72 passed in 55.89s** (32 new + 40 existing).

All runs used the repository venv, API-first imports, CUDA triggers stubbed and
one CPU thread. Changed backend files pass py_compile and real imports; CUDA stays
uninitialized. OpenAPI descriptions match Pydantic fields. Frontend help was
statically reviewed and syntax-parsed; no new default or state transition was added.
Owner frontend build/type-check/browser acceptance remain pending.

## Limits

Residual/hybrid U-Net stochastic depth remains refused by the existing rewiring
contract. Region Block Swap, TREAD, REPA, folded BlockSkip, crop decode and extra
regularization remain pending. The matrix does not establish official-weight GPU
memory/speed/quality, BF16/packed/reference combinations or public worker operation.
Main remained untouched at `7d24f2933e2fbfeb6c39ce16bd625a2d5564e375`, with the
preexisting untracked `cache/`. No server was started or restarted.
