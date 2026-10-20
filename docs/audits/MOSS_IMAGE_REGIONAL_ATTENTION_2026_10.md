# MOSS Regional Attention

The existing regional `attention` selection now executes a native MOSS joint
attention port. `cfg` retains the separately predicted masked-CFG implementation.
There is no fallback warning. Existing defaults, parameter names and endpoints
are unchanged; OpenAPI and UI describe both methods and their actual cost.

## Joint-stream contract

Regional captions are separately encoded and refined, then held read-only during
the joint body. Each native block applies its current norm/modulation, K/V
projections and key norm to those features. There are no regional queries or
joint FFN updates. Image queries attend over baseline K/V plus regional K/V with
additive `log(strength*mask)` bias on the new columns. Exactly zero query weights
exclude those columns. Existing caption queries see baseline K/V only.

This is a per-block, same-input constraint, not a guarantee that complete model
predictions outside the query gate equal an unconditioned image: later image
mixing can carry regional changes into other image and caption states. Final
known-pixel preservation continues to follow the edit mask and paste policy.
The main prompt, caption refinement, image positions and native RoPE are not
shifted by appending regional caption keys. The additional caption positions
start at the true positive caption length, including a longer NAG-negative row.
The NAG-negative image queries have zero regional weight; CFG negative regional
captions are handled independently when that branch is actually evaluated.

Spatial weights use the existing bounded feather mask captured before outpaint
corner relaxation. Each physical U-Net/Parent grid receives nearest-resampled
weights; partitions crop from full-canvas coordinates first. Mean/detail blocks
repeat regional K/V with caption copies. Packed image attention removes the
redundant copies alongside main caption copies, retaining pooled caption mass
at zero phase gains and factor two. Packed attention gates every phase query;
CNN variants add regional K/V to their image/caption attention term. The native
image-local terms and caption updates retain their existing operator contract.

## Runtime ownership and cost

Conditioning scopes are per forward and restored on exceptions. Every layer
uses its currently loaded adapter/base weights; there is no persistent projected
K/V cache. Caption profiles refresh through the existing conditioner windows.
Style reference captures omit regional conditioning; target positive/SLG calls
include it. Style, NAG and regional contexts compose without changing native
sequence lengths. Existing operator/Style refusal remains in force.

The port makes no extra DiT prediction calls. Regional refinement and per-block
K/V projection add work. Additive masks are built in bounded query chunks with
complete baseline/regional keys (at least one row), respecting user query-chunk
limits. Dense-mask kernel fallback remains the shared attention conduit's job.
Inactive strength/masks do not run extra caption refinement or draw RNG.

Actual receipts record method, per-image application, caption lengths, physical
grids and aggregated attention-call counts; the CFG extra-evaluation count stays
zero for `attention`. PNG, DB and gallery show the effective method. A related
runtime fix applies BDR after regional composition and SSC, so those later clean
corrections can no longer overwrite an earlier BDR projection.

## Verification and remaining gates

The companion `data/moss_regional_attention_cpu_2026-10.json` records independent
NumPy attention/packed-phase oracles, FP32/BF16 same-block caption and zero-query
checks, NAG true-length positions, phase mass, Parent/partition grids, all twelve
solvers and three sigma grids, no-extra-prediction counts, Style capture
separation, AOT and selected native/ConvRot/U-Net/LoRA/Control host streaming.
It also records inactive identity, exception restoration, bounded mask scratch,
Qwen window, swapped-codec and batch/metadata acceptance.

These are CPU fixture and source checks. Physical CUDA transfer, official-weight
quality, speed/memory, browser use and unexercised combinations remain pending.
The main checkout was inspected read-only: its latest shared rewiring/operator
source remains `152392c9d` / `a3aff82d0` at this acceptance.

Generation now sets eval after adapter installation for the duration of a request
and restores each original module flag in cleanup. This also covers factory-built
swapped-codec models and nonuniform child flags, including failure paths; the
regional inference guard remains strict. The codec acceptance initially exposed
four models carrying training flags, and the subsequent generation/Style suite
verifies the fix.

Latest results aggregate **620 passing CPU cases**, including **105 new Regional
Attention cases**, across the recorded runs. This is a case-by-case latest-result
aggregate, not one green full invocation. Four codec failures were repaired by
request-scoped eval and mixed-mode restoration; the 280-case acceptance run
passes, and a final AOT case verifies attention counters equal eager counters.
Changed Python files are compiled and real API/trainer/Control modules imported;
the runner asserts CUDA remains uninitialized. Frontend source review, **39
contract tests**, isolated type-check and production build pass (exit 0).
Browser operation was not run. The **410 top-level / 450 expanded training-default
assessments** remain unchanged.
