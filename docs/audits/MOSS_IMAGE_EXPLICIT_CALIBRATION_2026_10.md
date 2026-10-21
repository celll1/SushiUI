# MOSS independent-source output calibration (2026-10-21)

## Port and boundaries

Main `b526374b2` is ported into the branch's strengthened native-initialization
transaction. `calibrate_architecture_output` accepts an independent original
source, a private candidate, fit/held-out FitExample records, explicit selected
parameters, separate prediction callbacks and a nonempty physical output contract.
It handles flat, pooled, Parent, edited-depth and changed-operator candidates;
callbacks own genuine codec/head/input mappings. Equal shapes do not prove equal
coordinates, normalization or clean/velocity/epsilon meaning.

Source outputs are captured in eval/no-grad, detached and cloned to CPU before
candidate updates. Selected candidate storage cannot alias any source parameter
or buffer, even through distinct Parameter objects/views. Frozen shared
conditioners remain legal. The fitter restores source module modes and CPU/CUDA
Torch RNG, never installs the reference in the candidate and retains no teacher
outputs for inference. Known active block/offload conductors in either model or
nested children refuse; callers must still isolate models from arbitrary custom
hooks and manage bounded examples/placement.

Implicit native-topology bypass now refuses depth/operator edits: disabling
pooling cannot undo deleted layers or substituted attention. Independent-source
calibration is required for those references. Parent/multiscale runtime support
is still decided by each port; this numerical primitive does not enable missing
structural combinations. Main `2e811ec57` Parent multiscale support is a separate
remaining MOSS port.

This remains an offline Python numerical primitive, consistent with main. It is
not a new REST job or API parameter. Existing public hybrid/depth/operator paths
keep their own initialization/publication and are regression checked. Callers
own physical mappings, actually disjoint data/prompts, independent source
rollouts, acceptance criteria and separate publication. Source optimizer/RNG/run
position is not imported; accepted calibration needs a compatible fresh optimizer.

## Numerical and transactional protections

FP32/BF16 selected parameters are supported; FP16 selected weights refuse. BF16
defaults to the existing StochasticAdamW FP32-arithmetic/stochastic-writeback
optimizer. The optimizer must be fresh and own exactly the selected parameters.
Backward is restricted to those parameters, avoiding gradients and consumed
backward graphs in caller-owned inputs/conditioners.

The MOSS branch's prior safeguards remain: Python bool numeric-control refusal,
nonempty/finite floating references (including integer/bool refusal for direct
Tensor returns), FP64 held-out reductions, nonfinite fitted-
parameter rejection, and released optimizer gradients/work tensors before review.
Loss transforms affect fitting only. Null relative-RMS bounds still require
finite held-out predictions and the caller's generation acceptance callback.

Recursive coarse execution covers nested preservation owners. All gate/boolean
retirement states are snapshotted; rejection, exceptions, late cancellation or
partial multi-owner retirement restores every selected weight and preservation
state, training/gradient flags and Torch RNG. Accepted becomes true only after
all retirement/check-cancel steps succeed. Rejection retains the candidate
structure; it does not reconstruct the original graph. The new
candidate_weights_restored receipt makes that explicit; source_weights_restored
remains its legacy alias. A callback that replaces structural ownership or mutates
unselected state violates the private-candidate contract; discard such a candidate.

## Real MOSS CPU evidence

The initial shared/native regression passed 73 cases. The first MOSS fixture
incorrectly assumed an output bias; MOSS has a bias-free final projection. It
was corrected to select actual floating head weights, without product changes
or relaxed tolerances. Failed diagnostics remain retained.

MOSS-specific coverage includes FP32/BF16 flat, actual layer deletion/insertion,
CNN and packed-attention operators, Parent/gated structure and actual ConvRot
reload; original-source predictions/weights/gradients remain unchanged. It checks
source-buffer aliases, legal frozen sharing, nested conductor refusal, declared
clean-coordinate mapping, unchanged caller-input gradients, and partial two-owner
teacher-retirement cancellation/exception recovery.

A nonzero 10% head perturbation illustrates why generation review is separate:
after 256 tiny-fixture updates, held-out prediction relative RMS improves from
about 0.1 to 0.00803/0.00789, but two actual cached-source Euler rollouts differ
by maxabs 0.01644/0.01994. The unchanged 0.01 generation bound rejects the
candidate and restores its weights. A constrained 10% native-norm correction
meets the same bound (4.77e-7/2.38e-7), is accepted, saved separately and strictly
reloaded. These are synthetic physical-coordinate mechanics, not official-weight
quality, generalized knowledge retention or universal calibration convergence.

The final combined regression passed **209 CPU cases** with real API/trainer
imports, py_compile of changed Python files and CUDA asserted uninitialized.
It covers the imported architecture routes, native/MOSS calibration, hybrid
initialization and existing MOSS depth/operator conversion. **63 frontend
contracts passed**; isolated type-check (zero diagnostics) and production build
with normal lint/type gates exited 0. Static review found no new REST/default/UI
surface: the primitive is private numerical work and the existing operation
paths remain unchanged. Browser operation is separate and unverified.
GPU/official-weight quality, physical transfer/performance and unlisted
compositions remain pending.


## Owned cleanup

All seven registered roots were terminal before fresh path/reparse/link/file-
identity/hash/process checks. Source, settings, logs, XML, frontend reports and
both successful/rejected generation-review JSON receipts remain retained.
Embedded headers were archived from 919 synthetic safetensors packages;
non-tensor optimizer metadata/scalar counters were archived from 84 files with
weights_only=True (no unreadable records).

Owner-authorized cleanup removed 1,151 synthetic/build payloads totaling
**2,417,781,505 logical bytes**. All **2,232 protected paths** survived and
**2,231 regular-file hashes** matched. Retained root content measures 8,361,888
logical bytes. The shared ledger and companion CSV were refreshed. Measurements
are logical file sizes, not a parallel drive free-space claim. Private evidence
is under `<PRIVATE_PATH>`; official
weights, production checkpoints, shared caches and source worktrees were not
deleted.
