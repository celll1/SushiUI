# MOSS native folded DiT-BlockSkip

Updated 2026-10-17 on `codex/moss-image`. This ports the existing folded two-pass
BlockSkip mechanism to the native MOSS joint stream. It is feasible with caveats:
its forward reconstruction and partial/identity gradient contract are verified;
GPU memory reduction, wall time, convergence and quality remain unmeasured.
It does not promise the full-network gradient or a pruned inference model.

## Existing option implementation table

Defaults remain solely in `backend/api/param_defaults.py`; no new parameter or
default is added. The generic trainer now also reads all ten existing TREAD,
stochastic-depth and BlockSkip defaults from that table rather than local literals.

| Option | SSOT default | MOSS behavior |
|---|---|---|
| `blockskip_enable` | false | Native resident LoRA/Full two-pass training; ordinary sampling remains full-network. |
| `blockskip_front` | 4 | Number of joint blocks in the frozen prefix; integer >=0. |
| `blockskip_back` | 4 | Number of joint blocks in the frozen suffix; integer >=0. |

Require `front+back < actual_native_depth`. The 42-block production default leaves
blocks[4,38) as the gradient middle. Small fixtures need fitting spans. Both-zero
spans use the native one-pass gradient loop instead of a redundant teacher pass.
BlockSkip is mutually exclusive with TREAD and stochastic depth. ReLoRA, Control,
U-Net/parent/hybrid rewiring and Block Swap remain refused before weight loading.
Compile and other existing unsupported mechanisms retain their contracts.

## Joint boundary and derivative contract

Let `lo=front`, `hi=L-back`, `f0` be the embedded full image/text sequence.
Each item uses its true caption length, native image-first order and full RoPE;
text rows cannot be omitted from the reused boundaries.

1. Run every joint block under `no_grad`, at current weights, x_t, time and
   conditioning; retain detached `f_lo`, `f_hi`, `f_L`. No disk residual cache or
   stale cross-step state is used.
2. Enter the middle with `(f0-f0.detach())+f_lo`. The difference is zero in the
   forward and carries an identity derivative into the selected input components.
3. Run joint blocks[lo,hi) with gradients and existing non-reentrant checkpointing.
4. Return `(student_middle-f_hi)+f_L`, then the existing native output head and
   codec boundary. The zero difference preserves the teacher endpoint in the
   tested deterministic native FP32/BF16 forward without low-precision subtraction
   of two large residual states followed by reconstruction.

This is algebraically the folded detached-span residual transport, arranged to
preserve boundary values. The middle and selected non-block parameters receive
that approximate gradient. It replaces the frozen prefix/suffix Jacobians with
identity transport; freezing weights alone would not produce the same gradient.
Output agreement does not prove full-gradient equivalence or successful learning.
The independent oracle separately replaces prefix/suffix block derivatives with
identity while retaining their no-grad forward values; it does not call the MOSS
folding implementation.

Only the gradient middle records REPA taps. The teacher never overwrites them;
a tap in the prefix/suffix fails compatibility validation. Per-forward ContextVar
scope resets after success or failure. Backward checkpoint replay has the actual
full joint tensors and does not start another teacher pass. Previews, diagnostics,
CFG-null teacher forwards and public generation are outside this context.

## Parameter ownership, artifacts and continuation

LoRA injects no branches into skipped joint blocks. Full sets their parameters
`requires_grad=false` and excludes them from optimizer groups. Selected non-block
components follow existing DiT/caption-bridge ownership and LR settings. The base
Qwen text encoder and VAE remain frozen. Packed LoRA retains its original INT8
codes; packed Full still requires explicit materialization.

Full exports all native weights, including frozen spans; LoRA exports its subset
with the existing native adapter codec. No inference module or tensor prefix is
added. Sampling and artifact loading use the trained full network.

Active BlockSkip records `moss-training-depth-v2` plus its three controls in the
existing architecture-owned optimizer runtime recipe. Configuration changes,
disabling an active fold or acquiring it from an old runtime fail exact
continuation. Scope migration/parked optimizer moments are not offered by this
port; start a new run from weights for a different scope. Existing inactive
checkpoints and active TREAD/stochastic-depth `v1` recipes remain unchanged when
BlockSkip is disabled. Native LoRA/Full ordinary and MNT2/GAS4 continuation compare
model weights, named gradients, optimizer state, LR position and training noise
against uninterrupted execution.

## API/UI and CPU acceptance

Public create/edit/GET and YAML carry all three existing controls. The MOSS form
exposes the checkbox and zero-capable numeric spans through the shared preset and
request lists. Native run preflight remains authoritative for span/topology/method
compatibility. The capability table now names the existing consumers for TREAD,
stochastic depth and folded BlockSkip; unsupported model/method switches clear
arming values from schema defaults. Restoring an explicit invalid recipe keeps
the existing validation path rather than silently rewriting it.

The initial focused pass completed74 tests; an intermediate focused pass completed78
including REPA teacher isolation, failed-forward cleanup, PNG full-network previews
and capability transitions. The final related regression completes **417 passed, 10 skipped,
26 subtests passed**, 110.00 seconds. The skipped cases require CUDA. The latest
focused pass completes **81 passed**, 18.01 seconds, including later LoHa/LoKr
and floating DoRA ordinary continuation checks; no production code changed after
the related regression. Node helpers/edit/preset and TSX syntax checks complete
**22 passed**. Counts overlap and are not additive. The
CPU receipt（非公開証跡） records scope and fingerprints. CPU FP32/BF16, checkpoint off/on, three ragged captions,
front/back/both-zero boundaries and independent all-parameter gradient comparisons
are included. LoRA/Full continuation and packed LoRA updates are real tiny native
component executions, not mocked denoisers. Changed files compile, real API/trainer
imports pass under CUDA-init stubs, and CUDA stays uninitialized.

Static frontend review covers defaults, edit/preset/submit, unsupported method and
model transitions, error handling and cancellation. Node helpers/syntax checks do
not replace owner-run build/type-check or interactive acceptance; those remain
pending. No GPU polling, execution or server restart occurs in this pass.

The full MOSS integration still has other pending options and official-weight
acceptance. This port does not claim GPU savings or convergence from CPU proof.
