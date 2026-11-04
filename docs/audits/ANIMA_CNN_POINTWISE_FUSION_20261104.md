# Anima CNN pointwise fusion: implementation and bounded checks

The first implementation targets three tensor-only operations in the shared
multiscale CNN: nearest resize plus semantic/time addition, input-detail
subtraction, and the FP32 difference before CNN decoding. Convolutions,
normalization, attention, weight layouts, checkpoint placement and the effective
batch are preserved. It does not compile the complete transformer or capture a
CUDA graph. The [earlier generation profile](ANIMA_RUN185_GENERATION_PROFILE_2026_10_24.md)
motivates the investigation; its generation-only component shares are not
training speed predictions.

## Ownership and numerical boundary

`core.rewiring.pointwise` compiles weight-free functions with dynamic shapes,
precision-cast emulation, CUDA graphs disabled and weight freezing disabled.
A custom autograd forward uses those kernels; backward retains native resize,
broadcast-reduction and cast operations. Its saved context contains shapes,
dtypes and a scalar, with no saved tensors. Compilation does not wrap modules,
rename parameters or retain model/optimizer owners. Existing whole-module
compilers receive the pure math without a nested compiler or context lookup.

The training switch is `anima_fuse_pointwise`, default false in
`TRAINING_DEFAULTS`. API, YAML, edit/preset restoration and the training form
carry the switch. It requires Anima Full FT and whole-model `torch_compile=off`.
It is independent of the MLP/CFG/jitter objective settings and does not require
a new reference or alter experimental RNG state. The training scope covers
forward, partition replay, checkpoint recomputation and backward. Metrics expose
`anima_fusion_calls` and `anima_fusion_disabled_kernels`.

Generation uses the existing opt-in `anima_fuse_pointwise` request scope, extended
to the CNN. Metadata keeps actual calls and per-kernel fallback reasons. Neither
scope leaks into later requests or unrelated architectures. A non-CUDA compiler
failure disables that kernel for its owner and uses eager math; CUDA/OOM errors
propagate. CPU execution remains eager under the public defaults.

Mathematical equality alone does not establish floating-point equality. See the
installed-version [PyTorch numerical-accuracy guidance](https://docs.pytorch.org/docs/2.10/notes/numerical_accuracy.html)
and [compiler contract](https://docs.pytorch.org/docs/2.10/generated/torch.compile.html).
All parity results below use zero tolerance; no layout or tolerance change was
used to accept the CUDA candidate.

## CUDA evidence

Three helper functions across FP32, BF16 and FP16 generated real kernels. All
nine cases matched eager output, output strides and input gradients exactly.
Four synthetic D2048/CNN256 shapes used FP32 parameters with BF16 autocast;
each matched output and every live parameter gradient exactly. Forward-only
and forward/backward measurements give seventeen component cases in total.
OOMs and allocator retries were both zero.

The following are isolated CNN-step medians, milliseconds. There were sixteen
warm timed observations per variant, in balanced eager/fused/fused/eager order.
Clocks were not locked, and this is one diagnostic batch rather than repeated
production iteration timing. A negative change means fused was shorter.

| B | Fine grid | Forward eager / fused | Forward change | Forward+backward eager / fused | Training change |
|---|---|---|---|---|---|
| 1 | 64 x 64 | 0.873 / 1.055 | +20.8% | 2.213 / 2.256 | +1.9% |
| 4 | 90 x 96 | 2.337 / 2.004 | -14.3% | 5.094 / 3.706 | -27.3% |
| 5 | 90 x 96 | 1.793 / 1.910 | +6.5% | 4.645 / 4.732 | +1.9% |
| 1 | 96 x 96 | 0.944 / 1.071 | +13.5% | 2.062 / 2.139 | +3.7% |

Seven allocated-peak comparisons were equal. The B1 64 x 64 training comparison
was 0.875 MiB higher with fusion. Therefore this evidence does not establish
strictly unchanged VRAM, reliable speedup, or a ten-percent whole-iteration gain.
It does not justify enabling the switch for production by default.

A separate small native 28-block 6F/16C/6F U-Net with CNN16 uses synthetic fixed
conditioning, FP32 owners and BF16 compute. Shared and distinct partition-input
cases enable all 28 block checkpoints, CFG pairs and mismatch jitter. Losses,
all gradients and AdamW-updated parameters match exactly; 194 CNN parameters
have nonzero gradients in each case. There are no OOMs or allocator retries.
This is topology/composition evidence, not a full-width run185 update or a
generation-quality evaluation.

Reviewed numeric results are in the
[validation receipt](../reference/validation/anima_cnn_pointwise_fusion_2026-11.json).
Compiler caches, raw traces, failed attempts and synthetic probe states remain
in ignored inventory-managed evidence. No dataset images were opened.

## CPU, frontend and application boundary

CPU regression passes 223 cases and three subtests, including real CNN
checkpoint/offload behavior, default MOSS execution, native Anima topology,
API/YAML and restore paths. Six physical-compiler cases are a separate opt-in
gate. In that gate five pass and one is a strict expected failure: installed
PyTorch 2.10 CPU BF16 scalar precision emulation differs in the condition helper.
Its CPU vector codegen also rejects those precision casts, so BF16 CPU probing
uses scalar codegen. The CUDA BF16 path passes independently. The failed CPU
attempts and an ineffective explicit-scalar experiment were retained; no package
was changed and no tolerance was relaxed.

Backend syntax checks and real imports complete without CUDA initialization.
Thirteen frontend chart/restore contract tests pass. Isolated TypeScript and
Next production builds pass. Static frontend review covers default ownership,
method changes, disabling restored options, edit/preset/request preservation,
and missing schema values. Browser operation and full-width production speed
acceptance are not established by those checks.

The owner run was already stopped when checked and remains stopped. No training
configuration, checkpoint policy, optimizer state or serving process was changed
by the probes. The new switch remains off. Full-width matched timing with fixed
checkpoint/offload policy is required before production adoption; runtime source
and the API need the normal next process/restart boundary to become active.
