# Iris accumulated Adafactor CPU audit (2026-10-12)

Iris host-accumulation Swap now runs the existing Transformers Adafactor through
ordinary optimizer.step rather than installing per-parameter fused updates.
The route covers native/residual/hybrid regions and full-frame hybrid Swap,
including inherited Standard/LLLite Control. Zero optimizer groups are required.
GPU-only/fused 8-bit choices remain refused for hybrid accumulation; ordinary
native full-frame and other architectures keep their prior fused route.

The optimizer factory, Adafactor update algebra, state format and numerical
comparison bounds are unchanged. The early GradScaler/fused check consults the
same accumulated Adafactor predicate, including header-only inherited topology
resolution. Existing low-precision trainable-master constraints still apply.
The predicate is CPU tested; this is not CUDA/FP16 training acceptance.

## Numerical restoration correction

The first native Full/LoRA region cases passed. Residual Full initially exceeded
the existing3e-7 continuation bound, with maximum weight error2.4759769e-4;
the first failing key was y_embedder.layer_blocks.0.attn.qkv.weight. Named
optimizer loading reported190 restored tensors and zero fresh states.
A controlled probe cloned only unaligned CPU Linear tensors, preserving tensor
values and RNG, and that same case passed the unchanged bound. The fixture's
constant text rows can yield very small Q/K gradients; amplification by
Adafactor is an inference consistent with the repro, not a gradient-floor fix.

The loader's64-byte alignment repair now covers floating Iris CPU Linear
weights/biases as well as packed artifacts. Only unaligned CPU tensors are
cloned; values/dtypes, aliases and packed storage are preserved. Dtype conversion
that already allocates aligned tensors needs no further copy. This adds CPU
allocations for affected FP32 checkpoint views and can increase load-time memory;
no official-weight memory or throughput claim is made. Optimizer equations and
production attention/defaults were not changed to pass the test.

## Evidence

Fifteen focused CPU cases cover eight actual Full/LoRA MNT2/GAS2 update/save/
resume-versus-continuous runs, four public ConvRot Standard/LLLite numerical
continuations with REPA/crop/SNR/Energy in region-off/on recipes, and three
header/policy cases. They assert the actual Adafactor class, populated state,
no fused backward/groups, transferred block gradients, existing3e-7 numerical
bounds and exact RNG/base-byte contracts where the parent test covers them.
The combined Ada/full-frame hybrid/quantization/rewiring suite passes83 cases.
Changed backend files pass py_compile and real API imports with CUDA stubs;
CUDA remains uninitialized.

Frontend correctly preserves global-clipping guidance on this conventional
Adafactor route; the old native fused route still reports clipping ignored.
Group compatibility and implicit inherited topology are respected. Actual helper
and TSX callback tests pass20 cases; changed TSX/API sources parse cleanly.
Types, defaults, stale/cancelled inspection, save/edit and error paths receive
static review. Owner frontend build/type-check/browser are pending.

Physical CUDA/FP16/BF16 updates, official weights, extended precision/EMA and
other compositions remain pending. Owner run176 was active; main stayed at
7d24f293 with its existing untracked cache. Earlier Adafactor refusals due solely
to automatic fused-route selection are superseded for this accumulation scope.
