# Iris region Block Swap with host gradient accumulation (2026-10-12)

## Behavior and boundaries

Native/residual Full/LoRA and Standard/LLLite Control can stream mutable blocks
while preserving one fixed set of weights throughout a full-canvas region pair.
Temporary post-accumulation hooks copy managed gradients to host buffers, clear
device gradients and let the existing update fence release completed layers.
Each region completes its conductor backward before the next region begins.
One conventional optimizer update runs at the ordinary MNT/GAS boundary.
Existing resident parameters retain ordinary autograd accumulation. Standard
streams its independent branch as well as the frozen base; LLLite keeps adapters
resident. No region-wise optimizer update changes weights between regions.

Existing host gradients are backed up for accumulation across pairs. Cancellation
restores the managed gradient objects and closes active transfer ownership.
Transient device cache entries are invalidated before and after the context so
an ordinary CPU-master update cannot leave cached device weights stale. This
uses blocking gradient copies, extra host gradient buffers and, when gradients
already exist, a rollback copy. No CPU-memory or physical CUDA performance
improvement is claimed. A CPU-capable conventional optimizer is necessary;
AdamW is the tested optimizer. Fused backward/optimizer groups remain refused.
Existing CUDA, checkpointing and mutable H2D/D2H preflight remains; hybrid
Block Swap remains refused. No new parameter or default is introduced.

Token-threshold fallback routes the original full-frame architecture train step
through the same accumulation scope. It does not synthesize a region plan or
change the original full-frame loss. Ordinary non-region execution is unchanged.
The public Iris Control factory now forwards blocks/groups/pinning from its
training config while honoring explicit constructor overrides; other model
factories remain unchanged. Frozen residual/hybrid Control now uses the shared
checkpoint replay flag rather than relying only on model.training.

## Verification and correction of previous evidence

The mutable ring tests use the actual shared transfer engine/fences on CPU.
A CUDA-contract proxy keeps real CUDA untouched; these are not physical CUDA
measurements. Ring sizes1/2 exercise actual loads, writeback and clean ownership.
Full gradient comparisons explicitly unfreeze/train the entire body and compare
model/image/text/projector gradients against the resident weighted-core oracle.
They cover native/residual, count2/4, REPA depths0/3, scaled backward and
regularization off/both. Control cases cover both kinds, both topologies,
condition/branch/projector gradients and full-canvas auxiliary replay.

The former region REPA Full oracle reused a frozen Control model factory.
Its image/text/projector comparisons and actual Full trainer lifecycle receipts
remain valid, but its broad body-gradient claim was insufficient. The helper now
explicitly enables the Full body, and its region REPA and full-rank hybrid merge
oracles are rerun. This receipt supersedes those earlier body-gradient claims.

Actual Full/LoRA native/residual AdamW cases exercise region crop/regularization,
projector ownership/sidecar/latest/optimizer load, and MNT2/GAS2 step2-to-step4
continuation versus uninterrupted step4. The same continuation matrix includes
token-threshold full-frame fallback. Actual public Standard/LLLite native/residual
request/YAML/runner cases exercise MNT2/GAS2, projector restoration and optimizer
continuation. Rollback preserves original managed gradient objects and weights;
fused ownership is refused before entering the accumulation scope. Factory
precedence and foreign-model isolation, plus frozen residual/hybrid checkpoint
flag behavior, have dedicated regressions.

The first scoped run passed58 cases in41.49s; adding MNT/GAS and threshold
fallback passed68 cases in57.77s. The final scope passed **406 tests in292.53s**:
**74 new and332 existing**. It includes strengthened region REPA, full-rank
main-merge REPA, conventional region continuation, full-frame mutable memory,
Control memory and native/residual/hybrid rewiring regressions. The expected
anyio rewrite warning is retained in the run log. A verification-list typo
initially caused pytest to collect nothing; correcting the list produced the
complete successful run. API/OpenAPI descriptions match exactly, all changed
backend files compile, frontend TS/TSX parses and the387-default census check
passes (288 CPU partial,5 GPU partial,3 shared notices,86 foreign-architecture,
1 nonapplicable and4 tested refusals). Backend compilation
and real API-first imports use the repository venv with CUDA untouched.
API/OpenAPI descriptions and frontend training help carry the same scoped
contract. Types/defaults, option transport, selection/save, preflight errors and
cancellation paths were statically reviewed; TS/TSX syntax parsing is separate
from owner build/type-check/browser acceptance. No server was started/restarted.

Official-weight CUDA memory/performance/quality, BF16/packed optimizer behavior,
reference/learned-summary and combined routing/folding/dropout/outpaint swap
matrices, live TCP/WebSocket workers and owner frontend acceptance remain open.


The subsequent [native folded-region swap audit](IRIS_3B_PARTITION_FOLDED_BLOCK_SWAP_CPU_AUDIT_2026_10.md)
supersedes the earlier folded BlockSkip + Block Swap refusal for Iris native
region training with conventional host-gradient accumulation. Existing GPU,
foreign/non-region, residual/hybrid and extended-composition boundaries remain.

## Projector-helper auxiliary scope correction

The common actual Full/LoRA projector driver used constructor crop/regularization
settings without activating them in its direct train call. That driver required
correction; separate MNT/GAS continuation and independent gradient oracles were
not affected. Current explicit runner-equivalent loss setup/forwarding and
whole-canvas loss-call evidence are in [common REPA auxiliary audit](IRIS_3B_COMMON_REPA_AUXILIARY_CPU_AUDIT_2026_10.md).
