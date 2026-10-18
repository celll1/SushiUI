# MOSS U-Net folded BlockSkip — CPU acceptance

Date: 2026-10-18. Branch: `codex/moss-image`. Previous head: `dfc436ce`.

## Implementation table

| Surface | Implemented behavior | Verification / boundary |
|---|---|---|
| Existing controls | `blockskip_enable`, `blockskip_front`, `blockskip_back`; no new defaults | Public create/read/edit/YAML and preset/request transport |
| Topology | Residual, gated, parent, nested, anisotropic and learned hybrid grids | FP32/BF16 independent forward, input/parameter/summary gradients and RNG |
| Full / LoRA / ReLoRA | Frozen skipped joint weights; owned middle/caption/Qwen and dense structure remain trainable | Packed/floating sources, pending MNT/GAS continuation, optimizer/EMA and ordinary generation reload |
| Partition + summary | One Fold execution per tile, immutable checkpoint replay; full noisy-canvas summaries | Full-frame and core stitching; resident-skip references for CPU/recomputed hybrid storage |
| REPA | Teacher capture suspended, surrogate middle tap retained | Compatible tap only; projector/optimizer continuation |
| Full local refiner | Correct base prediction and restored final features before one full-canvas refiner | Joint/refiner_only/base_only, live conditioning, paired codecs, Qwen/EMA, previews and reload |
| No-grad / zero spans | One dense pass; no inactive surrogate | Independent numerical/refiner oracles |
| Parent IO scope | Separate nested model `__call__` for teacher and surrogate | Rational parent grids, internal-entry guard, cancellation/context cleanup |
| Strict continuation | `unet_folded_blockskip` recipe, format `moss-unet-folded-v1` | Topology and policy changes fail before checkpoint mutation |
| Limits | Resident blocks; Control, Block Swap, TREAD and stochastic-depth composition refused | Existing preflight and runtime guards |

## Algorithm and numerical contract

Native flat Fold keeps its existing detached boundary/span algorithm. A U-Net
can use a joint block's output in several structural/skip paths, so it cannot
reuse that flat-span shortcut. The new U-Net algorithm performs a complete
no-grad dense teacher pass followed by a gradient surrogate over the same tree.
Each skipped joint block executes under no-grad and returns its computed value
plus `input - input.detach()`. Thus its local Jacobian is identity, while owned
pooling, upsampling, parent transport, preservation gates and learned structural
operators retain ordinary autograd. Checkpoint replay captures this execution
rather than consulting a later ambient training-depth context.

The returned base prediction is `teacher + (surrogate - surrogate.detach())`.
Final image feature tensors use the same correction. The Full refiner executes
once after this boundary, or once after partition cores are stitched. REPA uses
the surrogate middle features; the teacher cannot overwrite its capture. A
no-grad base (for example refiner-only without live conditioning gradients)
executes only the ordinary dense pass. Zero front/back spans are a single-pass
no-op. Preview/generation does not install a training-depth context.

Teacher and surrogate re-enter the model through separate forward-hook scopes;
this prevents the parent-grid teacher's cached IO head from hiding surrogate
gradients. The private base-only entry requires its ContextVar execution token.
All depth/REPA/parent scope state is restored on cancellation and failure.

This is an approximate gradient, not dense full-network backpropagation.
The U-Net path evaluates the full tree twice with gradients enabled at the
outer call; it does not promise the speed or memory savings of a flat span.
Dropout draws follow teacher-then-surrogate traversal and differ from native
flat Fold. The identity-parent reduction is compared with dropout disabled;
separate stochastic oracles compare the actual U-Net RNG schedule. No official
GPU memory, speed, convergence or image-quality acceptance is claimed.

## Evidence and remaining work

The machine-readable CPU receipt（非公開証跡） records
accepted final suites, distinct counts, source hashes and verification scope.
The option census remains a finite audit of 406 top-level defaults / 446 rows;
shared-but-unexhausted combinations are not promoted by these tests.

Frontend static review covers existing types/defaults, generic preset/request
transport, capability advisories and the unchanged async operation/cancel/error
paths. Node contracts and syntax transpilation do not establish the owner's
semantic build/typecheck or interactive acceptance.

Inherited packed local-refiner exports initially failed before adapter preparation:
refiner execution validation ran before explicit Full materialization. The loader
now materializes an active inherited refiner base before that validation, using
the same explicit opt-in as attach. Packed training without opt-in stays refused;
no packed-autograd guard was weakened. Native-parent and calibrated-codec exported
sources cover Qwen/EMA, pending continuation, frozen skipped weights, PNG previews,
generation/re-export and unchanged original source hashes.

The shared actual-trainer fixture fixes source initialization RNG and checks a
strict decoded-weight generation comparison in addition to the normal packed
execution tolerance. An exploratory unseeded packed LoRA comparison exceeded
its absolute tolerance by 0.000057; final accepted counts exclude that run.

Official-weight GPU acceptance, owner frontend acceptance, partition Block Swap
and the remaining option cross-products remain open. Main was reviewed through
`4c335504`; its rewiring/Anima files have no changes after the integrated
`d7f753be` base. No main files were modified.


Accepted CPU evidence: **1164 passed, 6 CUDA cases skipped**. Independent Fold
and boundaries: 183; actual trainer/API integration: 65; packed refiner
inheritance: 2; compatibility: 914. Exploratory/repeated runs are excluded.
Node contracts: 52 passed; TS/TSX syntax: 13 files. All changed Python sources
compile and all ten changed production modules plus API routes import with
CUDA untouched. The 49 checked SSOT/API/OpenAPI defaults agree; no defaults
changed. The finite option census remains 406 top-level / 446 rows, including
15 pending/refused and 89 shared-but-unexhausted entries. These counts do not
establish untested option cross-products.

Follow-up: LoRA/Control partitions can now use frozen H2D-only block streaming with resident trainable leaves. Mutable Full/ReLoRA partition swap remains open. See [the frozen swap audit](MOSS_IMAGE_FROZEN_SWAP_2026_10.md); historical counts above are unchanged.
