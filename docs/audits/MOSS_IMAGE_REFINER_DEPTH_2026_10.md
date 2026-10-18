# MOSS Full refiner / native depth composition (2026-10-18)

Full training now composes the existing local refiner with native flat image
TREAD, stochastic depth, their combined mode, or folded DiT-BlockSkip. The
composition works for full-frame and complete-coverage partition execution.
There are no new API fields, defaults, parameter owners or inference tensors.

| Requirement | Implementation / evidence | Boundary |
|---|---|---|
| Native geometry | Routing scatters bypassed image rows back before final feature export; every true-length caption row retains its joint rotary position | Native flat topology only; depth with U-Net/parent IO remains refused |
| Refiner input | External base prediction and restored final image features feed the existing complete-grid refiner | Partitions stitch cores before one full-canvas refiner call; this retains local tile attention semantics |
| Joint | Base and refiner use their existing parameter groups and gradient paths | Folded spans retain their frozen source weights and approximate identity Jacobian |
| Refiner-only | Keep DiT frozen/evaluated while the active training ContextVar still enables its depth plan; refiner remains in training mode | Evaluating the base must not silently disable training depth; no plan is installed for ordinary generation |
| Frozen text | Existing no-grad base context detaches base activations when no conditioning gradient is owned | Refiner still receives the direct noisy input and native sigma clock |
| Live Qwen | Existing conditioning-gradient context allows checkpointed input gradients through the frozen/evaluated DiT | Qwen remains an independently owned group in all three refiner modes |
| Base-only | Frozen nonzero refiner transports gradients to base prediction/features; existing artifacts supply its trained weights | Attaching a fresh zero refiner in base-only mode remains refused |
| Partition replay | Reuse the existing immutable per-tile shared-batch depth plan outside checkpoint recomputation | Body dropout RNG is preserved; tile plans differ across overlapping regions |
| Paired codec | Existing calibrated flat target-native input/noise/output boundary composes with depth and Full refiner | Fresh preserve-N/D source changes remain refused; no old-codec training dependency is introduced |
| REPA | Compatible protected/outside-route middle taps retain their physical grid and projector sidecar continuation in joint/base-only | Existing refiner-only REPA refusal remains |
| Continuation | Actual Full MNT2/GAS4 pending-gradient restoration compares noise/time/clean state, model tensors and optimizer moments; live Qwen/EMA cadence/shadows verified | Runtime recipes retain existing depth settings and source refiner/codec ownership; scope migrations are outside this addition |
| API/UI | Create/read/edit/YAML round trips, official packed-SFT example header preflight, preset/request transport and static form review | Existing method/default handling, cancellation and errors remain on the same paths; owner semantic build/type-check and interactive acceptance pending |
| Generation | Reload trained Full checkpoints and generate conditional-only PNGs with complete joint-block execution; scheduled PNG previews exercise all refiner modes | Official-weight quality, performance and GPU memory acceptance remain pending |

The independent numerical oracle wraps individual native layers with manual
routing/drop decisions, captures restored image features at final normalization,
and assembles physical cores with padding before calling the refiner once. It
does not invoke the production depth runner, depth-plan builder or partition
feature stitcher. It uses the production geometry plan for partition coordinates;
the full-frame oracle uses one explicitly constructed complete-grid region.

The matrix covers FP32/BF16, unequal 5x7 grids, odd halos, ragged text masks,
summary on/off, block checkpoint on/off, every refiner update mode, and frozen or
live caption tensors. Nonfolded joint/base-only cases include real body dropout.
It compares predictions and every input/base/refiner/summary gradient with
atol 3e-6 / rtol 2e-4 for FP32 and atol 2e-3 / rtol 3e-2 for BF16. Forward random
draw order must match the oracle and backward must leave RNG unchanged.
Folded execution is explicitly an approximate gradient, not dense backprop.

Actual continuation comparisons retain atol/rtol 3e-6. Live Qwen/EMA tests include
calibrated flat codecs, all three update modes, frozen skipped spans, restored
Full tensors, generation and PNG previews. These fixture results do not prove
image-quality equivalence or official-weight speed/memory savings.

Final accepted counts and changed-Python source hashes are recorded in
the CPU receipt（非公開証跡）. Exploratory failures
and repeated cases are excluded from the distinct total. The repository venv,
CUDA initialization stubs, disabled CUDA availability and final uninitialized
assertion are used for every CPU suite. No GPU is queried or used. No server is
started/restarted; frontend semantic build/type-check remains owner-run.

Remaining work includes U-Net depth composition, partition plus Block Swap,
other option cross-products, official GPU acceptance and owner UI acceptance.
The overall MOSS integration goal remains open.

Accepted CPU evidence: **790 passed, 0 skipped** across the distinct new refiner/depth (273) and existing depth/refiner (517) cases. Node request/UI contracts pass 49 cases; 13 TS/TSX syntax transpiles pass. Changed Python files pass `-m py_compile` and real production/API imports with CUDA untouched. All 49 checked SSOT/API/OpenAPI defaults agree and no default changed. The finite option inventory remains 406 top-level defaults / 446 rows; these results do not promote unexercised option cross-products.

Follow-up: resident U-Net stochastic depth is now supported, including Full refiner modes; see [the CPU audit](MOSS_IMAGE_UNET_STOCHASTIC_2026_10.md). U-Net TREAD/folded BlockSkip remain required work; preceding counts retain their original scope.

Follow-up: U-Net TREAD and combined stochastic depth now use fixed per-grid plans and dense structural transport; see [the routing audit](MOSS_IMAGE_UNET_ROUTING_2026_10.md). U-Net folded BlockSkip remains required work; preceding counts retain their original scope.

Follow-up: resident U-Net folded BlockSkip is now supported; the historical refusal above is superseded by [the folded CPU audit](MOSS_IMAGE_UNET_FOLDED_2026_10.md). Original acceptance counts remain historical.
