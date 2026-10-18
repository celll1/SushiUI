# MOSS native flat partition/depth composition (2026-10-18)

Native flat partition training now accepts image TREAD, stochastic depth, their
existing combined mode, and folded DiT-BlockSkip. LoRA, Full and FP32 ReLoRA keep
their existing ownership and artifact contracts. No API default or parameter is
added. U-Net/refiner/Control and Block Swap depth combinations remain refused.

| Surface | Implementation / CPU evidence | Boundary |
|---|---|---|
| Tile plan | Sample an independent plan for each tile before its checkpoint call; share that plan across the tile's batch | Overlapping tiles may make different routing/drop choices; this is not a single full-canvas routing mask |
| Backward replay | Capture the completed plan in the tile closure and restore its ContextVar during recomputation | No new mask/indices are drawn in replay, even after the outer training context exits |
| RNG | Skip-mask draw precedes image-index selection, then body execution; ordinary RNG-preserving checkpointing covers body dropout | Independent graphs with dropout verify forward draw order and unchanged RNG after backward |
| TREAD | Gather only image rows over the selected block span, retain every true-length caption row and its full-canvas rotary position, scatter bypassed rows back | One-cell tiles disable routing; zero ratio is an exact no-op; routed spans cannot provide REPA taps |
| Stochastic depth | Per-tile batch-shared block mask, protected/routed blocks excluded, inverted residual scaling on eligible retained blocks | Same maximum rate and native block-span validation as before; masks are not applied in generation |
| Folded BlockSkip | Complete detached teacher pass followed by the selected gradient middle and identity transport through frozen spans | Approximate gradient; frozen blocks remain outside optimizer/adapter ownership and keep their source tensors/codes |
| Summaries | Full noisy-canvas summaries enter before the joint body and remain in their ordinary continuous optimizer ownership | No summary tensor, payload or inference-format change |
| Calibrated codecs | Existing flat target-native codec boundary retains full-canvas noise estimation and aligned tiles | Equipped parent/U-Net layouts still refuse depth transforms; fresh preserve-N/D swaps are outside this acceptance |
| Continuation | Actual Full/LoRA pending-GAS and ReLoRA merge/pending runs compare clean/noise/time/text, weights and moments; live Qwen and Full EMA cadence/shadows verified | `moss-partition-depth-v1` binds per-tile plan/replay policy and native depth options; setting changes remain refused |
| REPA | Compatible native middle/outside-route protected taps assemble complete physical cores; projector sidecars continue exactly | Routing/drop/teacher-only taps still refuse through the existing shared validator |
| Inference / preview | Conditional-only loaded Full/LoRA/ReLoRA runs every joint block; live Qwen, packed sources, frozen spans and global payloads are exercised; PNG previews preserve training RNG | No trained token/drop plan is installed for generation; official-weight quality/performance remain pending |
| Public API/UI | Native 4-layer ASGI create/read/edit/YAML matrix for all methods/modes; official-SFT TREAD/stochastic LoRA and folded Full header examples; preset/request transport and static UI review | Owner semantic frontend build/type-check and interactive acceptance remain pending |

The numerical oracle implements depth behavior using independent layer wrappers,
manual random draws and padded core assembly. It consumes the geometry plan
but never calls the production depth-plan builder or depth runner. All input/model/summary gradients and REPA features
are compared over unequal tile sizes, odd halos, FP32/BF16 and block checkpoint
off/on. Non-folded cases include real dropout in an always-retained body layer.
FP32 uses atol 3e-6/rtol 2e-4; BF16 uses atol 2e-3/rtol 3e-2.

Live Qwen cases compare restored text features and every saved model/optimizer
entry. Frozen folded spans, including packed codes, remain exact. Whole-network
generation is checked with joint-block call hooks. Packed ordinary LoRA can
amplify FP32 branch-accumulation differences at later activation-quantization
thresholds. Its existing packed endpoint bound (atol 4e-4/rtol 1e-3) is retained;
a separate identical-input decoded-weight oracle must still satisfy 2e-5. Other
endpoint comparisons retain 2e-5. Model/optimizer continuation stays at 1e-6.
These small-fixture bounds do not establish official-weight image quality.

Native non-partitioned depth recipes and execution remain unchanged. Partition
recipes add the depth tag only when a mechanism is enabled, so ordinary previous
partition checkpoints retain their original recipe. Last-step receipts expose
each input/kept-token count and dropped block set without serializing temporary
activation graphs or replacing source artifact parameters.

Final evidence is recorded in
the CPU receipt（非公開証跡）. Exploratory failures
and repeated cases are excluded from the distinct accepted total. Tests use the
repository venv and the AGENTS.md CUDA initialization stubs, force CUDA
availability false and assert that CUDA remains uninitialized. No GPU was queried
or used; no server was started/restarted and no frontend semantic build/type-check
ran. Official GPU memory/speed/quality, U-Net/refiner depth composition, partition
Block Swap and remaining option cross-products remain required work. The broader
MOSS integration goal remains open.

Accepted CPU evidence: **997 passed, 0 skipped** across the distinct new depth
(134), existing partition (646) and depth/folded/refiner (217) cases. Node
request/UI contracts pass 48 cases, and 13 TS/TSX syntax transpiles pass. Changed
Python files pass `-m py_compile`; all three changed production modules and API
routes import with CUDA untouched. All 49 checked SSOT/API/OpenAPI defaults agree;
no defaults changed. The option inventory remains 406 top-level defaults / 446
rows; pending option cross-products are not promoted by these results.

Follow-up: Full local refiners now compose with native flat depth plans in all update modes; see [the refiner/depth audit](MOSS_IMAGE_REFINER_DEPTH_2026_10.md). Earlier results above retain their original acceptance scope.

Follow-up: resident U-Net stochastic depth is now supported, including Full refiner modes; see [the CPU audit](MOSS_IMAGE_UNET_STOCHASTIC_2026_10.md). U-Net TREAD/folded BlockSkip remain required work; preceding counts retain their original scope.

Follow-up: U-Net TREAD and combined stochastic depth now use fixed per-grid plans and dense structural transport; see [the routing audit](MOSS_IMAGE_UNET_ROUTING_2026_10.md). U-Net folded BlockSkip remains required work; preceding counts retain their original scope.
