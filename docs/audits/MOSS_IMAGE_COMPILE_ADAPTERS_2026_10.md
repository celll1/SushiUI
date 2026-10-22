# MOSS resident adapter block compilation

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `5cb701d0`.

The existing `torch_compile` / `torch_compile_dynamic` options now admit resident LoRA, ReLoRA and native Control training in addition to Full. Compilation still replaces native caption/joint block forwards in place after adapter/optimizer setup. Parameters and state keys retain their identities; root topology, partition replay, global-summary assembly, Qwen, Control residuals and Full local refiners remain eager. ReLoRA merge/reset executes outside compiled forwards. The same mode/dynamic recipe binds exact continuation for all four methods.

| Method | Accepted scope | CPU evidence |
|---|---|---|
| LoRA family | LoRA/LoHa/LoKr over floating or frozen ConvRot; DoRA over floating owned targets | Independent FP32/BF16 output/input/all-parameter gradients, actual updates/export/generation unload, pending optimizer continuation, live Qwen and U-Net |
| ReLoRA | Existing FP32 ownership/materialization rules; DiT, caption, Qwen or joint targets | Pending/post-merge continuation, cumulative export algebra, native and materialized packed sources; physical Inductor versus eager multi-merge training |
| Native Control | Existing paired/native/U-Net/codec/summary ownership | Independent gradients through frozen native/ConvRot DiT; actual Control updates, continuation, preview cancellation, restored generation and live Qwen |
| Full | Previous accepted Full/refiner scope | Existing compile/refiner regression suite |

Block Swap remains refused for every compile mode. This change does not enable new adapter algebra, packed DoRA, non-FP32 ReLoRA, Full-only refiner ownership on other methods, or otherwise weaken per-run source/codec/topology rules. No API field/default was added. OpenAPI adds three method-specific examples; the UI enables all compile modes for these methods and retains the Block Swap warning. Setup/forward compiler failures fall back per block, checkpoint early-stop propagates and backward failures stop training.

## Verification scope

Accepted Python suites total **157 passed**: 18 independent AOT numerical cases, 40 actual trainer/API/export/continuation cases, 16 dynamic/partition/summary/REPA cases, 3 changed-policy refusal cases, 8 physical Inductor adapter/Control cases, 1 physical Inductor ReLoRA/eager comparison and 71 existing Full/refiner regressions. Frontend Node contracts: **54 passed**. Two exploratory contract fixtures failed before exercising the intended checkpoint boundary (total steps below GAS, then a step1 lookup under MNT2); the corrected step2/GAS3 contract suite passes and the attempts are excluded from accepted counts.

Physical Inductor produces 120/135/146 kernels for floating LoRA/LoHa/LoKr, 212 for floating DoRA, 120/135/146 for their three additive packed-base cases and 104 for Control, each with 12 unique graphs. The separate joint ReLoRA three-merge training comparison produces 210 kernels/22 graphs. These are per-case counters, not sums of distinct kernels.

`moss_image_compile_adapters_test.py` uses real Dynamo/AOTAutograd with compiler errors unsuppressed and an independently copied eager reference. Four floating algorithms plus three additive packed algorithms cover FP32/BF16 and non-reentrant checkpointing. Nonzero initial factors expose derivative errors. Output, three input gradients and all parameter gradient presence/values agree. Separate native/packed Control cases also compare every eager Control parameter gradient; native block reports must show executed rather than fallback. FP32 tolerance: atol 3e-6/rtol 2e-4; BF16: .002/.03.

Actual trainer tests cover all four adapter families, floating/ConvRot generation export and reversible unload, parent U-Nets, independent and joint live Qwen, GAS=4/MNT=2 pending-gradient continuation and named optimizer state. ReLoRA cases cover DiT/caption/Qwen/joint ownership, native or explicitly materialized packed sources, GAS=3/MNT=2, accumulated gradients, post-merge restoration, merge cadence and cumulative export equations. Control cases cover native/gated/parent bodies, ordinary and GAS=4/MNT=2 updates, frozen-base preservation, optimizer state and preview cancellation/RNG restoration. Actual ASGI create/edit/YAML paths exercise all three newly admitted methods.

Boundary tests cover real dynamic-shape AOT with every floating adapter family, two different spatial/text shapes and all gradients. Packed gated/parent-hybrid partition training combines all three methods with global summaries, live Qwen and exact model/optimizer continuation. Hybrid generation reload restores trained summaries and method-specific payloads. Pixel REPA uses a stub teacher and the real trainable projector. Changed compile mode/off/dynamic policy is refused before optimizer updates from pending-gradient checkpoints for all three methods.

Physical CPU Inductor compares outputs and all gradients for seven adapter/base combinations plus native Control, with nonzero branches and checkpointing. A separate actual joint ReLoRA run compares the complete trained DiT/Qwen and optimizer state with eager training after three merges. These checks use installed MSVC only in a child process, assert CUDA untouched and refuse GPU property queries. Kernel/graph counts and successful suite/log/source hashes are in the machine receipt. They establish CPU execution correctness in the tested FP32/static/default domain, not GPU performance.

Frontend Node checks exercise defaults, compile selections, request/preset restoration and TSX syntax. Static review checks existing API types, pass-through, save/restore and unchanged lifecycle/error/cancellation paths. Owner semantic build/type-check remains pending. Explicit `-m py_compile`, real imports with CUDA initialization stubbed, OpenAPI parsing and 59 unchanged SSOT/API/spec defaults are verified. Official packed-SFT headers pass 36 new method/mode/dynamic combinations and three additive-family schema/preflight checks without loading model weights.

The census remains 406 top-level defaults / 446 rows, including 8 pending/refused and 89 shared-unexhausted. The two conditional compile rows now describe all-method resident support; counts do not imply complete parity. Main was reviewed through `c9287369`; no newer committed or uncommitted shared rewiring changes were found after the already inspected transition/parent/hybrid work.

No GPU was used. Official-weight CUDA numerics, optimized ConvRot CUDA-mode cross-products, speed, peak VRAM and quality remain unaccepted. Combined routing/dropout/kernel/precision cross-products require their own evidence; passing CPU examples is not a claim that every combination was exhausted.

Receipt: moss_compile_adapters_cpu_2026-10.json（非公開証跡）.
