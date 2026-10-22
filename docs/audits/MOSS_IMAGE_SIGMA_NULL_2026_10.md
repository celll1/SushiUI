# MOSS sigma-dependent aligned null labels (2026-10-18)

MOSS accepts the existing `qwen_cfg_null_sigma_schedule` option. With guided-loss probability `p(sigma)` and configured null rate `q`, one shared per-image/timestep uniform draw selects:

| Draw interval | Conditioning / loss | Probability |
|---|---|---|
| `[0,p)` | Positive caption with guided target; null teacher has no gradient | `p` |
| `[p,p+(1-p)q)` | Inference-aligned empty caption with ordinary MSE | `(1-p)q` |
| Remaining interval | Positive caption with ordinary MSE | `(1-p)(1-q)` |

The probability is the existing constant or high-noise smoothstep guidance weight schedule. A positive high-noise weight permits a zero low-noise weight. Active stochastic guidance and a positive resolved CFG-null rate are required; MNT>1 also requires per-MNT label selection. The option keeps its existing name/default and adds no new request fields.

MOSS caption selection happens after sigma sampling. Frozen text modes replace selected rows with true empty-caption features and masks. A live Qwen encoder constructs its trainable graph from the selected caption after the draw, including MNT=1; its no-gradient guidance teacher encodes the current live null. MNT=1 accepts `cfg_uncond_drop_per_mnt=false`. Early batch assembly does not build an unused live text graph. Other architectures retain their prior label/re-encoding paths.

Native partition training uses the same selected labels and shared guidance draw before stitching its whole-image objective. This change does not alter the partition topology/codec/depth-transform/Block Swap boundary. Ordinary native LoRA, Full, ReLoRA and paired Control share the same selection path; generation sampling remains unchanged.

Preload validation covers direct trainers, requests and YAML. Runtime recipes and ReLoRA companion recipes bind the rate, guidance settings, MNT count and per-MNT flag only when enabled. Disabled legacy recipes remain unchanged. Exact continuation restores ordinary RNG/optimizer/gradient state; changing/removing the active schedule is refused before a train step.

Public ASGI tests create/read/edit the four training methods and inspect generated YAML/process config. Static frontend review covers the existing typed field/default, preset restoration, dedicated CFG-null-rate request serialization, positive-rate gating, objective mode resets and per-MNT controls; cancellation/error paths are unchanged. Node transport tests and TS/TSX syntax checks do not replace owner semantic build/type-check or live UI acceptance.

CPU verification passed 66 dedicated cases and 477 existing regressions (543 distinct passes); two CUDA-named cases were excluded. The broad regression initially found eight stale Ming assertions expecting a legacy key after canonical normalization. A read-only `466a1eb6` production overlay reproduced all eight failures; the tests now retain legacy request input and verify canonical weight/mode before actual training. All eight pass. Node checks passed 34 cases and thirteen TS/TSX syntax checks passed. All changed Python sources compiled and six production modules imported without CUDA initialization; 25 SSOT/API/OpenAPI defaults agree.

Packed trainable Qwen numerical references use the same gradient execution mode as the selected-caption forward. The existing no-gradient packed path remains the teacher/frozen encoding contract. BF16 checks cover floating and packed sources with mixed precision off/on and native partition execution.

CPU evidence and remaining acceptance gates are recorded in the receipt（非公開証跡）. No GPU was queried or used, no server was started/restarted, and official-weight GPU memory, quality/convergence and remaining feature cross-products remain unaccepted.
