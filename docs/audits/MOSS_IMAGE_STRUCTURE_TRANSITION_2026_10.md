# MOSS Full structure transitions (2026-10-18)

Main changes through `d7f753be` are integrated into `codex/moss-image`, including
structure transitions, Anima sampling fixes and codec-flow experiments. Main's
working tree was not modified. The prior MOSS branch tip was `43aa3728`.

| Surface | Implemented and verified on CPU | Boundary |
|---|---|---|
| Topology | Explicit Full conversion between flat, residual/gated/hybrid and parent execution, including calibrated codec checkpoints | Shared DiT width and external codec channels/H/W compression stay fixed; removed learned structures can change the complete function |
| Source geometry | Registered external 2x2 packing retains the original 16-pixel token stride through codec flatten/re-lift; calibration tensors remain exact apart from declaration identity | Native MOSS VAE is 32ch at spatial 8x, packed into 128ch at spatial 16x |
| Parameters | Every nonstructural DiT Parameter retains object identity; compatible branch tensors retain saved values | Only structural parent/lift/skip/preservation modules are rebuilt; fresh branch parameters start without moments |
| Full INT8 | Explicit materialization runs before parent hooks capture the incoming module; native and calibrated packed-source parent/hybrid training updates the body | Quantized codes are not optimized; materialization opt-in remains required |
| Optimizer | Persistent names retain moments and per-parameter steps despite reordered groups; valid empty named state remains usable | Missing/unreadable state, missing/duplicate names, changed shared shapes or ownership, and unverifiable/different algorithms refuse |
| Strict continuation | Source runtime recipe is re-evaluated through the saved topology/alignment view; saved RNG, scheduler, dataset/MNT/GAS continuation and common conditioning remain strict | A topology change does not authorize unrelated option changes; partial GAS and any saved pending gradients refuse |
| EMA / Qwen | Shared EMA shadows/cadence and live Qwen ownership survive conversion and subsequent ordinary continuation | CPU cases use the existing optimizer-owned EMA and frozen vision contract; other optimizer/device combinations need acceptance |
| REPA | Projector weights/moments and teacher/tap/entry recipe survive; source structural recipe is checked exactly | Teacher/tap or nonstructural recipe changes remain refused |
| Persistence | Full artifacts carry transition provenance even after flatten; generation reload matches all saved weights; an ordinary resume needs no conversion flag | Source checkpoint files are not rewritten |
| API / UI | Native and calibrated-codec ASGI create/read/edit/YAML checks, defaults/OpenAPI alignment, explicit null-spec preset/request transport; Full-only editor toggle, architecture/method reset and absolute resume-path inspection reviewed | Semantic build/type-check and interactive owner acceptance remain pending |

The dedicated integration matrix starts from native/residual/gated/parent/hybrid/
parent-hybrid sources, converts to flat or parent-hybrid, and verifies original
named moments immediately after restoration. It then learns, reloads for generation,
and resumes the converted step-4 checkpoint without the transition flag. Final
model weights, named moments and optional EMA shadows match the continued run
(atol/rtol 1e-6). Reloaded weights are exact; FP32 output comparisons allow 2e-6
for independent execution order. Tiny random initial parent roundtrips allow
3e-5 FP32 or 0.05 BF16 while lifted, and require exact output after flattening.
These numerical bounds do not establish official-weight image quality.

Header-only resolution leaves config, tensors and torch RNG untouched. Explicit
flatten avoids the architecture preset both in partition and Block Swap preflight;
a real target parent/hybrid spec still receives its normal compatibility checks.
LoRA/ReLoRA/Control conversion requests fail before weight loading; they retain
their existing equipped-topology inheritance paths.

Final CPU and static results are recorded in
the machine-readable receipt（非公開証跡）.
Exploratory failures and repeated cases are excluded from the distinct final total.
An extra host-resident ring-buffer optimizer suite was attempted under the
CPU harness: 25 cases passed and 10 failed because disabled CUDA availability
selected unpinned buffers while its residency assertions require pinned buffers.
Those 35 cases are excluded from the final accepted total; this does not establish
pinned-memory/ring-buffer acceptance. No production pinning policy was changed.

No GPU was queried or used, no server was started/restarted, and no frontend
semantic build/type-check was run. Official-weight transition quality, GPU
kernels/memory/performance and remaining refiner/depth/Block Swap combinations
remain required work. Existing partition+local-refiner, partition+depth-transform
and partition+Block Swap refusals are unchanged. The broader model-integration
goal remains open; the option census distinguishes 15 pending/refused controls
and 89 shared controls whose complete cross-product has not been exercised.

Final accepted evidence: **921 distinct CPU cases passed** (103 structure/optimizer,
37 main sampling/flow/refiner, 646 partition/global-summary and 135 codec/export/
EMA/REPA). Ten CUDA-only cases were skipped. Node contract tests passed 46 cases,
syntax transpiles passed 13 TS/TSX files, 33 SSOT/API/OpenAPI defaults agree, and
all changed Python compiled with actual production imports and CUDA untouched.
The option census now covers 406 top-level defaults /446 nested-inclusive rows.
