# MOSS Qwen ReLoRA acceptance (2026-10-18)

This extends `43681ffb` with ordinary ReLoRA ownership of Qwen language Linear adapters. Earlier text-LoRA and Control audits retain their historical boundaries; this record supersedes their ReLoRA-text refusal only. GPU was unavailable and was neither polled nor used.

| Surface | Implemented and exercised | Boundary |
|---|---|---|
| Ownership | TE-only or joint DiT/caption + TE; independent TE LR, fresh live CFG-null teacher | Qwen vision tower, embeddings and norms frozen; Full TE pending |
| Dense merge | FP32 base/factors, ordinary LoRA, mixed precision off, GAS1; nonunit alpha/rank=1.5 oracle | Owned ConvRot TE/DiT targets rejected before loading; no implicit materialization |
| Frozen body | TE-only preserves native, residual, gated, parent, hybrid and parent-hybrid bodies; unowned packed DiT exercised | Hybrid-body/gated-body ReLoRA remains refused; no new topology construction |
| Export | All merged cycles plus live branch form cumulative adapters relative to original DiT/Qwen base; both components generation-reload | Rank and disk usage grow with merge count |
| Continuation | Ordinary and MNT2, TE-only/joint, post-merge exact owned base/live factors, optimizer state and merge history | Exact `.moss-resume` companion, base/tokenizer/scope and recipe required |
| Refusals | Missing companion, changed Qwen base, extra cumulative targets, wrong alpha, nonfinite tensors, ownership change and ordinary-LoRA continuation | Explicit warmstarts are distinct from exact continuation |
| Public contract | Real ASGI POST/GET params/PUT, emitted YAML preflight, then actual CPU ReLoRA merge | Owner live REST/UI acceptance pending |
| Generation | Actual txt2img/img2img/inpaint/outpaint, Heun/Karras, cumulative TE step windows and phase residency; per-step encoding oracle | Tiny components; official-weight GPU and visual quality pending |
| Shared settings | All five ReLoRA recipe fields survive params/edit; API/generator/UI defaults reference SSOT | Existing defaults unchanged |

The merged-base identity includes streamed source DiT/Qwen/tokenizer fingerprints when TE is owned. The pure-DiT legacy identity is unchanged. Initialization occurs even when TE-only training skips DiT adapter injection. Resume validates the complete cumulative tensor set, FP32 finite values and alpha before copying companion state.

The public test exposed a shared API defect: nested `network.relora` values were absent from params extraction and editing restored defaults. The extractor now maps merge interval/unit, restart warmup, reset strategy and pruning ratio. The CPU public case uses nondefault merge/warmup/random-pruning settings.

Numerical assertions use dense original-base-plus-cumulative and current merged-base-plus-live oracles (`atol=rtol=3e-6`); loaded encoder/DiT outputs use `1e-5`; continuation weights and optimizer tensors use `1e-6`. Frozen body tensors are required to remain bit-identical. Production conditioning windows compare actual encodings exactly within one loaded fixture.

Verification: **265 CPU passes, 27 CUDA cases skipped**, including 34 dedicated text-ReLoRA cases; 28 frontend helper passes and 11 syntax transpiles. All changed Python compiled and nine production modules imported with CUDA untouched. OpenAPI parsed and all five ReLoRA defaults matched SSOT.

See the machine-readable receipt（非公開証跡） for final verification counts. The [405-default / 445-row implementation census](../reference/validation/moss_training_options_2026-10.md) is regenerated from current source; candidate consumer locations alone do not establish execution.

Frontend static review covers capability-based TE availability for ReLoRA, low-rank request fields, params/edit restoration, API types, and existing cancellation/error paths. Existing helper tests and syntax transpilation are separate from owner-run build/type-check, which remain pending.

Remaining work includes packed-owned TE ReLoRA, Full TE ownership, unported option combinations, official-weight GPU training, convergence/quality and owner UI acceptance. This audit does not claim overall MOSS completion.
