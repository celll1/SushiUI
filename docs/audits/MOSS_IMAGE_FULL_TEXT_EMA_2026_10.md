# MOSS Full Qwen EMA acceptance (2026-10-18)

This extends `2895ea71` with CPU acceptance of Full Qwen EMA and fixes a common EMA continuation defect. The existing EMA implementation already selects optimizer-owned parameters, including Qwen; no parallel EMA implementation or new API option was introduced. GPU was unavailable and was neither polled nor used.

| Surface | Verified on CPU | Boundary |
|---|---|---|
| Ownership | TE-only or joint DiT/caption + Qwen; all optimizer-owned language parameters included, frozen vision/VAE excluded | Other MOSS methods and optimizer/kernel cross-products retain their prior acceptance |
| Averaging | Independent FP64 oracle against FP32 shadows, update intervals 1 and 3, decay exponent correction | Only CPU shadows measured; CUDA shadow/memory pending |
| Continuation | Ordinary and MNT2/GAS4, intervals 2/3, checkpoint between EMA applications; live weights and shadow tensors match uninterrupted training | Same settings and saved state; existing missing-state/reset/refiner-refusal behavior retained |
| Export | Normal Full writer, complete Qwen, FP32/BF16 rounding, sharded reload and actual text-to-image generation | Averaging is per parameter; no convergence/quality claim |
| Rollback | Successful EMA export and injected Qwen writer failure preserve all live weights, identities and run name | Shared disk-stash CUDA memory test remains deferred |
| Preview | Live Qwen conditioning retained; weights, shadows, counter, RNG and modes unchanged | No new EMA-preview option; existing previews use live weights |
| Latest | Automatic continuation chooses live Full checkpoint rather than averaged export | EMA weights may initialize a fresh run; dedicated shadow state accompanies live optimizer state |
| U-Net | Residual, gated, parent, hybrid and parent-hybrid owned parameters reload equal to their EMA shadows | Official-weight GPU and additional layout/dtype cross-products pending |
| API/UI | Real ASGI POST/GET params/PUT, YAML preflight and actual CPU training consume all four existing EMA controls | Owner live UI/build/type-check pending |

The defect was in common `BaseTrainer.load_ema_state`: `_ema_step_counter` was restored only when a local refiner existed. For an ordinary Full TE run interrupted before an interval boundary, the next update occurred at the wrong optimizer step even though the shadow tensors loaded correctly. The loader now restores a nonnegative integer counter for all trainers. Intervals of one preserve the existing update arithmetic; intervals above one now preserve continuation phase. EMA default fallbacks in the touched backend/UI paths use the existing SSOT without changing values.

The independent oracle accumulates expected values in FP64 from optimizer-step snapshots, rather than calling EMA implementation helpers to compute the reference. FP32 shadow comparison uses `atol=rtol=1e-6`. Serialized EMA tensors equal their FP32 shadows exactly, or the explicit BF16 rounding; live weights after export and frozen parameters are compared bitwise. No tolerance was widened.

The normal live checkpoint and its `*_ema_state.pt` are the exact-continuation pair. The separate `_ema` averaged artifact is fully loadable for inference. Missing/incompatible EMA state follows existing reset behavior (local-refiner strict refusal remains); this audit does not claim exact continuation when state or settings differ.

Four old refiner-writer test fixtures lacked the ownership attributes required by the prior Full TE writer change. They now explicitly model `train_unet=true`, `train_text_encoder=false` and an empty config; no refiner runtime behavior was changed. The real refiner continuation/parked-EMA suites are also included in regression.

Verification: **199 CPU passes, one CUDA-only test skipped**, including **22 dedicated Full TE EMA cases**, in 134.95 seconds. Frontend helpers pass 28 tests and 11 syntax transpiles. Changed Python compiles; the real BaseTrainer/API imports and OpenAPI/default checks pass with CUDA untouched.

See the machine-readable receipt（非公開証跡） and regenerated [405-default / 445-row census](../reference/validation/moss_training_options_2026-10.md). Frontend static review covers schema-owned defaults, option transport/editing, CPU/CUDA device choices, disabled/pinned values and existing cancellation/error paths. Helper tests and syntax transpiles are separate from owner build/type-check.

Acceptance uses native floating FP32/BF16 fixtures. Full TE/EMA generation parity with an unowned packed backbone was subsequently accepted in the [packed execution audit](MOSS_IMAGE_FULL_TEXT_EXECUTION_2026_10.md); tensor retention alone did not prove execution parity. Official-size GPU training, EMA memory/throughput, convergence/quality and remaining method/optimizer/kernel combinations are pending. The overall MOSS goal remains active.
