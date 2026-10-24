# ConvRot INT8 autotune PR2475 assessment and plan

## Source and assessment

[sd-scripts PR2475](https://github.com/kohya-ss/sd-scripts/pull/2475), merged as `ff8755f4d87f149b9920d2fd0818a0a9888e1541`; inspected head `301deb10b37f53cd1dd5c2afca68c0ec04f43859`. The complete two-file patch adds four Triton INT8 GEMM launch candidates to six existing candidates, shared by tensorwise/per-channel scales. It changes launch search, not checkpoint quantization, activation rounding, accumulation or backward. Its source identifies Apache-2.0 and the Comfy-Kitchen/NVIDIA provenance.

Upstream reports Ampere throughput improvements and a smaller Blackwell bs1 benefit; those are upstream measurements, not SushiUI results. This machine is RTX 6000 Ada, with comfy-kitchen 0.2.28 and triton-windows 3.7.1.post27. The installed registry prioritizes native CUDA (CUTLASS/cuBLAS, fused activation rotation/quantization), then Triton, then eager. Consequently, expanding Triton's launch list alone cannot improve an already selected native CUDA path. The native and Triton activation quantizers can compute different functions; do not force a backend switch or claim free numeric equivalence.

Verdict: viable with caveats, for the existing Triton path. No general speedup is established yet. Full mutable INT8 bases remain prohibited. Legacy dequant-forward training and floating BF16 backward do not acquire INT8-GEMM acceleration from this change.

## Shared ownership and implementation

1. Add a shared ConvRot execution boundary used by `ConvRotInt8Linear`, declared adapter-base forwards, shared frozen transient/cached/prefetch autograd nodes and request QKV fusion. Each architecture retains its admission and artifact contracts; no architecture gets a new training mode implicitly.
2. Preserve Comfy-Kitchen backend priority and its native CUDA/eager function. If the selected implementation is its compatible Triton INT8 function, reuse the installed JIT GEMM bodies in independently owned autotuners with the expanded ten-candidate list. Reuse its activation rotation and quantization. Do not edit the venv, global registry, upstream tuner configs/caches or weights. This avoids a second numerical kernel implementation and concurrent global monkeypatching.
3. Lazy GPU-only initialization; imports must leave CUDA uninitialized. Gate the private dependency ABI and fall back to the original implementation before execution when unsupported. Runtime CUDA/device errors propagate. Keep the custom-op/fake shape contract for compile; caches contain launch decisions, never weights or model tensors.
4. Record only the actual backend and selected launch config in probe receipts. Native CUDA selection remains unchanged. Any adoption decision is conditional on correctness and measured benefit. Address shape/index limits explicitly rather than inherit silent large-offset corruption.

The shared component owns dispatch/tuners because every participating architecture calls the same operation. Architecture-specific loaders, LoRA/Control/full-refiner policy, gradients, block swap, cache lifetime and serialization remain individual: this PR does not justify changing those equations or gates. Quantization export/format and adapter base-function declarations remain unchanged.

## CPU acceptance before stopping production

- Compile and real-import changed backend files with the documented CUDA trigger stubs; assert CUDA uninitialized.
- Verify independent candidate/cache ownership, supported/unsupported ABI behavior, backend preservation, scalar/per-row scale and bias handling, fake/compile shape, exceptions and no state-dict mutation.
- Exercise inference, adapter-base, QKV, and frozen transient/cached/prefetch routes; use CPU substituted kernels only for plumbing and gradient oracles, never claim physical performance from them.
- Run relevant existing architecture/quantized-training regressions. No API/frontend parameter changes are planned; if scope changes, update OpenAPI/defaults/UI checks before release.

## One grouped GPU window

Stop run185 once only after CPU acceptance and the full driver are ready. Save original params/sample/YAML, fresh source checkpoint/state/optimizer hashes and stop/start request guards under ignored evidence. Do not copy full weights unnecessarily. Preserve the existing generation model. Run isolated children, no extra servers or package installation.

Compare native CUDA, original Triton six and expanded Triton ten, alternating matched input/weights, with first-use tuning/compile separated from repeated warm timings. Include MOSS qkv/FFN shapes at M=4127 and16508, small/odd token counts, representative Anima dimensions, scalar/per-channel scales, bias, BF16/FP16/FP32 output and non-contiguous inputs. Check exact old/new Triton outputs; compare native numerics separately. Record GPU clocks, peak allocated/reserved VRAM, actual backend/config and failures. Force individual added configs through small integer-reference correctness cases, since an autotuner may never select them on Ada.

Verify the real shared Linear plus LoRA input/adapter gradients and at least two optimizer updates, checkpoint/recompute and bounded backward-cache paths; ensure frozen bytes and serialized state remain unchanged. Compare repeated inference and forward/backward wall times, not GEMM-only numbers. Actual CUDA and compile/custom-op smoke plus explicit release are required. Keep the matrix bounded; no official-model end-to-end acceleration claim from synthetic layer probes.

If fixes require several rounds, keep the same reserved stop window through implementation and revalidation rather than repeatedly resume/stop, as authorized by the owner. Preserve failure logs. Always finish by resuming original run185 settings/source optimizer once, and verify at least two finite actual updates,942 named optimizer entries restored/0 fresh and unchanged params/sample/YAML. Never repeat a start blindly if its guard exists. Long durable jobs may use one verified follow-up under the repository workflow.

## Completion and adoption

Publish an implementation/ownership table, CPU/GPU evidence, first-use/warm speed, VRAM/numerical/gradient results and explicit Ada-only physical acceptance; Ampere/Blackwell remain source-only until measured there. Commit results on this branch. Preserve parallel main work and owner dirty files; any main integration is contingent on CPU/GPU results and production recovery. Keep settings/source/logs/images and account for disposable compiler caches in the shared probe inventory.

## Recorded acceptance

[GPU acceptance; production recovery gate pending](../audits/CONVROT_AUTOTUNE_2475_2026_10_24.md).
