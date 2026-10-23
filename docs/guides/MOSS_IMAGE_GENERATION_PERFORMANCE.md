# MOSS generation timing and profiling

Implemented on `codex/moss-generation-performance` from main99e1957f9.
The [committed plan](MOSS_IMAGE_GENERATION_PERFORMANCE_PLAN.md) defines the
measurement-first optimization boundary. Timing support is not a measured speedup.

## Available measurements

Every MOSS image operation records request-local `moss_image_actual.performance`
using `host_perf_counter`. No public request parameter/default was added.
Existing routes deep-copy the free-form actual metadata to PNG/DB/gallery;
no frontend state or submit path changes. Existing `time_text_encode`,
`time_denoise` and `time_vae_decode` receive the corresponding host aggregates.
The native text encoder is unpadded:4096 is a truncation cap, not the actual
token count of every short prompt. Lowering that cap is not an established
speed optimization for the short fox baseline.

| Phase | Coverage |
|---|---|
| `generation.total` | Native generation plus residency/adapter cleanup and final allocator cleanup; excludes outer outpaint canvas preparation/reconciliation, model loading, saving and timing-report collection |
| `conditioning.prepare` | Text-adapter timeline construction, conditioning encoding and CPU staging |
| `text.tokenize` / `text.encode` / `text.forward` | Tokenization alone; complete native encode helper; actual active Qwen root forwards |
| `transfer.text_inputs` / `transfer.conditioning` | Input packet and cached conditioning movement; includes no-op calls |
| `transfer.stage.<component>` / `transfer.park.<component>` | Residency decision/movement, including retained no-ops; not a DMA-byte measurement |
| `denoise` | Complete sampling, conditioning updates, solver, guidance and callbacks |
| `dit.forward.<role>` | Actual root model forwards under positive/null/SLG/regional roles, including additional reference/style forwards under that role; output-level cache predictions that bypass the root do not count, while partial joint-residual reuse still enters and counts the root |
| `vae.encode` / `vae.decode` / `vae.final_decode` | All shared codec calls and the final decode including cast/clamp separately; in-loop calls remain nested in denoise |
| `postprocess` | Pixel conversion/color processing and CPU image-array transfer; PIL/canvas reconciliation stays in outer total where applicable |
| `progress.callback` / `cleanup` / `residency.cleanup` | Progress callbacks, individual cleanup operations and final residency policy |

Each row contains call count, cumulative/first/min/max wall seconds and remaining
wall time/mean excluding the first call. Parent spans include children and must
not be summed as disjoint work. Normal timings do not synchronize CUDA; host
dispatch durations are not GPU kernel durations. The generation result and RNG
must be unchanged. Diagnostic hooks and ContextVars are removed/reset on failure.

## Explicit GPU event profiling

The standalone probe accepts `--profile-cuda-events`, `--compile` and
`--keep-models-hot`. The latter two select existing generation settings; ordinary
defaults and saved run185 configuration are unaffected. Existing `--attention-type`
selects the kernel backend. The tool also separates `load_seconds`,
`generation_seconds` and `image_save_seconds` (PNG save plus image hashing).

```powershell
venv/Scripts/python.exe tools/probe_moss_image_gpu.py --checkpoint <LOCAL_SFT_PACKAGE> --output <FRESH_REGISTERED_OUTPUT> --size 1024 --steps 50 --seed 14 --prompt "A red fox sleeping in fresh snow, golden hour, natural wildlife photography." --profile-cuda-events
```

Register output/compile-cache paths with `tools/probe_inventory.py` first.
The probe checks the live backend is generation-idle and training-inactive.
It must not run alongside production training. CUDA events are created only
for this explicit diagnostic mode on a CUDA request; CPU requests never create
events even if the diagnostic scope is requested.

Events are collected after request completion with event waits, not device-wide
per-step synchronization. `cuda_ms`, `cuda_calls`, `first_cuda_ms` and
`remaining_cuda_ms` describe stream elapsed time, which includes launch gaps and
stream dependencies. Auxiliary-stream work is included only where it joins the
measured stream. These are not kernel-only profiler totals. Timing failures
retain wall measurements and warnings; a speed comparison with event warnings
must not be accepted as complete. `collection_wall_seconds` is separate from
the generation total, while the standalone end-to-end generation time includes
that overhead. Inspect actual observed attention, compile status and transfer
counts alongside timings.

## Consolidated GPU results

The single authorized window and measured decisions are recorded in the
[2026-10-23 acceptance audit](../audits/MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md)
and its sanitized receipt. Original run185 recovery is part of that acceptance.
The earlier ~260-second MOSS50-step probes included diagnostic localhost HTTP
waits; corrected native SFT50 takes48.575s and is byte-identical to the old PNG.
Normal serving latency must not be inferred from those older diagnostic totals.

| Candidate | Measured disposition |
|---|---|
| Timing/events | Same-owner12-step native12.599s versus events12.392s; exact image, no event warnings; deferred collection~2.49ms. Sample comparison only |
| Existing model residency | Official50-step native-hot warm40.826/41.306s, mean41.066s versus48.575s first native; identical image. Use when VRAM permits |
| Flash |12-step warm11.818s;50-step Flash+fusion+hot37.193s warm with small pixel delta. Pure Flash+hot50 was not measured |
| Shared Sol |12-step warm11.252s;50-step Sol+fusion+hot43.655s first request. Image pose/fur changes; quality acceptance stays experimental |
| BF16 decoded cache | Real projection0.415ms versus existing INT80.318ms; slower and output differs. Not implemented |
| Forced per-call dequantization |12-step warm18.587s; slower. Not adopted |
| Request-owned QKV fusion |50-step warm41.158s versus hot-native41.066s; exact image, extra1.109GiB. Implemented default-off for profiling, no total gain claimed |
| Compile request |44 forward-fallback blocks,0 compiled calls,12-step warm14.358s. Physical Inductor execution not accepted |
| FBCache0.12/warmup2 |50-step16.718s but collapsed image; API/UI quality warning, not recommended. Other settings and Spectrum uncalibrated |
| Qwen optional kernels | Short-prompt encode~0.9s first/~0.15s warm, small measured share. No dependency installation |

First means a new loaded owner, not an empty disk/JIT cache. Loading and saving
are separate receipt fields. Warm means subsequent same-owner calls; repeat
counts are small, one official SFT/prompt/seed. The12-step event phase table is
not extrapolated to50 steps. No defaults or production training flags changed.

## Shared implementation and maintenance

The [shared sparse specification](SHARED_SPARSE_ATTENTION.md) and its
[committed plan](SHARED_SPARSE_ATTENTION_PLAN.md) own policy,20-architecture
eligibility and reasons for protected components. Existing Sol operators are
reused. MOSS alone declares its native token ranges and projection installation.
The common ConvRot fused builder owns concatenation and source-identity checks;
MOSS generation_qkv owns eligible blocks, request lifetime and reversible copies.
No training cache/kernel duplication is introduced. The detailed shared versus
individual responsibility table and measured tradeoffs are in the audit.

Public tools/probe_moss_image_performance.py runs explicit native/events/flash/
sol/hot/dequant/fbcache/compile/fusion cases with one owner per case and1–3
repeats. Register its output/cache roots before use. It checks production is
idle; do not run it alongside run185. The actual backend and sparse/fusion use
must be inspected, not inferred from a requested flag. Future multi-prompt,
layout/text, other-checkpoint and other-architecture quality remains separate.

[2026-10-24 main publication and cleanup](../audits/MOSS_MAIN_PUBLICATION_2026_10_24.md) records latest-main compatibility,208 CPU passes, frontend checks, preserved assets and uninterrupted run185.
