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
| `dit.forward.<role>` | Actual root model forwards under positive/null/SLG/regional roles, including additional reference/style forwards under that role; cache-served predictions do not create a forward count |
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

## Consolidated GPU window

Keep production run185 running during CPU instrumentation work. When scripts
and configuration cases are ready, one bounded stop/verify/resume window is
authorized by the owner; a stopped DB flag alone is not GPU release. Protect
the current latest checkpoint/optimizer/state, original params/sample and active
worker identity immediately before stopping. Resume the production latest after
the batch and verify actual finite updates and named optimizer restoration.

| GPU item | Fixed comparison / evidence | Preparation state |
|---|---|---|
| Instrumentation cost | Same official SFT1024/50/CFG3/seed14, native, no approximation: wall-only versus events; exact image hash, outer latency and event warnings | CLI ready; physical CUDA pending |
| Stage attribution | Load/Qwen/transfer/positive/null/VAE/save, first/rest and end-to-end wall versus nested stream spans; event/main-stream completion validation | CPU wiring verified; physical CUDA pending |
| Resident cold/warm | Same owner/components over repeated calls, keep-hot off/on; report cold separately and warm median, no source reload between warm calls | Existing residency flag ready; same-process repeated-run driver still needed |
| Compile cold/warm | Same source, shape, attention, residency; count executed/fallback blocks, isolate first compile and warm runs, compare image/numerical delta | CLI flag ready; repeated-run driver and physical CUDA pending |
| Attention | Native versus Flash, same residency/source/precision/recipe; record actual executed backend and image deltas; no speed inference from tiny tests | CLI ready; physical CUDA pending |
| ConvRot versus decoded BF16 | Bound the decoded source function and extra VRAM, compare model output and images; time conversion separately; retain source hashes | Needs bounded materialization/forward-policy preparation; no new full weight copy made |
| Qwen kernel availability | Profile Qwen share first; current convolution/GDN reference fallbacks remain. Separate installed-library compatibility from any future dependency installation decision | Inspection only; no packages changed |
| Approximate acceleration | Fewer steps/FBCache/Spectrum only after exact baseline; text/layout/image-quality suite, changed forward counts and timing | Separate quality acceptance; not enabled by instrumentation |

Use a small representative prompt set including short natural language and text/
layout prompts after the first functional baseline. Hold prompt/seed/resolution/
sampler/CFG/skip layers/precision fixed within each comparison. Repeat warm runs
and compare their median; cold compile/load is reported independently. Do not
change optimization defaults from one prompt or from CPU/fake-event tests.

The next stage follows [shared sparse attention](SHARED_SPARSE_ATTENTION.md) and its [plan](SHARED_SPARSE_ATTENTION_PLAN.md). attention.full_kv adds nested kernel-region timing. Same-owner comparison is available through tools/probe_moss_image_performance.py. GPU results remain pending.
