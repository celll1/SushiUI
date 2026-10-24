# Exact fixed-condition KV caches

Implementation status: bounded CPU/GPU acceptance on 2026-10-24, integrated into
main. Browser operation and unlisted compositions remain separate gates.
The [committed plan](../decisions/FIXED_CONDITION_KV_CACHE_PLAN.md) defines its scope.

## Options and default policy

All defaults originate in `backend/api/param_defaults.py` and reach the UI through
the schema endpoint. Image options are accepted by all four image transports,
queued/loop generation and gallery replay; audio uses the existing txt2aud API.

| Architecture | Option / default | Reused portion | Always recomputed |
|---|---|---|---|
| SD1.5 / SDXL | `cross_attention_kv_cache: false` | Cross normalization and text K/V; detached CFG concatenation | Image self-attention, Q, attention output and denoiser |
| Anima | Same, OFF | LLM Adapter output and normalized cross-attention K/V | Image self-attention, Q, timestep-dependent image features |
| YuE2 NAR | `yue2_nar_kv_cache: true` | Existing causal AR-prefix prefill per original acoustic chunk | Changing acoustic K/V, NAR blocks and every ODE velocity |

`cross_attention_kv_cache_max_mb` defaults to 512 MiB, range 1–4096. It bounds
retained image-cache entries, including source storages, CFG concatenations and
Anima conditioner outputs. Shared source/output storage is counted once across
entries, including aliases. LRU eviction and oversized entry bypass preserve the original computation. This is not a total VRAM limit;
temporary projections, model/encoder/VAE storage and allocator reservations are
outside that budget. YuE2 retains its existing per-chunk prefix shape policy;
the image-cache budget does not apply to it.

These caches are exact reuse, without quantization, pruning or dropped keys.
They are not free: retained tensors cost memory, and identity checks and cache
management consume CPU time. Small projections can cost less than this overhead.
Measured SDXL overhead and Anima memory cost justify keeping the newly introduced
image cache OFF; see the final GPU audit. YuE2 defaults ON to preserve its
existing production algorithm, rather than introducing a new optimization by default.

Correction to the earlier KV survey: production YuE2 already called
`vendor/nar.py:CachedNAR`, not the uncached reference `modeling_yue2.py:nar_velocity`.
This change exposes that existing behavior. OFF is a diagnostic comparison path:
it recomputes AR prefill on every velocity and releases the temporary prefix
afterward. AR and NAR weight halves must then remain resident together. OFF can
therefore need **more** VRAM even though persistent prefix storage is removed.

## Shared and individual components

| Component | Ownership | Reason |
|---|---|---|
| `core/inference/fixed_kv_cache.py` | Shared cache, identities, accounting, counters and scope | One lifecycle/invalidation policy for the image hooks; metrics and producer identity reused by YuE2 |
| `sd_cross_kv` | Shared by Unified, NAG and NegPip processors | Identical raw cross normalization and K/V projection; guidance/signed-V operations stay downstream |
| `fixed_condition_cat` | Shared by all three SD sampling loops | Standard CFG otherwise creates a new context object each step, preventing projection reuse; outpaint delegates to inpaint |
| SD processor installation | Individual pipeline integration | Stock diffusers normal processors have no cache hook; install Unified for an active scope and restore using existing finally blocks; NAG keeps its own processor |
| Anima `compute_qkv` hook | Individual | Own RMS normalization and BSHD layout; no image RoPE/self-attention caching |
| Anima `_preprocess_text_embeds` hook | Individual | LLM Adapter otherwise recreates the cross context each step; masks and token IDs are dependencies |
| YuE2 `CachedNAR` | Existing individual engine | Sequential causal AR prefix and position conventions differ from independent cross projections; no second NAR engine |
| YuE2 `components.py` | Shared stage inventory within YuE2 | Staging and producer guards use the same AR/NAR module ownership list |
| REST/defaults/UI/queue/replay/PNG | Existing common plumbing | No parallel endpoint, cache model format or training configuration |

## Correctness and lifecycle

- Scope is a generation request, using a ContextVar rather than model/global
  tensor attributes. Nested calls reuse only the same owner and budget; OFF,
  unsupported architectures and compile requests suspend an inherited scope.
  Exceptions/cancellation release entries and references in finally blocks.
- Image identities include source object, shape/stride, mutation version, device,
  dtype, producer parameters/buffers, module/forward identity, supported adapter
  strength/activation state and autocast. Outputs modified by a consumer miss on
  the next use. Old versions remain bounded by LRU, never used as matching data.
- Training mode or enabled autograd bypass projection caching. CFG concatenation
  caches only detached sources; differentiable sources keep their original graph.
  No tensors enter state_dict or checkpoint payloads.
- Inference tensors without mutation counters, dynamic forward hooks, stochastic
  producers and composite dynamic base-execution requests bypass image reuse.
  Version checks require ordinary tracked tensor updates: direct `.data` edits
  and arbitrary stateful custom forwards are outside this contract. Models need
  exclusive inference ownership, as the existing pipelines already require.
- `use_torch_compile` bypasses the request cache with an explicit receipt reason;
  hooks also bypass while compiler capture is active. Physical compile/cache
  composition is not accepted by this change.
- SD NAG and NegPip reuse raw K/V before guidance or signed weighting. Prompt
  edits, CFG branches, masks, source/weight/dtype/adapter changes cannot reuse a
  mismatched entry. New padded context allocations may miss, reducing benefit.
  ControlNet, regional/style composition and unusual quantized producers need
  their GPU acceptance cells; cache misses remain ordinary computation.
- YuE2 preserves original chunks, prefix/token visibility, CPU FP32 noise draw,
  32-step midpoint solver, residual NAR graph and adapter stage order. ON verifies
  prefix/producer stability. Owned AR offload validates and rebinds buffer
  identities; arbitrary buffer transport and weight/dtype/adapter changes are
  refused. OFF recomputes without that persistent
  producer guard. Engine close clears prefix and position tensors. This option
  does not change AR autoregressive token-generation caches or training.

Image `cross_attention_kv_cache_actual` records requested/applied, budget, hit/
miss/bypass counts, peak bytes and zero retained bytes after teardown. `applied`
requires a cross-K/V hit; `conditioning_applied` separately reports concat or
Anima conditioner reuse. A compile/architecture bypass has a reason. Requested
flags and actual receipts persist in parameters and PNG metadata. YuE2 records
the effective flag and per-chunk counts/bytes under
`timings.nar.condition_kv_cache` through the existing audio result/sidecar route.

## Initial CPU acceptance

The acceptance receipt（非公開証跡）
contains exact commands, bounded microbench output and source hashes. No official
weights were created/downloaded, no CUDA context was initialized, and no server
or run lifecycle endpoint was called.

| Check | Result / boundary |
|---|---|
| Backend regression | 116 passed + 17 subtests; exact output and lifetime/gradient/default/API contracts |
| Tiny real diffusers U-Net | Stock normal vs Unified cached, two timesteps and CFG batch; identical CPU output, processors restored |
| SD/Anima dtypes | FP32/FP16/BF16 CPU; normal/NAG/NegPip and normalized Anima projection equality |
| Adapters/lifecycle | Composite LoRA strength/window changes, source/weight/output mutation, autocast, budget/eviction, dynamic hooks, exception/nested ownership and release |
| YuE2 | Native/residual ON/OFF velocity and solver equality, restricted visibility, producer mutation refusal, failure release; existing full 32-step oracle retained |
| Microbench | SD1.5-shaped, SDXL-shaped and tiny Anima K projection 9 → 1; tiny YuE2 AR prefill 9 → 1; all max absolute errors 0, release bytes 0 |
| Backend syntax/import | 18 changed/new Python files compiled and imported with CUDA initialization stubbed |
| Frontend | 79 contract tests; type-check exit 0 and isolated production build exit 0; built component sources match final source |
| Browser | Pending; worktree UI was not deployed to the serving instance |
| Production guard | run185 progressed 49,631 → 50,062, finite loss, running, parameter hash unchanged |

Expanded verification first exposed two pre-existing Qwen training-dispatch
fixture errors, reproduced on the base main revision: its trainer double lacked
`config`. The fixture now supplies `{}`; production training code is unchanged.
A peak-VRAM test also needed the explicitly CPU-only runner to report CUDA
unavailable rather than advertise hardware while initialization was stubbed.
All final checks above passed with that environment. Remaining warnings are
dependency deprecations and the existing CPU FP32 autocast warning.

To reproduce pytest acceptance, save this runner under an ignored local folder
and execute it with the repo venv from the implementation checkout. The checked-in
receipt selects the exact nine suites; CUDA availability is deliberately false.

```python
import json
import sys
import torch

sys.path[:0] = ["backend", "backend/tests"]
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
torch.cuda.is_available = lambda: False
torch.set_num_threads(2)
import pytest
with open("<PRIVATE_EVIDENCE>/FIXED_CONDITION_KV_CACHE_CPU_2026_10_24.json") as source:
    suites = json.load(source)["backend"]["suites"]
status = pytest.main(["backend/tests/" + name for name in suites] + ["-q"])
assert not torch.cuda.is_initialized()
raise SystemExit(status)
```

Microbench timings are single-process tiny CPU measurements, with counters and
fingerprinting overhead included. They are not official-model throughput or a
predicted GPU speedup; first-call initialization and OFF-before-ON order also
affect cold comparisons.

## GPU acceptance and further coverage

See the [final GPU audit](../audits/FIXED_CONDITION_KV_CACHE_GPU_2026_10_24.md)
for 118 CPU tests + 17 subtests, eight GPU groups, measured defaults and production
recovery. Initial CPU receipts above remain historical evidence.

`tools/probe_fixed_condition_kv.py` uses synthetic small models only. It emits
OFF/ON first/warm wall time, YuE2 preparation time, projection/prefill counts,
output errors, retained bytes and CUDA allocated/reserved peaks. It never
downloads weights or starts/stops any run. CUDA requires `--allow-gpu` **and**
an idle existing backend (`training/active` false, generation idle); unavailable
or unknown API state refuses. This check is not an exclusive lock against
outside processes. Reserve a coordinated GPU window before launch.

From the implementation checkout, using its repo venv and an output directory
registered in the main checkout's shared probe inventory:

```powershell
venv/Scripts/python.exe -X utf8 tools/probe_fixed_condition_kv.py --device cpu --dtype float32 --repeats 8 --output local/fixed-kv/cpu.json
# Future coordinated GPU window only; this command does not pause run185.
venv/Scripts/python.exe -X utf8 tools/probe_fixed_condition_kv.py --device cuda --allow-gpu --dtype float16 --repeats 32 --output local/fixed-kv/gpu-fp16.json
venv/Scripts/python.exe -X utf8 tools/probe_fixed_condition_kv.py --device cuda --allow-gpu --dtype bfloat16 --repeats 32 --output local/fixed-kv/gpu-bf16.json
```

The matrix below also contains unexecuted compositions. The final audit names
exactly which cells have real-weight GPU evidence; microbench rows alone do not
establish full-model acceptance. Use fixed seeds, identical noise/inputs and
matching Attention backends; compare final latent/velocity tensors before VAE
decoding. Record tensor tolerance/max/mean error, visible output, total wall
time, phase time and peak allocated/reserved VRAM. Separate model load, text
encode, denoise, VAE, OFF/ON first call and repeated calls. Alternate OFF/ON
order and warm kernels before speed conclusions.

| Batch | Architectures / cases | Acceptance |
|---|---|---|
| Core image | Official SD1.5/SDXL/Anima; FP16/BF16 where supported; CFG 1 and >1; normal/Flash backend | K/V hits, matched outputs; net denoise/total speed and memory tradeoff |
| Entry points | txt2img/img2img/inpaint/outpaint including nested delegation | No lost flag, receipt/replay correct, processors restored |
| Dependency changes | Positive/negative edits and masks; LoRA strength/windows, packed weights, model reload | Required misses or explicit bypass; no stale output |
| Composition | NAG/NegPip, style/regional/ControlNet, Anima native/residual/hybrid U-Net and partitions | Baseline parity per supported combination; cache benefit may differ |
| Lifetime | Cancellation, callback exception, back-to-back ON/OFF, small-budget eviction, compile request | Scope zero retained, no state_dict cache, original processor/gradient behavior |
| YuE2 | Official matched codec/prefix/noise; native/residual; full/restricted prefix; multichunk; adapter stage | ON one prefill/chunk, OFF 64/32-step chunk; matched latents/audio and expected AR staging |
| Resource decision | Long prompts/larger batch and YuE2 AR/NAR residency | Measure peak VRAM and wall time before proposing default-ON images |

The measured policy is image OFF, YuE2 ON, image capacity 512 MiB. The owner-authorized
GPU window and main integration are recorded in the final audit; remaining cells
must not be presented as completed. YuE2 ON/OFF does not measure a new speedup
over the preceding already-cached implementation.
