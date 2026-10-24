# Fixed conditioning KV cache implementation plan

Status: implemented; CPU accepted and GPU preparation complete, 2026-10-24. Base: a88215532. Work remains isolated on
`codex/fixed-condition-kv-cache`; do not stop run185 or restart serving processes.

## Scope and defaults

- Add opt-in exact cross-attention K/V reuse to SD1.5, SDXL and Anima generation,
  including their image/inpaint/outpaint entry points. Self-attention is excluded.
- `cross_attention_kv_cache` defaults OFF, with an explicit bounded memory budget
  `cross_attention_kv_cache_max_mb`. Cached tensors consume memory; speed and peak
  VRAM have not been measured, so an unconditional default-ON claim is unjustified.
- Correction to the preceding survey: YuE2 already uses `vendor/nar.py:CachedNAR`
  in the production pipeline, rather than `modeling_yue2.py:nar_velocity`.
  Expose `yue2_nar_kv_cache` without duplicating that algorithm. Default ON preserves
  existing behavior. OFF recomputes the fixed AR prefix per velocity evaluation;
  it is a diagnostic tradeoff and may need both AR/NAR weights resident.
- Inference only. No training cache or default change; never detach a training graph.

## Ownership and reuse

| Component | Shared / individual | Reason |
|---|---|---|
| Cache lifetime, counters, size accounting, tensor/weight identities | Shared inference utility | Same invalidation and exception/cancellation teardown rules |
| SD attention projection hook | Individual hook in UnifiedAttnProcessor | Diffusers cross normalization, shape and regional/style paths must be preserved |
| Anima projection hook | Individual hook in Attention | Own K/V normalization and layout; image self-attention is separate |
| Generation request scope | Shared decorator/context | Covers nested outpaint/loop calls without process-global tensor retention |
| YuE2 prefix execution | Reuse CachedNAR | Existing exact causal AR prefill and NAR-only ODE already have CPU oracles |
| YuE2 staging / OFF mode | Individual pipeline policy | AR offload is possible only while a persistent fixed prefix exists |
| REST/defaults/UI/metadata | Existing common generation and audio plumbing | No parallel endpoint or hardcoded frontend default |

## Correctness gates

Cache keys must distinguish conditioning tensors, tensor mutation versions,
producer identity/weights/buffers, dtype/autocast/device and adapter state. Keep
strong source references to prevent address reuse. Refuse/bypass untrackable
inputs, training/autograd and compiler capture. Changed prompts, CFG/NAG branches,
adapter strengths/windows, projections and device/dtype cannot hit stale entries.
Bound cross-cache storage and report hits/misses/bypasses/bytes in actual metadata.
An OFF request retains original numerical behavior and allocates no cache payload.
No cache tensors enter a model state_dict. Nested requests must not contaminate
each other; teardown must run on error and cancellation.

For YuE2, preserve prefix/token boundaries, original chunking, restricted codec
visibility, noise draws, 32-step midpoint solver, residual NAR topology and adapter
stage ordering. Release temporary prefix data before component cleanup. Document
which transport is allowed after prefill and invalidate weight-content changes.

## Delivery sequence

1. Commit this plan before implementation.
2. Update SSOT defaults and OpenAPI, then API/UI/capability/metadata/queue/replay.
3. Implement common bounded request cache and exact SD/Anima hooks.
4. Expose YuE2's existing NAR cache and implement a parity-checkable OFF path.
5. CPU numerical oracles, cache invalidation/lifetime/gradient tests, native and
   residual YuE2 coverage, API/default/serialization contracts. Compile and real
   import every changed backend file with CUDA initialization stubbed.
6. Frontend contracts/type-check/isolated build using installed dependencies.
7. Prepare opt-in GPU microbenchmarks and an official-weight acceptance matrix:
   OFF/ON output parity, projection/prefill counts, cold/warm wall time, allocated/
   reserved peak VRAM, retained KV bytes; CFG, adapters, U-Net and cancellation.
   Do not execute GPU work in this task, do not pause/resume production.
8. Record implementation boundaries, CPU results, GPU launch instructions and
   remaining gates in docs; commit the isolated implementation. No main merge
   or server restart is included in this request.

## Initial CPU completion

The [implementation contract](../guides/FIXED_CONDITION_KV_CACHE.md) records
shared SD projection/CFG helpers, individual Anima conditioning and existing
YuE2 NAR ownership, defaults, CPU acceptance and the unexecuted GPU matrix.
NAG/NegPip retain their guidance operations after the common raw-K/V hook.
Normal SD requests explicitly install and restore the cache-capable processor.
CPU: 116 checks + 17 subtests, frontend 79 contracts, type-check and isolated
build passed. run185 remained running with matching parameters; no GPU job,
production restart or main merge was performed.

## Authorized GPU and integration window (2026-10-24)

The owner authorized one grouped GPU window and temporary run185 suspension,
followed by original-configuration resume and demonstrated updates. Complete
all preparation before the cooperative stop; preserve config/sample identities,
fresh checkpoint/optimizer/state SHA and the original main/dirty-file identity.
Never repeat a stop/start request after an unknown outcome without diagnosis.

Fixed initial batch: FP16 and BF16 four-architecture microbenches; GPU lifecycle/
mutation/adapter/gradient checks; real SDXL image modes; real Anima native image
modes and existing hybrid checkpoint; dense real-weight YuE2 NAR ON/OFF with
full/restricted prefixes. Image modes cover txt2img, img2img, inpaint, outpaint,
NAG and NegPip; baseline txt2img and NAR use an OFF/ON/ON/OFF order. Use existing
weights only. No SD1.5 checkpoint is configured locally, so its GPU shape check
must not be presented as pretrained quality acceptance. New output roots enter
the shared inventory before launch. The scripts have finite per-case timeouts
and refuse a busy owner API; only their own child tree may be terminated.

Before main publication: review runtime source and defaults against measured
speed, allocated/reserved peaks, errors and released references; keep unsupported
or incomplete compositions bounded. Refresh appropriate CPU/import/frontend
checks for fixes, compare latest main ancestry and preserve concurrent work and
the owner's dirty file. Publish only a reviewed, compatible candidate. Activate
new API code through the existing restart endpoint during the stopped window if
needed; never launch a server. Resume original run185 once, prove its saved
optimizer restored without fresh owners and at least two finite updates beyond
the protected step, and record results and remaining gates in docs. Failed GPU
acceptance must not strand the promised production recovery or be called PASS.

## Final GPU acceptance and publication

Eight bounded GPU groups and 118 CPU tests + 17 subtests passed. Unique storage
accounting prevents Anima churn; 512 MiB opt-in capacity covers its NAG contexts.
Image cache remains OFF; YuE2 remains ON, with owned packed-buffer transport.
The Anima image return boundary is repaired. Source `f0de2c076` is integrated
ff-only into main; original dirty source and training settings are preserved.
See the [GPU audit](../audits/FIXED_CONDITION_KV_CACHE_GPU_2026_10_24.md) for
measurements, remaining gates and the separately verified production recovery.
