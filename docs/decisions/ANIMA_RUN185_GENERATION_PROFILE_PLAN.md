# Matched run185 Anima generation profile plan

Owner-authorized investigation, 2026-10-24. Isolate changes on
`codex/anima-run185-generation-profile`; keep production running during CPU
preparation, then use one grouped GPU window and prove unchanged-config recovery.

## Exact comparison

Use the fresh normally stopped run185 checkpoint, never the older
`hybrid16_8_4-fullrank-initialized` example. Verify its saved topology before and
after loading: Original Anima 16-channel/stride-8 codec, D2048, 28 DiT blocks,
6 fine / 16 coarse / 6 fine blocks, independent high-grid CNN width256,
SDXL-like local/boundary modules, rank64 compressed skips and
`adaptive_parent_v1`. No VAE swap, lifted tokens, teacher replay or runtime
reference. Record checkpoint/topology/config hashes without committing private
paths, prompts, weights or optimizer payloads.

Compare native pretrained Anima against that production topology at batch1,
512/1024/1536 square, 16 Euler steps, CFG3, identical public prompt/negative,
seed/noise, BF16 computation, keep-hot residency and explicit FlashAttention2.
Use six repetitions per OFF/ON image-KV condition, split across two opposite
model-order rounds, with warmups and balanced OFF/ON order. Report individual
samples, median, range and dispersion; record GPU clocks/temperature when
available. Check effective backend, actual token grids, dtype, cache hits,
allocated/reserved peaks and stage residency. Model loading is separate.
One 1024px native-SDPA contrast per model distinguishes kernel sensitivity.
Cross-model images need not match: topology and trained weights differ.

## Attribution without hiding measurement overhead

Keep primary throughput runs free of fine-grained hooks. Separate diagnostic
passes add nested CUDA events and CPU wall spans around denoiser blocks,
self/cross attention, MLP, conditioner, local/boundary/skip modules, CNN
encode/feedback/steps/decode and adaptive detail gates. Partition fine/coarse
blocks by observed tensor geometry. Report inclusive/exclusive times without
double-counting nested spans, plus unassigned denoiser time. Compare diagnostic
outputs with the same uninstrumented checkpoint and report instrumentation
overhead. Record text encoding, denoise and VAE decode independently.

Capture one bounded torch profiler trace at1024 per architecture for kernel
and memory-layout attribution. Test only source-equivalent probe-local
execution alternatives justified by evidence (for example Conv2d memory format);
never disable trained CNN/skip/gates and label changed predictions a speedup.
Approximate removals may be discussed separately, not accepted as exact fixes.
No production topology, setting, weight, optimizer, API or default changes.

## Shared versus individual ownership

| Surface | Ownership and reason |
|---|---|
| Repetition/statistics, nested spans and lifetime | Shared probe utility; identical timing policy and overhead accounting |
| Generation and loaded model | Existing DiffusionPipelineManager; production staging/conditioning/sampling preserved |
| Anima fine/coarse/CNN labels | Individual probe adapter; saved topology and module inventory define real operators |
| Attention selection / KV cache | Existing common conduit and request-scoped cache; no parallel backend or cache |
| run185 stop/recovery | Local guarded supervisor; private paths/config/source hashes stay ignored |

## GPU and recovery gates

Before stopping, finish CPU instrumentation restoration/nesting/output checks,
compile and real-import with CUDA initialization stubbed, review source and
prepare every case. Register all output roots in the shared probe ledger.
Snapshot current API params/sample/YAML and worker identities. Send one normal
stop request, diagnose unknown outcomes read-only, wait for model/optimizer/state
save and worker exit, and hash the new source. Do not copy large weights.

The supervisor owns serialized bounded children, saves all failure history and
must restore production even if a diagnostic fails. Resume the original run
once after children disappear, with params/sample/YAML/source unchanged. Verify
at least two new finite updates and942 named optimizer owners restored/0 fresh
from the exact protected optimizer. No direct server lifecycle operations.
Other owners' GPU jobs cannot be stopped. No backend restart is needed for this
probe-only investigation. If a child fails, preserve its evidence, correct only
the diagnosed cause and retry that bounded cell within the same stopped window.

## Completion

Publish measured latency/VRAM, per-component attribution, output parity,
instrumentation overhead, limitations and ranked optimization opportunities in
an audit plus sanitized JSON. Distinguish generation from production training
throughput and measured findings from hypotheses. Commit plan before code;
commit completed source/docs with the required co-author trailer. Main
publication is a separate decision; leave the serving runtime unchanged.
Preserve config/source/logs/PNGs, refresh inventory and propose only measured
disposable caches for later owner-authorized cleanup.

## Completed acceptance

Four final model/round cases pass: 72 primary generations, six samples per
model/resolution/KV cell, exact same-checkpoint/cache/instrument outputs and
cross-round decoded pixels. Separate 1024 traces and all-size component spans,
native-SDPA/layout contrasts and CPU metadata timing are preserved. Both valid
1024 images and the comparison figure were visually inspected. CPU 33 tests
+ 9 subtests, syntax/real import and fresh-process startup pass without CUDA.

run185 resumed its original step 51997 checkpoint and reached
51999 with finite loss, 942 named optimizer owners restored and
0 fresh. Parameters/sample/YAML match; no private benchmark setting or weight was
promoted. No frontend/API/default/runtime code or server restart was needed.
Failure history and benchmark-preparation corrections are explicit in the
[measured audit](../audits/ANIMA_RUN185_GENERATION_PROFILE_2026_10_24.md). The report records both the low-resolution
penalty and high-resolution benefit, remaining uncertainty and ranked next
experiments. Source/docs remain on the isolated research branch for review.
