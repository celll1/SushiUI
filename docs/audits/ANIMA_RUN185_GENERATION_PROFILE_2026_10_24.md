# Matched run185 Anima generation profile — 2026-10-24

This audit compares the actual saved run185 topology with native Original Anima,
replacing the older `hybrid16_8_4-fullrank-initialized` comparison. It measures
generation, not training throughput. Machine-readable receipt（非公開証跡）
and [committed plan](../decisions/ANIMA_RUN185_GENERATION_PROFILE_PLAN.md).

## Findings: why the low-resolution result reverses

The six-sample medians show run185 slower at 512px but about 41–42% shorter at
1024/1536px. Its 512px samples have substantial between-round drift: KV ON is
2.916–3.145s in round 0 and 2.190–2.271s in round 1. Even its fastest 512px ON sample
is slower than the slowest native ON sample (1.824s), so the direction is clear;
the median 45% penalty is not a universal steady-state penalty. GPU clocks were
not locked. At 1024/1536 the speed advantage is much larger than observed ranges.

The reduction is inside denoising. VAE decode remains about 0.05/0.21/0.48s at the
three resolutions for both models. Warm text inputs are reused; this does not
measure first-prompt encoder latency. Native and run185 1024 images were viewed:
both depict the public fox/vase prompt and are nonblank, with different learned
appearances. This is a functional screen, not a quality ranking.

Within the same run185 diagnostic, a quarter-token coarse block barely becomes
cheaper at 512px. At 1536px it becomes much cheaper. These are inclusive block
CUDA-event spans averaged over the native fine or coarse calls, not FLOP counts.
Auxiliary spans sum disjoint CNN/hybrid calls (including their internal resize
children), as a share of that diagnostic denoiser; do not add them to the
exclusive component table again.

| px | Fine ms/block | Coarse ms/block | Coarse / fine | CNN + hybrid share |
|---|---:|---:|---:|---:|
| 512 | 2.266 | 2.117 | 93.4% | 13.0% |
| 1024 | 5.439 | 3.715 | 68.3% | 11.1% |
| 1536 | 17.861 | 3.842 | 21.5% | 5.9% |

This supports a fixed-cost/small-matrix efficiency explanation at low resolution:
all 28 full-width inherited blocks still read their weights and launch operators,
while pooling, CNN feedback, local corrections and skips add work. A quarter of
the tokens does not imply a quarter of block latency. At high resolution the
attention/MLP arithmetic reduction dominates those additions. This interpretation
is bounded by instrumented spans, rather than an exact decomposition of the
uninstrumented wall-time difference.

The 1024 full-generation traces contain **21,892 → 26,276 kernel events
(+20.0%)**, while cumulative kernel device time falls
**1801.0 → 916.4ms (-49.1%)**.
The count includes identical codec/sampling phases. More launches despite less
device arithmetic supports targeting execution overhead; kernel sums and event
spans are different quantities and must not be added. The traces do not prove
that every launch gap is on the primary wall-time critical path.

Separate CPU metadata microbenchmarks measure about 59–62ms of validation/preview
work for 32 denoiser calls, including repeated geometry preview roots. That is
too small to explain the roughly 0.8s 512px median gap by itself. These CPU estimates
can overlap GPU work and are not a promised wall-time saving.

## Ranked opportunities and decisions

| Priority | Opportunity / decision | Evidence and ownership |
|---|---|---|
| Available | Opt-in fixed cross K/V reuse | Exact pixels in all 72 primary rows and cross-round checks. run185 median reduction is about 9.6%/2.6%/1.5% at 512/1024/1536, with about 0.23–0.25 GiB extra allocated memory. Existing shared cache; no new implementation/default change. |
| Next investigation | Batch the conditional/unconditional CFG calls | The stock Anima sampler performs two separate forwards per step. A batch 2 port could amortize inherited-weight traffic and launches at small grids. It needs individual Anima conditioning/mask/timestep marshalling plus shared concat/cache ownership, extra activation VRAM and a new parity gate. Style/FBCache/NAG branches require separate admission; no speedup is claimed yet. |
| Next investigation | Fuse CNN/block pointwise work or use shape-bound graph replay | Kernel count grows 20% despite less device arithmetic. Shared `core.rewiring.multiscale.FineResNet`/local correction operators are sensible narrow targets; capture boundaries, shape/CFG lifetime and invalidation remain individual Anima integration. No local compiler/Windows/GPU acceptance is claimed. |
| Smaller exact candidate | Retain allocator workspaces during explicit keep-hot ownership | The stock Anima path calls `empty_cache` after denoising and decode even when components stay hot; traces include allocation/free overhead. Investigate the common keep-hot/eviction boundary rather than a global allocator change. Reserved VRAM may grow; release/cancellation/training handoff still need physical acceptance. |
| Smaller exact candidate | Precompute immutable validated geometry plans | Approximately 60ms serialized CPU work per 16-step CFG generation in this microbench. Shared rewiring preview/runtime ownership; key by validated topology and geometry and invalidate on structural changes. Preserve tamper detection; do not cache an unchecked mutable dict. |
| Rejected here | CNN channels-last weight conversion | No clear speed improvement and latent max error 0.53125, relative L2 about 2.92%; original contiguous output restored exactly. Existing shared CNN operators, no duplicate implementation. |
| Rejected here | Replace explicit FA2 with native SDPA at 1024 | This small contrast is slower for both models and changes final latents; no quality acceptance or default change. Existing common attention conduit remains the owner. |
| Separate model change | Remove trained CNN/skips or skip layers | Changes the learned function and requires new quality/training acceptance; not an exact execution optimization demonstrated here. |

PyTorch documents [pointwise fusion](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#fuse-operations)
as a way to reduce memory traffic and launches, and [CUDA graph replay](https://docs.pytorch.org/docs/2.14/notes/cuda.html#cuda-graphs)
as a way to reduce host submission overhead. These explain the candidate mechanisms;
they do not establish compiler support, numerical parity or speed in this local
Windows checkout. Additional graph/compile tests need their own grouped GPU gate.

![Repeated latency and separate 1024 component diagnosis](data/ANIMA_RUN185_GENERATION_PROFILE_2026_10_24.png)

## Exact structure and method

Run185 uses the native 16-channel/stride 8 codec and D2048 / 28 inherited DiT blocks:
6 fine, 16 coarse, 6 fine; a separate fine-grid CNN256 through the 16-block middle;
rank 64 local/boundary/skip modules and `adaptive_parent_v1`. Its one boundary is
not the old full-rank fusion. No VAE swap, token lift, teacher replay or runtime
reference was introduced. Loaded topology is checked against saved metadata.
Checkpoint/source/topology identities and parameter dtypes are in the receipt.
The training checkpoint stores FP32 masters. The private inference probe casts
its denoiser to BF16 and explicitly selects validated companions from the saved
production base; the native source already stores BF16. Discovery in an output
directory can otherwise mistake another training save for an encoder. The
failed FP32/wrong-companion attempt contributes no timing. Frozen companion
hashes, unchanged primary-generation AST and cross-round identical pixels bound
reuse of the earlier native round, which already used those correct components.

At square 512/1024/1536, fine image token counts are 1024/4096/9216 and middle
coarse counts 256/1024/2304. Relative to 28 full-grid blocks, the image-token-linear
term is `(12+16/4)/28 = 57.1%`; image self-attention's quadratic term is
`(12+16/16)/28 = 46.4%`. These exclude text, CNN, normalization, skips and memory
traffic; they are not latency predictions. All inherited block weights remain.

RTX 6000 Ada 48 GB, batch 1, Euler 16, CFG 3, seed 713, BF16 generation, explicit FA2,
identical public prompt/negative/noise and keep-hot residency. Six samples per
model/resolution/KV condition span opposite architecture order rounds
native→run185→run185→native, balanced OFF/ON and two warmups per resolution.
Model loading and private dtype normalization are outside timed generations.
The receipt's load_seconds covers the manager load only. Primary throughput
has no fine-grained timing wrappers;
both paths include one pre-decode latent clone. GPU clocks were not locked;
telemetry, individual samples, standard deviation and MAD are retained.
Masked text calls may use the conduit's native fallback; observed FA2 is required.
Cross-model images need not match because topology and trained weights differ.

## Repeated generation results

Negative latency change means run185 is faster. Values are median(min–max),
seconds; VRAM is maximum allocated GiB across six samples. Reserved peaks and
denoise-only distributions are in the receipt.

| Square px | KV | Native seconds | run185 seconds | run185 latency change | Peak allocated native → run185 GiB |
|---|---|---:|---:|---:|---:|
| 512 | OFF | 2.084 (2.034–2.113) | 2.869 (2.473–3.448) | +37.6% | 6.309 → 6.401 |
| 512 | ON | 1.785 (1.735–1.824) | 2.593 (2.190–3.145) | +45.3% | 6.538 → 6.635 |
| 1024 | OFF | 6.968 (6.667–7.140) | 4.135 (4.075–4.208) | -40.7% | 9.405 → 9.499 |
| 1024 | ON | 6.878 (6.645–7.021) | 4.028 (3.928–4.088) | -41.4% | 9.632 → 9.728 |
| 1536 | OFF | 18.526 (18.320–18.581) | 10.796 (10.588–10.852) | -41.7% | 14.570 → 14.664 |
| 1536 | ON | 18.445 (18.285–18.465) | 10.637 (10.528–10.747) | -42.3% | 14.795 → 14.914 |

All primary same-checkpoint KV and diagnostic outputs match exactly, including
decoded pixels. Cache teardown retains zero bytes. This does not establish
cross-model output/quality equivalence or speed on other hardware/batches.

## Separate component attribution

Four-step diagnostic passes record nested CUDA-event timeline spans and CPU
wall spans. The table shows exclusive time per denoiser call and its fraction
of that diagnostic's denoiser CUDA span. Exclusive rows partition nested work;
inclusive parent spans must not be added again. CUDA spans can include host
launch gaps and are not kernel-busy time. The trace's kernel self times supply
separate evidence. `denoiser` exclusive includes unassigned runtime/IO work
and diagnostic wrapper overhead; it cannot by itself identify a runtime bottleneck.
fine/coarse block exclusive includes modulation, normalization and residuals.

| Model | Component | CUDA exclusive ms/call | Diagnostic fraction | CPU exclusive ms/call |
|---|---|---:|---:|---:|
| native | fine.self_attention | 88.965 | 41.6% | 82.750 |
| native | fine.mlp | 68.216 | 31.9% | 8.447 |
| native | fine.cross_attention | 29.410 | 13.8% | 27.600 |
| native | fine.block | 16.778 | 7.9% | 49.754 |
| native | ops.cat | 5.008 | 2.3% | 15.894 |
| native | conditioning.adapter | 3.842 | 1.8% | 7.303 |
| native | denoiser | 0.511 | 0.2% | 3.880 |
| native | cache.identity | 0.338 | 0.2% | 6.717 |
| native | conditioning.preprocess | 0.240 | 0.1% | 0.619 |
| native | position_embeddings | 0.238 | 0.1% | 1.137 |
| native | output_head | 0.152 | 0.1% | 0.739 |
| run185 | fine.self_attention | 26.580 | 17.1% | 16.668 |
| run185 | fine.mlp | 22.350 | 14.4% | 2.093 |
| run185 | coarse.self_attention | 21.136 | 13.6% | 23.112 |
| run185 | coarse.block | 16.219 | 10.4% | 20.149 |
| run185 | coarse.cross_attention | 10.626 | 6.8% | 11.824 |
| run185 | cnn.step | 10.423 | 6.7% | 13.820 |
| run185 | fine.cross_attention | 8.879 | 5.7% | 8.390 |
| run185 | coarse.mlp | 8.334 | 5.4% | 3.071 |
| run185 | denoiser | 6.415 | 4.1% | 10.828 |
| run185 | fine.block | 6.095 | 3.9% | 13.479 |
| run185 | ops.cat | 4.772 | 3.1% | 8.713 |
| run185 | conditioning.adapter | 4.501 | 2.9% | 4.724 |
| run185 | cnn.down | 2.334 | 1.5% | 2.790 |
| run185 | cache.identity | 1.415 | 0.9% | 4.830 |
| run185 | hybrid.detail_gate | 0.916 | 0.6% | 0.801 |
| run185 | hybrid.local | 0.858 | 0.6% | 2.138 |
| run185 | ops.avg_pool2d | 0.855 | 0.6% | 1.072 |
| run185 | ops.interpolate | 0.735 | 0.5% | 1.429 |
| run185 | hybrid.skip_restore | 0.388 | 0.3% | 0.748 |
| run185 | hybrid.skip_capture | 0.386 | 0.2% | 0.837 |
| run185 | position_embeddings | 0.254 | 0.2% | 0.544 |
| run185 | cnn.encode | 0.250 | 0.2% | 0.219 |
| run185 | hybrid.up | 0.241 | 0.2% | 0.240 |
| run185 | cnn.decode | 0.101 | 0.1% | 0.231 |
| run185 | conditioning.preprocess | 0.095 | 0.1% | 0.332 |
| run185 | output_head | 0.095 | 0.1% | 0.390 |
| run185 | hybrid.down | 0.062 | 0.0% | 0.279 |

The receipt includes all three resolutions, actual input geometry, CUDA/CPU
inclusive/exclusive totals and top 50 profiler operators. Full 1024 traces remain
in protected local artifacts. Fine-grained timing changes launch overhead;
these diagnostic absolute times do not replace primary throughput.
Kernel-only totals use Chrome trace `cat=kernel`; operator and user-annotation
rows are retained separately and must not be added to those kernel totals.
The single paired wall contrast below includes noise: a negative delta is not
evidence that instrumentation accelerates generation.

| Model | px | Uninstrumented seconds | Instrumented seconds | Observed delta | Latent max error |
|---|---:|---:|---:|---:|---:|
| native | 512 | 0.560 | 0.783 | +39.8% | 0.0 |
| native | 1024 | 1.916 | 1.971 | +2.9% | 0.0 |
| native | 1536 | 5.060 | 4.819 | -4.8% | 0.0 |
| run185 | 512 | 0.615 | 0.717 | +16.7% | 0.0 |
| run185 | 1024 | 1.235 | 1.480 | +19.8% | 0.0 |
| run185 | 1536 | 3.213 | 2.939 | -8.5% | 0.0 |

## Bounded optimization experiments

Native SDPA contrast at 1024 has two samples per KV condition and independent
backend warmness limitations. Numerical error is against the matching FA2
reference, rather than against another architecture.

| Model | KV | Native SDPA median seconds | Maximum error against FA2 |
|---|---|---:|---:|
| native | OFF | 7.569 | 2.67578 |
| native | ON | 7.476 | 2.67578 |
| run185 | OFF | 4.425 | 0.421875 |
| run185 | ON | 4.291 | 0.421875 |

CNN channels-last weight layout: four warm trials, median **4.128s** versus primary contiguous **4.028s** (+2.5% latency). Maximum latent error **0.53125**, relative L2 **0.0291801**. The original contiguous layout was restored and its original output rechecked. This is a bounded private-process experiment, not a production adoption or a general layout recommendation.

No learned CNN/skip/gate was disabled to obtain a faster result. No private
probe layout or settings were written back to production.

## Ownership and maintenance

| Component | Shared / individual and reason |
|---|---|
| `tools/anima_profile_spans.py` | Shared nesting, exclusive arithmetic, geometry and reversible patch ownership; architecture-specific inventory function labels Anima modules |
| `tools/probe_anima_run185_profile.py` | Individual Anima experiment using the existing production manager; topology, condition paths and native codec remain owned by their original implementations |
| KV and attention | Existing common request cache/conduit, no second cache/backend implementation |
| Private supervisor | Local-only configuration/source guards, serial child ownership and original-setting recovery; private paths and weights excluded from Git |

CPU 33 tests + 9 subtests pass; three changed Python files compile and real-import
with CUDA uninitialized, including the exact dependency entry point in a fresh
process. Existing warnings are dependency deprecations and CPU autocast. No
frontend, API, default or production runtime source was changed, so UI/build
acceptance is not asserted for this probe-only investigation.

## Reproduction boundary

The CLI is `tools/probe_anima_run185_profile.py` (`--help` does not load CUDA).
Run only in a separately coordinated idle GPU window, with pre-registered fresh
output roots. Execute native round 0, run185 round 0, run185 round 1, native round 1;
request `--diagnostics` on round 0 only. Explicit `--companion` should point to
the native base model so encoder/VAE selection does not depend on the output
directory. The tool refuses an active owner API and never stops/starts training.
CPU reproduction uses the AGENTS CUDA-import stubs plus CUDA availability false,
then the profiler and fixed-condition KV test suites named in the JSON receipt.

## Production recovery and failure history

The first standalone probe failed at circular import initialization before
model/GPU work. Its conservative supervisor resumed production. The tool now
initializes API defaults before importing the pipeline, with a fresh-process
regression. That history is retained; a new normal stop used fresh protected
state before the actual serialized GPU batch. Failed attempts are never erased.

Original run185 resumed from **51997** and demonstrated
**51999** with finite loss **0.13730350**.
Named optimizer owners: **942 restored,
0 fresh**, from `Anima_Original_UNet6F16C6F_CNN256_step_051997_optimizer.pt`.
API params, sample settings and YAML match their original snapshots. No probe
weights/optimizer or altered configuration were adopted. No server restart was
needed. Generated PNGs, traces, source, logs and configuration are preserved
under the shared probe inventory; no deletion was performed.
The observed final step budget is 3,801,424; scheduler
reconstruction notices are retained in the receipt with the unchanged config
proof. They must not be mistaken for a probe setting adopted by production.
