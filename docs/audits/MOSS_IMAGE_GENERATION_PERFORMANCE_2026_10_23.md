# MOSS generation performance and shared sparse acceptance — 2026-10-23

The separate `codex/moss-generation-performance` branch adds phase/forward
measurement, shared opt-in Sol attention, an optional SLA-style top-k adapter,
and request-owned ConvRot QKV fusion. Existing model residency is the measured
pixel-identical improvement. Fusion has no demonstrated whole-generation gain;
the tested FBCache recipe fails image quality. Dense defaults remain unchanged.

See the sanitized receipt（非公開証跡）,
[maintained specification and 20-architecture census](../guides/SHARED_SPARSE_ATTENTION.md),
[timing contract](../guides/MOSS_IMAGE_GENERATION_PERFORMANCE.md),
[initial timing plan](../guides/MOSS_IMAGE_GENERATION_PERFORMANCE_PLAN.md) and
[shared attention plan](../guides/SHARED_SPARSE_ATTENTION_PLAN.md).

## Source and experiment boundary

Planning commits: `0228022d7`, `99fab9524`, measured refinement `9f5e6e3d8`.
Implementation: timing `19af79fe3`, sparse `1f6458870`, fusion `4bbbb3a40`.
The final GPU source SHA-256 set is retained in the receipt. Subsequent code
changes only add an API quality warning and correct UI wording; they do not
change the measured numerical paths. The profiling closeout was committed on its separate branch. Subsequent
[main integration and bounded cleanup](MOSS_MAIN_PUBLICATION_2026_10_24.md)
are recorded separately; no server restart is included.

Hardware: NVIDIA RTX 6000 Ada 48 GB, SM89, PyTorch 2.10.0+cu130; existing
official Sol Triton adapter. No installed packages or serving dependencies were
upgraded. Official `OpenMOSS-Team/MOSS-Image-SFT` revision
`fc5de0d56fc910cbca6f6625a70f5f582b26deb1`, tensorwise INT8 ConvRot package,
1024×1024, Euler/uniform, CFG3, seed14, batch1, one fixed wildlife prompt.
The exact prompt remains in private evidence.
Native skip-layer configuration is fixed across each comparison.

Generation seconds exclude model loading and PNG saving; those are separately
recorded. “First” means the first request in a newly loaded case owner; it is
not a clean machine/JIT-cache measurement. Subsequent requests reuse that owner.
The same GPU window shares the recorded Triton cache. Small repeat counts,
one prompt/seed and one official SFT are functional/performance evidence, not
general quality or statistically robust speed guarantees.

## Correcting the historical 260-second interpretation

The older SFT50-step probe reported259.515s (Base268.437s). Its per-step safety
callback performed two urllib GETs through `localhost`; against this IPv4-only
API, IPv6-first connection attempts cost2.0053422s per GET. The explicit IPv4
address costs0.0014192s. The original12-step native run spent48.177s of76.711s
inside those diagnostic callbacks. The probe now uses `127.0.0.1`.

The corrected50-step native run takes48.575s and its PNG SHA-256 is **identical**
to the old SFT50 image:
`2265ab5cd4c90bdf7ebced2ddaf623efd530950b766db88db6ad38502d7c3cd6`.
Old receipts remain intact. Those historical totals included diagnostic waits;
they were not pure model or normal UI latency. The URL correction improves
measurement, and must not be sold as a fivefold model-kernel acceleration.

## Official50-step comparison

| Configuration | First request (s) | Subsequent requests (s) | Peak allocated (GiB) | Image versus native50 |
|---|---:|---|---:|---|
| Native / stage each request | 48.575 | — | 9.241 | Byte-identical PNG |
| Native + keep hot | 47.153 | 40.826, 41.306; mean41.066 | 17.113 | Byte-identical PNG |
| Native + fusion + hot | 47.865 | 41.021, 41.294; mean41.158 | 17.115 | Byte-identical PNG |
| Flash + fusion + hot | 44.255 | 37.193; mean37.193 | 17.115 | RMSE3.520; changed output |
| Sol + fusion + hot | 43.655 | — | 17.115 | RMSE40.072; changed output |
| FBCache0.12 / warmup2 | 16.718 | — | 9.241 | RMSE65.085; collapsed output |

Warm means the arithmetic mean of subsequent requests; individual values are
retained. No warm50-step Sol or FBCache run was made. Pure Flash+hot without
fusion was not measured at50 steps:37.19s belongs to the complete named profile.
QKV fusion installs42 blocks, executes4150 fused calls per50-step generation,
adds1,190,633,472 bytes (~1.109GiB), and closes its request-owned copies.
Its warm result41.158s versus native-hot41.066s shows no overall improvement.
Peak allocated memory is a maximum across phases; the additional fused copy
size must not be inferred by subtracting the two whole-request peak values.
Defaults stay off and the UI labels fusion as an experiment for profiling.

Existing `keep_models_hot` is the supported exact choice where VRAM permits;
it retains the owner's components between requests. Both hot and fused-hot
50-step images are byte-identical to native. Flash uses a different dense
kernel and has a small image delta; Sol changes visible pose/fur/background.
Neither approximate/specialized option is automatically enabled for the owner.

比較画像はGit外の非公開証跡に保管する。

All four originals and this contact sheet were inspected. RMSE is measured on
RGB pixels against the **same50-step** native image on a0–255 scale; it is not
a perceptual quality score. FBCache threshold0.12/warmup2 reused90 joint
residuals but collapsed the fox into an orange/noise blob. The API and MOSS UI
now report that concrete failure. Other thresholds and Spectrum have not been
calibrated here; no safe universal threshold is inferred.

## FlashAttention-2 versus Sol: matching the comparison

The37.193s Flash number is a subsequent50-step request;43.655s Sol is the first
request of its owner. Those two values do not establish Flash is faster.

| Matched recipe | FlashAttention-2 (s) | Sol (s) | Interpretation |
|---|---:|---:|---|
|12 steps, subsequent request, no residency/fusion |11.818 |11.252 |Sol is~4.8% faster in this single sample |
|50 steps, first request, fusion+hot |44.255 |43.655 |Close; one sample each cannot establish a ranking |
|50 steps, subsequent request, fusion+hot |37.193 |Not measured |A direct warm comparison remains open |

The repository's `flash` backend calls `flash_attn.flash_attn_func`, i.e.
FlashAttention-2. Its dense algorithm changes GPU work partitioning and memory
traffic without sparsification ([paper](https://arxiv.org/abs/2307.08691)).
[Sol](https://arxiv.org/html/2607.24027v1) routes blocks with online proxy scores
and thresholding and approximates unselected contributions. This integration
also preserves text KV blocks and recomputes exact text-query rows. Routing,
correction and exact rows have costs; on MOSS's relatively short image sequence,
those costs can limit the gain. MLP/projection, staging, decode and callbacks
are outside that attention-only saving. This is a source/mechanism-based
explanation, not a measured attribution proving one overhead caused a specific
timing difference. The longer-sequence synthetic kernel ratios above/below are
against native SDPA, not a direct FlashAttention-2 benchmark.

Sequence length, sparsity, threshold, hardware, exact-component coverage and
first/subsequent execution determine the outcome. Sol changes the image while
Flash remains dense semantics with backend rounding differences. No universal
speed ranking or default change follows from this small matrix.

## Supporting measurements and rejected hypotheses

The12-step screen has subsequent timings: native12.599s, events12.392s,
Flash11.818s, Sol11.252s, hot-native9.867s, forced dequantization18.587s,
FBCache12.915s, compile-request14.358s. Sol's same12-step RMSE is37.901;
the short schedule itself shows two foxes, so it is not a50-step quality proxy.
FBCache's apparently harmless12-step result did not predict its50-step failure.

The compile request returned valid pixel-identical eager output, but **all44
blocks report forward-fallback and zero compiled calls**. No physical Inductor
success or compile speedup is accepted by this run. Failure-path receipt detail
does not contain a retained compiler exception, so its precise compiler cause
is unresolved; source/CPU compilation tests are separate evidence. Shared
sparse+compile remains explicitly refused rather than claiming this composition.

Real first-block3072×3072 ConvRot microbenchmarks at4096 tokens: INT8 Q0.318ms,
reconstruct-per-call0.524ms, cached BF160.415ms. Cached BF16 was slower than
the existing INT8 operator and changed output; no inference BF16 cache was added.
Separate Q/K/V0.905ms versus concatenated0.626ms was bit-identical, motivating
the bounded fusion experiment; that component gain did not translate into an
end-to-end gain. No full decoded model copy was saved.

Synthetic BF16 head128/24-head Sol tests with64 exact prefix tokens pass at
4096 and12288 tokens. Kernel medians are1.489→0.981ms (1.52×) and
17.929→7.123ms (2.52×). Random-input errors and extra scratch allocation are
retained; these kernel ratios do not predict image quality or model speed.
The15 physical tests include six new shared-policy gates and nine existing
Sol gates. The initial two synthetic CLI failures were missing backend
PYTHONPATH before CUDA execution; both exact cases passed after that invocation
fix. Original failure logs are retained.

## Processing attribution

| Region (warm12-step event case) | Calls | Host seconds | Stream elapsed (ms) |
|---|---:|---:|---:|
| `generation.total` | 1 | 12.390 | — |
| `text.encode` | 2 | 0.155 | 155.527 |
| `transfer.stage.text_encoder` | 1 | 0.967 | 967.154 |
| `transfer.stage.transformer` | 1 | 0.358 | 357.737 |
| `denoise` | 1 | 9.380 | 9379.775 |
| `attention.full_kv` | 1044 | 0.206 | 2186.888 |
| `vae.decode` | 1 | 0.009 | 200.628 |
| `progress.callback` | 12 | 0.105 | — |

These are the warm12-step explicit-event case, not a50-step extrapolation.
Host spans are inclusive/asynchronous and overlap; do not add them. CUDA events
measure current-stream elapsed time including launch gaps/waits and dependencies,
not isolated kernel runtime. Normal instrumentation adds no CUDA synchronization.
Deferred event collection took about2.49ms on the warm request and had no event
warnings; native/events images are identical. Timing parity is bounded by these
samples and does not establish zero overhead for every composition.

The short-prompt Qwen encode was~0.9s initially/~0.15s warm and was not dominant.
The4096 cap truncates long prompts; it is not unconditional4096-token padding.
Missing optional Qwen convolution/GDN kernels were not installed just to chase
that small share. Residency/staging and the repeated DiT work remain useful
profiling targets; attention host-dispatch time alone is not device cost.

## Shared and individual ownership

| Component | Implementation | Reason and measured boundary |
|---|---|---|
| Policy, eligibility, lifecycle, failures, provenance | Shared `attention/sparse.py` | One JSON option and ContextVar policy; explicit semantic sites prevent accidental approximation of equal-shaped text/audio tensors |
| Sol threshold kernel and exact conditioning rows | Existing shared `attention/sol.py` | H3 and new image sites call one operator; no duplicated Sol numerical implementation |
| SLA-style top-k+tail | Shared optional comfy-kitchen adapter | CPU API/oracle coverage; installed package lacks this operator, so an unavailable gate is reported, not a fake threshold substitute |
| Learned VSA | Deferred per-checkpoint/architecture | Requires learned gates and video cube layout; a dense MOSS checkpoint cannot supply those semantics |
| Site token order and protected ranges | Individual declaration into shared policy | MOSS image-prefix/text-suffix differs from Iris/Flux text-prefix; cross/masks/codec/audio/reference paths keep their original contracts |
| Residual/hybrid U-Net sites | Existing declared spatial/joint sites | Shared policy follows the operator rather than inventing a topology-specific approximate kernel; no official-weight U-Net GPU claim here |
| ConvRot fused rows | Shared `models/common/qkv_fusion.py` | Existing comfy-kitchen INT8 kernel, source storage/version checks, nonpersistent copies; reusable where a layout adapter is verified |
| MOSS native joint block installation | Individual `generation_qkv.py` | Owns block selection, VRAM budget and reversible lifecycle; active adapters/Control/swap/compile/CPU stay original |
| GUI/API/metadata/queue replay | Existing shared generation surfaces | Defaults remain in param_defaults; actual use differs from requested use and is retained with the image |

The full [20-architecture census](../guides/SHARED_SPARSE_ATTENTION.md#architecturecomponent-census)
states supported structure, head/layout restrictions and reasons for exclusions.
New source sites cover MOSS, Iris, Flux2, Anima, Lens, Krea2, LTX video and shared
spatial phases where eligible. H3 retains its existing step/window/audio policy.
SD/SDXL/Ideogram/MiniT2I released head dimensions do not fit the installed Sol
head128 contract. Packed/causal/multimodal masked paths and audio remain exact.
Training, checkpoint formats and all production run185 settings are unchanged.

## Verification, lifecycle and production recovery

CPU shared/regression192 passed/7 skipped (six physical CUDA gates later
executed, one opt-in CPU Inductor gate unexecuted). Fusion/lifecycle81 passed.
Final quality-warning/schema/backend regression67 passed. Suites overlap; these
counts must not be added. Backend py_compile and real routes/BaseTrainer imports
passed with narrow CUDA initialization stubs and CUDA uninitialized afterward.
Frontend contracts65 passed; type-check0 diagnostics; isolated production build
exit0. Source review covered defaults, API/forms, metadata/queue replay, disabled
states, warnings and cancellation. Browser interaction was not run.

The real512×512 cancellation test cancels fused generation afterstep1:42 blocks,
83 fused calls, copies closed, ContextVar restored, attributes removed,
state_dict keys unchanged, all model components back on CPU. A subsequent
normal generation is pixel-identical to its pre-cancellation baseline.

The owner-authorized stop completed at the then-latest step33215; its
fresh checkpoint/optimizer/state and original YAML/API/sample parameters were
protected by SHA-256 before the batch. No backend restart or parallel training
job was started. After GPU children exited, one guarded start request resumed
the original main production weights and `Anima_Original_UNet6F16C6F_CNN256_step_033215_optimizer.pt`.

Read-only verification proves actual step33218, finite
loss0.165161893, **942 named optimizer entries restored,
0 fresh**. Params, sample config and YAML SHA remain unchanged.
No probe weights/settings, packing flags or sparse/fusion profile were adopted.
Production is running; no further stop/start is needed.

The existing dataset/concept-plan reconstruction emitted scheduler notices
3801424→3799808→3801424 at step33215. Final total is3801424. Those notices are
retained in the receipt: configured parameters are unchanged and the scheduler
keeps continuity at the resume point; this is not an exact remaining-curve
equivalence claim. API process_status.current_step remained0 while top-level
current_step advanced; acceptance uses actual step events plus the new worker
log and restored optimizer, not the stale nested field alone.

Configs/source/logs/original images remain in the ignored local evidence roots;
sanitized hashes/metrics and resized comparison ship here. Shared probe inventory
is refreshed. Unmerged worktree/source remain protected; cache/build deletion
requires a new measured proposal and owner authorization. No new probe data was
deleted under the earlier66GB cleanup approval.

Remaining separate acceptance: other architectures' official-weight GPU/quality,
browser operation, multi-prompt/text/layout quality, top-k with a compatible
installed kernel, real Inductor execution, and sparse with adapters/offload/
reference/U-Net compositions. These boundaries keep the implemented options
reviewable without presenting untested combinations as complete.
