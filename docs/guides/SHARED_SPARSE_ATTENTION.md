# Shared inference sparse attention

Implementation follows [the committed plan](SHARED_SPARSE_ATTENTION_PLAN.md).
CPU/source gates,15 physical tests and official MOSS SFT profiling are complete.
See the [measured audit](../audits/MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md).
Other architectures retain their own official-weight/quality gates. Dense
defaults and training are unchanged.

## Contract and ownership

`sparse_attention` is an optional JSON string on image/video generation and
diffusion-upscale requests. Empty disables it. The frontend Settings JSON editor
seeds new queue items; a queue item's explicit value wins over later global
changes. Replay restores the saved policy. PNG/DB/gallery retain the request and
`sparse_attention_actual` (executed counts, exact rows, dense reasons, failure).
No use is claimed merely because a user requested it. Unsupported combinations
stay on their original dense/architecture path; a fully unapplied policy warns.
The HTTP contract is in openapi.yaml and defaults are in param_defaults.py.

Example: `{"method":"sol","tau":0.5,"min_tokens":4096,"failure_policy":"error"}`.
Options: method off/sol/sla_topk; finite tau >=0; topk_ratio in (0,1]; min_tokens
integer >=64; dense_layers nonnegative indices; failure_policy fallback/error.
Only a kernel failure invokes failure_policy. Ineligible sites stay exact under
either policy. Default min_tokens is12288 because routing has a fixed cost;
lowering it is an explicit experiment, not a guaranteed MOSS speed improvement.
Unknown layer indices remain dense when dense_layers is nonempty. There is no
generic denoising warm-up scheduler in v1; H3 retains its existing step policy.

Shared sparse inference requires equal BSHD/BHSD QKV, BF16 CUDA, head dimension
128, no mask/causal/dropout/GQA/appended KV, and no autograd/training. A site must
declare spatial or joint semantics; equal shapes alone are insufficient. Joint
sites declare the exact conditioning token range. Every intersecting64-token KV
block is retained, and those query rows are recomputed with the selected dense
backend. This is dense semantics, with normal backend/shape rounding limits.
No undocumented FP32/FP16 cast or head padding expands the kernel contract.

| Responsibility | Shared/individual | Maintenance reason |
|---|---|---|
| Options, eligibility, request lifetime, counts/failure | Shared attention/sparse.py | One policy for all explicit sites; ContextVars isolate callers |
| Threshold Sol numerical operator | Existing shared attention/sol.py | H3 and new sites use run_sol_kernel; no second Sol implementation |
| Top-k with pooled tail | Shared optional comfy-kitchen adapter | Explicit topk_ratio and tail=True; never substitutes threshold Sol or trained SLA |
| CPU numerical oracle | Shared sol_reference.py | Threshold/top-k routing, tail, sinks and boundary reference; not production GPU compute |
| Token range and protected component identity | Individual call site | Architecture knows its token order and semantic ownership |
| LTX stock video processor | Shared instance_sites adapter | Per-instance cloned namespace redirects video attn1 only, preserving projection/RoPE/gates and restoring processor |
| Flux fused single-stream prefix | Shared instance_sites metadata hook | Root encoder length supplies prefix, ContextVar restored on exception; no guess from QKV shape |
| H3 sparse plan, prefix and warm-up | Existing individual H3 plan + shared Sol kernel | Its rotary/layout/audio policy stays authoritative; select attention_method=h3_sol_attn there |
| Learned VSA | Deferred individual architecture/checkpoint work | Requires trained gates, cube permutation and a compatible compiled operator |

The installed official sol-attn adapter is pinned by requirements-attention-
experimental.txt. Current installed comfy-kitchen lacks sol_attn/topk_ratio, so
sla_topk is an implemented optional adapter with an explicit unavailable gate,
not a locally accepted acceleration. No serving package was upgraded. The
CPU materialized oracle is never substituted for an unavailable GPU kernel.

## Architecture/component census

These are source eligibility boundaries, not official-checkpoint quality claims.
All new approximate paths remain experimental until their own quality gates.

| Architecture | Shared/individual implementation and eligible structure | Exact or blocked component and reason |
|---|---|---|
| SD1.5 | Shared spatial UnifiedAttnProcessor declaration | Released40/80/160 head widths incompatible; cross/TE/VAE exact |
| SDXL | Same shared spatial processor | Released64 head width incompatible; cross/TE/VAE exact |
| Z-Image | Existing exact/structural SLA remains individual | Packed key masks/text refinement lack shared safe token declaration; no structural SLA alias |
| Flux2 | Shared conduit dual joint; shared root prefix for fused single joint | Diffusers implementation, style/NAG alternate processors, masks and reference KV stay original |
| Anima | Individual explicit self flag -> shared spatial conduit; native residual U-Net attention inherits it | Cross and LLM adapter unannotated/exact; style and unsupported dimensions stay exact |
| Lens | Individual image-first/text-suffix declaration -> shared joint conduit | Masks, reference/style paths, TE/VAE exact |
| Krea2 | Individual operator_grid text-prefix declaration -> shared joint conduit | Text fusion unannotated; unequal Q/KV heads and masks stay exact |
| Qwen-Image2.1 | Existing individual prefix/cache/segment attention | Segment isolation masks, cached prefix decode and reference KV are not generic equal-QKV self attention |
| Ideogram4 | Existing dense conduit | Released head width256 unsupported by installed Sol API; no split-head approximation |
| MiniT2I | Existing dense conduit | Head widths64 or52/56 unsupported; padding cannot fake128 semantics |
| SenseNova U1.5 | Existing individual MoT/packed attention | Caption decoder/causal and multimodal segment masks protected |
| SenseNova SDXL Chimera | Existing individual text decoder + shared SDXL exact path | Codec/caption and64-wide SDXL attention protected |
| Ming-Image0.1 | Existing individual joint/segment attention | Ordered RGBA layer/reference masks and caption bridge protected until explicit safe range contract |
| Iris-3B | Individual actual text-prefix declaration -> shared joint; shared installed namespace remains reversible | Text-only SelfAttention/decoder, style, GQA, masks, query slices stay exact |
| MOSS-Image | Individual actual image-prefix/text-suffix declaration -> shared joint; caption refiner unannotated | External Qwen, VAE, style/region/reference contexts, masked/chunked calls exact |
| LTX-2.3 | Individual video-attn1 selection -> shared instance processor | Audio self, text/audio/video cross, connectors, codec, perturbed/custom/distributed processors exact |
| MiniMax-H3 | Existing individual window/Sol plans; numerical Sol adapter shared | Prefix (including audio) exact; new shared JSON does not replace H3 method knobs |
| ACE-Step1.5 | Existing individual audio path | Audio detail/temporal quality not accepted for this visual approximation |
| MiniMax Music3 | Existing individual causal RVQ/decoder | Causal/planning/audio protected; no visual sparse declaration |
| YuE2 | Existing individual planner/audio path | Causal ABC planner and audio protected |

Shared block_ops SpatialOperator also declares its image phase attention.
Only equal complete unmasked phase QKV can qualify. Prefix queries and image
queries with appended caption KV have unequal shapes and remain exact. Local
CNN operations are unaffected. A reconstructed/residual/hybrid U-Net can inherit
these same sites; a topology change does not itself authorize approximation.

Adapters keep their usual algebra and cleanup; active style/reference/regional
paths are protected. Existing FBCache/Spectrum are separate approximations and
must be evaluated independently before composition. Shared sparse with
use_torch_compile is refused until a separate capture gate; compiler tracing
does not capture request ContextVars. Dense compiled blocks retain their path.
Offload does not own sparse persistent tensors; request temporary buffers stay
kernel-owned. No training backward or checkpoint format is added.

## Verification and profiling

CPU acceptance before GPU:192 passed,7 skipped (six physical CUDA gates and one
opt-in physical CPU Inductor case). Shared lifecycle/numerical/API and existing
H3/Sol/Iris/Anima/MOSS regression are included. py_compile and actual routes/
BaseTrainer imports passed with narrow CUDA stubs and an assertion that CUDA
stayed uninitialized. Frontend contracts65, type-check and isolated build pass;
browser acceptance has not been run. A pre-existing Iris float64 autocast
mismatch reproduced on unchanged main; the shared conduit now preserves
float64 like SDPA, and that test passes. Earlier narrow timing audit's two
codec-training fixture failures remain historical, not reclassified as passes.

tools/probe_moss_image_performance.py uses the real MOSS production mixin and
one loaded owner per case. It saves separate cold/repeated-run receipts, phase
timings, actual attention, images, load/save time and CUDA peaks. The optional
event case synchronizes only after generation; normal host timing adds no CUDA
synchronization. attention.full_kv is inclusive (nested in DiT/denoise), not an
additive partition. First/rest timings separate first-call costs. Dequant case
forces each isolated owner's ConvRot modules onto the existing reconstruction+
F.linear path; it is not predecoded BF16 caching. No production flags change.

The [physical audit and sanitized receipt](../audits/MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md)
record the single GPU window, image comparisons and original run185 recovery.
Sol executed on official MOSS; it changes the image and stays opt-in. Installed
SLA top-k is unavailable. The compile request fell back on all44 blocks with
zero compiled calls; this is not physical Inductor acceptance. Historical
~260-second MOSS probes included diagnostic HTTP waits and are corrected there.

## Request-owned ConvRot QKV fusion

The measured refinement is moss_image_options.fuse_qkv (default false in the
single source of defaults). common/qkv_fusion.py concatenates compatible frozen
ConvRot Q/K/V rows and calls the existing comfy-kitchen INT8 operator once. It
adds no CUDA kernel and does not reuse the training backward cache: that cache
retains a fused INT8 forward and serves a different gradient contract. Cached
BF16 inference was measured slower and is not implemented.

MOSS generation_qkv.py owns eligible native joint block selection and cleanup;
the vendor block keeps its original projection order when fusion is absent.
Copies are outside module traversal/state_dict, restricted to their request
ContextVar, checked against source storage/version identity, and released before
transformer parking, including cancellation. The report records actual blocks,
calls, extra bytes, skips and closed state. Plain BF16 inference ConvRot nodes
with matching input/group layout qualify. Active adapters/Control, block swap,
compile, hooks/overrides and CPU keep the original path. A separate VRAM headroom
gate covers the added copies. Other architectures either already own fused QKV
or need their own verified projection/layout wiring; they can reuse this common
builder without duplicating the quantized operator. No training/checkpoint path
or default changes.

CPU refinement:81 cases passed (including33 shared sparse, QKV numerical/state/
request isolation, timing and MOSS generation); the MOSS UI harness separately
checks checkbox true/false plus metadata/Form roundtrip. Frontend contracts65,
types and isolated build pass. Final50-step fusion installed42 blocks/4150
fused calls and produced byte-identical PNGs; warm41.158s versus native-hot
41.066s shows no overall gain, with~1.109GiB extra copies. It remains default-off
and labeled experimental. The real cancellation test proves copy/scope cleanup
and pixel-identical subsequent normal generation. These are MOSS SFT gates,
not acceptance for other projection layouts.

## Flash and Sol comparison boundary (2026-10-24)

The [matched timing comparison](../audits/MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md#flashattention-2-versus-sol-matching-the-comparison)
does not establish that FlashAttention-2 is generally faster. Subsequent12-step
Flash11.818s versus Sol11.252s slightly favors Sol;50-step warm Sol is unmeasured.
Do not compare warm Flash37.193s with first-request Sol43.655s. Dense kernel
efficiency, sparse routing/correction/exact rows and non-attention work explain
why kernel-level sparsity does not imply a fixed end-to-end speedup.
