# Shared sparse attention and MOSS performance plan

Status: research complete; implementation and physical acceptance pending. Extends
MOSS_IMAGE_GENERATION_PERFORMANCE_PLAN.md after timing commit 19af79fe3.

## Research and decision

Read the requested dskjal article and the original ComfyUI sparse node at
[e308cc7](https://github.com/Comfy-Org/ComfyUI/commit/e308cc73b466584b0c17be695e5de1a17438bb40),
the [Sol-Attn method](https://arxiv.org/html/2607.24027v1), and
[FastVideo VSA contract](https://github.com/hao-ai-lab/FastVideo/blob/main/docs/attention/vsa/index.md).
Sol uses block routing plus a pooled unselected-block correction. Top-k routing
with that correction is called SLA-style here, not the trained Z-Image SLA model.
VSA needs trained coarse gates and video cube layout: no substitute gates or
ordinary-MOSS VSA switch will be invented. Paper speed/quality does not establish
local performance or fine-tuning validity. Approximation is inference-only.

Existing core/attention/{sol,sol_reference,planned}.py and H3 plans already own
Sol. Reuse the official installed adapter, do not create another Sol kernel.
The installed comfy-kitchen does not expose sol_attn/top-k; integrate an optional
capability-checked adapter without upgrading the serving environment. Keep its
unavailable state explicit. Keep H3's existing method and sink semantics stable.

## Shared versus individual responsibilities

| Component/structure | Ownership | Reason and gate |
|---|---|---|
| Routing options, validation, scope lifetime, provenance, fallback | Shared core/attention | Request-local, independent of architecture and dense kernel selection; off by default |
| Sol threshold kernel and CPU oracle | Existing shared Sol adapter | One numerical implementation; exact conditioning KV and query-row restoration |
| SLA-style top-k kernel | Shared optional comfy-kitchen adapter | Different routing API, no alias to trained SLA and no silent Sol substitution |
| Spatial noncausal self-attention | Shared dispatch, individually explicit sites | QKV equality alone cannot identify self-attention; no accidental text/codec activation |
| Joint text/image streams | Shared dispatch, individual token-range declaration | Preserve text/conditioning KV and query rows; layouts differ by architecture |
| H3 video and audio prefix | Existing individual semantic plan + shared Sol | Existing layout/step/layer contract must not drift; audio remains exact |
| LTX video self-attention | Eligibility assessment then explicit shared site | Separate audio, cross, padding and stage semantics require proof before enabling |
| SD/SDXL spatial layers and residual/hybrid U-Net attention | Shared processor/site | Exact cross-attention; unsupported head dimensions stay dense, no padding to fake support |
| TE/decoder, causal/GQA, cross-attention, masked/packed/varlen, reference/regional KV, codec, tagger, audio | Exact existing paths | Semantics/quality or unsupported kernel assumptions; no global monkey-patch |
| VSA trained gates/chunked H3 QKV producer | Individual architecture work, deferred unless artifacts prove compatibility | Not a generic attention replacement and current installed kernel lacks API |
| Compilation, swap, adapters, cache | Shared guards + per-architecture tests | No training change, stale wrappers, changed weights or unreported dense fallback |

## Ordered implementation and acceptance

1. Commit this plan before edits. Add strict shared opt-in configuration and
   explicit supported call-site annotations; thread REST/OpenAPI/defaults/UI and
   metadata consistently. Document architecture/component eligibility from source.
2. CPU: oracle/sink/tail/block edges, dispatch/shape/layout, mask/causal/GQA/training
   refusal, option validation, scope cleanup/concurrency, real small-model paths,
   backend compile+real imports without CUDA; frontend contracts/type/build.
3. Prepare one bounded GPU batch before touching run185: save fresh production
   status/config/params/sample/current resume state, check other GPU users,
   register outputs/cache. Gracefully stop production via API and protect the
   resulting latest checkpoint/optimizer. Do not reuse historical step11148.
4. Physical GPU: shared kernel exact/sparse/unsupported gates; realistic token
   lengths incl MOSS ~4K versus longer shapes; same-owner cold/warm timing,
   phase wall/events overhead, dense kernels, Sol/optional top-k, cache and
   residency/compile if compatible. Save outputs/errors/provenance. Bound each
   case and avoid redundant full-weight saves. Approximation quality is measured
   separately from exact-path numerical checks and speed. Do not enlarge into
   full acceptance of all official architecture checkpoints.
5. Based on evidence implement useful optimizations as opt-in, preserve defaults.
   Resume run185 exactly once from its fresh latest production state and original
   settings. Verify named optimizer restoration without fresh states and at least
   two finite actual training updates. No unrelated backend restart.
6. Write final specification and measured audit/receipts: shared/individual reasons,
   actual eligible/blocked components, failed/skipped cases, performance/quality
   limits, resume proof. Refresh inventory and commit. No unmeasured speed claim.

## Measured refinement during the authorized GPU window

Physical shared gates15 passed. The first timing exposed a diagnostic localhost
IPv6 retry:2.005s per GET versus0.0014s on127.0.0.1; preserve that finding and
repair only native/event baselines after changing the probe guard. It changes
no model math and must not be advertised as a model speedup.

Real SFT block0 at4096tokens: separate ConvRot QKV0.905ms, concatenated QKV0.626ms,
bit-identical output. Cached BF16 matmul0.415ms is slower than the existing INT8
projection0.318ms; do not add a BF16 inference cache. Implement opt-in QKV fusion
using the existing comfy-kitchen INT8 kernel: shared common fusion module,
individual MOSS block/layout/cleanup wiring, disabled by default. Protect training,
active adapters/Control, block swap and compilation until their separate gates.
Request-owned fused copies must not enter state_dict or survive cleanup; validate
source versions and log applied blocks/calls/extra bytes. Add schema-owned bool,
REST JSON contract, UI/metadata roundtrip, CPU numerical/lifetime checks, then
50-step generation parity and timings. Keep all prior benchmark failures/receipts.

## Outcome (2026-10-23)

Implementation and bounded GPU acceptance are complete in the
[maintained specification](SHARED_SPARSE_ATTENTION.md) and
[measured audit](../audits/MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md).
Existing threshold Sol is shared; optional top-k is implemented but unavailable
in the installed kernel package; learned VSA remains deferred for the stated
checkpoint/gating reasons. The20-architecture census is the current ownership
map rather than a second architecture-specific Sol plan. Native residency is
pixel-identical; fusion shows no overall gain; FBCache's tested recipe fails
quality. Original run185 resumed33215→33218 with942 optimizer entries/0fresh.
No serving defaults changed and no deployment into main is implied.
