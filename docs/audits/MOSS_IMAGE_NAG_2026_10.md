# MOSS attention-output NAG — 2026-10-17

NAG is wired into public generation and scheduled/on-demand training previews.
CPU integration and tiny CUDA composition are accepted; broader official-weight
quality remains pending.
No checkpoint parameters, endpoint fields or API defaults were added. The six
existing NAG controls are enabled in the shared capability tables.

## Method and implementability

The [official NAG repository](https://github.com/ChenDarYen/Normalized-Attention-Guidance)
describes extrapolation in attention-output space followed by a norm cap and
blend. This port reuses `core.inference.nag_dit.nag_guidance`, following the
repository's existing DiT convention: L2 norms over flattened heads/features.
No new local guidance formula or headline quality/speed claim is introduced.
This is a local architecture extension, not an upstream MOSS released feature.

Viable with caveats for inference and previews on a single GPU: each active
positive/SLG model call carries two joint streams and refines both captions.
There is extra compute and activation memory; no speed or quality gain is
assumed. NAG does not alter training steps, optimizer algebra or frozen weights.
It composes with existing LoRA, Control, U-Net and transfer execution. Tiny CUDA
composition is verified; broader official-weight quality still needs acceptance.

## Numerical and execution contract

Each original batch item remains an independent native forward. Positive and
NAG-negative captions are unpadded and refined separately. Their refined texts
are padded only for the paired joint stream; a boolean key mask excludes every
padded caption position at every joint block. Caption refinement receives only
its true valid tokens.

MOSS puts the true text length into image RoPE coordinates. Each paired row
therefore retains its own image and text rotary positions; using the maximum
caption length for both image rows would change the attention problem. Tests
compare to independent, unpadded SDPA queries and corrupt padding values.

The shared NAG calculation combines image attention before the output
projection. The guided image result is written into both streams; each text
stream retains its own output. Parent-token IO captures the paired native image
packet and carries both head rows through readout, then only the positive row is
returned. Native/parent/hybrid grids retain current geometry. Parent prefix
copies expand valid-caption lengths with the same lattice factors as the shared
runtime. Context is passed explicitly; no global NAG hook/state is installed.

Runtime applies NAG to the conditional prediction and positive SLG prediction,
using the same selected skip layers in both NAG streams. The CFG-null forward is
unchanged. Dynamic CFG and final-velocity clipping compose in their existing
order. Disabled NAG, scale1 and alpha0 skip extra text encoding and paired model
execution and preserve the native path exactly.

`nag_negative_prompt` falls back to `negative_prompt`, including an empty
caption. Cutoff uses noise/signal sigma: dividing native flow state by
(1-sigma_flow) gives noise scale sigma_flow/(1-sigma_flow). A public cutoff c
therefore maps to native flow c/(1+c). Existing default3 maps to0.75; zero keeps
NAG active throughout. Predictor/corrector stages use their actual native sigma.
The UI and OpenAPI document this coordinate contract without changing defaults.

Receipts retain `sampling.nag.options`, `native_sigma_end`, paired model-call
count and `nag_active` in each guidance-trace row. A paired call counts once in
model evaluations and once in paired evaluations; it contains two attention
streams. No-op image editing reports zero paired evaluations.

Masks go through the shared attention conduit. A kernel that cannot implement
the mask follows the existing inference fallback policy, with observed backend
reporting; Flash/Sage/TQ NAG execution is not claimed before GPU acceptance.

## Verification and remaining gates

| Scope | Result | Evidence |
| --- | --- | --- |
| CPU MOSS/shared U-Net/adapter/API/sample regression | 1,610 passed, 71 skipped, six subtests; 307.25 seconds | CPU receipt（非公開証跡） |
| Final NAG suite with all six production topology profiles | 63 passed, two CUDA skips; 24.08 seconds | Same receipt |
| Shared sample-default/progress plumbing | 64 passed; 1.56 seconds | Same receipt; included in the wider regression |
| Actual tiny CUDA NAG attention/model/stage/production | 43 passed | CUDA receipt（非公開証跡） |
| Actual CUDA mutable Full preview/save/resume | Two passed | Preview receipt（非公開証跡） |
| Default native Euler upstream CUDA parity | Six bitwise matches | Parity receipt（非公開証跡） |
| Frontend contracts/helpers | 19 passed; eleven syntax transpiles | Owner semantic typecheck/build pending |

The final NAG suite covers four public generation route/PNG receipt cases,
four public training create/edit/YAML/sample-config roundtrips, strict raw and
direct-YAML refusals before component loading, independent unpadded attention
oracles, positive/negative padding corruption and CFG-null/SLG routing. All four
resident/streamed operations run with LoRA, Control and detailed CFG/threshold
settings on native, gated, packed, parent, hybrid and parent-hybrid bases.
Real LoRA/Full training saves NAG preview metadata; preview success, cancellation
and retry restore modes, devices and RNG. Final production-profile expansion
postdates the wider suite and is covered by the final NAG matrix. Counts overlap.

Compilation and real API/trainer/NAG/probe imports passed with CUDA initialization
stubbed and asserted absent. Main remains at `2b8ed01d`; its committed shared
U-Net changes were already merged. Shared sample-plumbing checks now count the
MOSS Control dispatch and recognize intact SampleContext delegation, including
Ideogram4's current supported progress contract. No Ideogram4 runtime changed.

Frontend static review covered all four existing NAG form transports, training
capability gates and preset/edit persistence, scheduled/on-demand paths and
cancellation/error behavior. The MOSS UI and OpenAPI explain the cutoff
coordinate. Defaults remain in `param_defaults.py`.

The first CUDA probe refused to start while the owner was busy. After the owner
returned idle, actual CUDA passed 43 attention/model/stage/production cases and
two native/parent-hybrid mutable Full preview/save/resume cases. Both probes
checked owner idle before/after. No CUDA result is inferred from CPU passes or
prior CFG-only probes. No server or owner task was mutated.

Evidence: CUDA attention/production（非公開証跡）,
CUDA mutable previews（非公開証跡）,
native CUDA bitwise parity（非公開証跡）.
Six default native Euler CFG/SLG cases remain bitwise equal to the upstream
pipeline on CUDA after the NAG changes.
`tools/probe_moss_image_gpu.py` accepts all six NAG CLI settings for official
weights. Official packed SFT/Qwen BF16 execution also completed: 512px, ten native
Euler/uniform steps, CFG3, NAG scale3/alpha0.25/tau3.5 with cutoff0, Flash
requested and 32 joint blocks streamed. All ten positive calls were paired;
CFG null was native (20 total model calls). Generation took 66.016 seconds;
peak allocated was 9,922,090,496 bytes. Observed backends were Flash for unmasked
attention and native for masked paired joint attention, following the declared
fallback. Owner was idle before/after.
Official receipt（非公開証跡）.

The output was visually inspected: a detailed red fox in snow and trees is
present. This single bounded example establishes execution, finite decoding,
backend reporting and memory use. It does not measure negative-prompt semantic
suppression, quality superiority, convergence or general image quality.

Remaining: broader attention-backend/dtype acceptance and official image-quality
assessment, owner UI/build/typecheck. Reference conditioning and
other broader MOSS integration work remain separate open requirements.
