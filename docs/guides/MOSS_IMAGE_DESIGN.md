# MOSS-Image integration status

Updated 2026-10-17. This is an implementation table, not a completion claim.
Pinned sources and the full intended scope are in
[MOSS_IMAGE_IMPLEMENTATION_PLAN.md](MOSS_IMAGE_IMPLEMENTATION_PLAN.md).

| Surface | Implemented / verified | Remaining work |
|---|---|---|
| Source and licenses | Pinned code and both weight LICENSE files inspected as Apache-2.0; dedicated branch, retained artifact provenance/licenses | Track later upstream changes explicitly |
| Native DiT / schedule | Strict native loader,42 joint blocks, SiTU, exact nearest-grid Euler and centered FP32 RoPE | Broader numerical/quality comparisons |
| INT8 ConvRot / acquisition | Base/SFT each262 eligible Linears, verified sharded readback/strict CPU load; shared packed Qwen, tokenizer and VAE complete; source staging removed | Broader quantization quality comparison without retaining complete originals |
| Conditioning | Real Qwen3.5 unpadded thinking-template encoding, shared FLUX.2 BN/outer-pack codec, local-only assembly | Prompt cache and optional TE training integration |
| Generation | Production ModelLoader/manager, txt2img/img2img/inpaint/outpaint; native CFG/negative skip/positive SLG, ordinary LoRA, seed/batch, previews/cancel, phase CPU offload and VAE tiling | Additional shared samplers, Control/reference, caches, attention/memory/topology features |
| API / metadata | Schema-owned native defaults/overlay; all four multipart endpoints and OpenAPI; PNG effective settings/provenance and gallery replay | Live branch REST/UI acceptance; shared feature expansion |
| Training / options | Staged shared LoRA/Full trainer, image dataset update/save, four encoding modes and optimizer continuation pass CPU tests; official Base GPU LoRA adapter proof; public methods remain refused | Native samples, broader stochastic-resume acceptance, ReLoRA/Control, per-field census, auxiliaries/memory/topology and public API/UI acceptance |
| Frontend | Four panels, native controls with validation, schema defaults, transport/queue/replay and model-switch static review | Owner build/type-check and interactive acceptance |

## Production generation wiring

**73 CPU Python tests and11 Node cases pass**, including real model/pipeline/API
imports with CUDA uninitialized. The tests exercise the actual production manager
on tiny real MOSS/Qwen/FLUX.2 classes, all four image dispatch paths, deterministic
batch seeds, preserved mask pixels and outpaint placement, cancellation/offload,
current-request tiling before source encoding, saved PNG metadata, served schema,
Form/OpenAPI defaults and the temporary training refusal. Node cases execute
transpiled native-control callbacks with served defaults; panel/queue/transport
and gallery paths also receive static review. This is not an owner build or
semantic frontend type-check.

The native options are `max_sequence_length`, `shift`, `uncond_skip_layers`,
`slg_layers`, `slg_scale`, `slg_start` and `slg_stop`, carried together as
`moss_image_options`. Unknown fields, nonfinite values, duplicate/out-of-depth
blocks and invalid windows are refused. Structured layout prompts pass through
as text without JSON reinterpretation. Nondefault MOSS options on another
architecture are refused. Unsupported shared features remain declared pending,
rather than implied by this native path.

The official-weight GPU probes and their precise scope are recorded in
[GPU generation acceptance](../audits/MOSS_IMAGE_GPU_GENERATION_2026_10.md).
The server is never restarted or loaded by the standalone probes. Main's
uncommitted Anima/U-Net development remains separate; topology is still a later
MOSS integration task.

## Adapter / full-checkpoint foundation

[Adapter audit](../audits/MOSS_IMAGE_ADAPTER_FOUNDATION_2026_10.md) records91
passing Python cases, generation strength/ranges/block weights/cancel restoration,
native and packed adapter updates, single/sharded Full checkpoints and the bounded
actual Base GPU gradient proof. MOSS reuses the existing shared mixed-activation
LoRA branch; no alternate adapter algebra is introduced. This opens ordinary
adapter generation, while the public training API remains gated until shared
spine integration. Full packed-base training requires the existing explicit
`full_finetune_dequantize_int8_base` option; it never attempts to train INT8 codes.

## Staged shared training handler

The registry now has18 handlers, including staged MOSS. Its public training
methods remain closed in `TRAINING_UNSUPPORTED` and the request validator;
CPU acceptance tests explicitly open only their local test instance.
`moss_image_ops.train_step` uses FP32 flow mixing, target `noise-clean`, native
model time `1000*sigma`, shared MNT noise, reconstruction-loss mixing and per-item
concept diagnostics. Independent formulas and parameter gradients match within
FP32 tolerance1e-6. Conditioner/codec seams match the existing shared helpers.

**121 Python cases plus54 training-capability/CFG-null cases pass**, with real
imports, compilation and CPU CUDA-uninitialized assertions. The native suite
also includes11 Node cases.

The actual shared Full/LoRA trainers update and save from a two-image, unequal
caption-length dataset with valid padded masks under four encoding combinations:
GPU on-the-fly, swap, pre-encoded caches and CPU text prefetch. Both restore a
step1 checkpoint's optimizer moments and continue to step2, retaining scheduler
and applied-update counts. The opt-in runtime payload now also preserves RNG,
pending gradients and the latent swap buffer/refill cursor. Mid-epoch CPU
ordinary and MNT2/GAS4 traces have exact latent/noise/timestep equality with the
uninterrupted run; model weights and optimizer moments agree within1e-6.
CUDA restoration, epoch transitions and additional optimizer/cache/augmentation
settings remain separate acceptance work. The actual official-weight512px GPU
LoRA trainer also completes two dataset updates with an unchanged frozen DiT
hash. See [training acceptance](../audits/MOSS_IMAGE_TRAINING_ACCEPTANCE_2026_10.md).
The broad pre-existing velocity-declaration AST suite is not green for unrelated
YuE2 native-loop imports (and, when that parser is adapted diagnostically,
Chimera indirect target helpers). Those production modules and the test are left
unchanged. The MOSS declaration is independently checked against its native
target construction, and x0 recovery reads the handler sign through the common
`predict_x0` helper.

Scheduled training samples, non-native attention, block swap and concept ordering
are still refused or staged. The existing common samplers, crop/REPA, guidance,
VAE swaps and topology features must be wired/evaluated individually before the
public methods open; the handler registration alone does not enable them.

## Foundation verification

`backend/tests/moss_image_native_test.py`: **28 passed**. Python compilation and
real `core.models.moss_image.model`, `conversion` and `api.routes` imports pass;
the CPU harness asserts CUDA remains uninitialized. The loaded native state is
byte-equal; FP32 CPU forward reload and per-sample/batched comparisons use
absolute tolerance1e-6 due to CPU GEMM layout/batch rounding. Masked-token
mutations within an unchanged batch have exact output equality.

The packed tiny fixture quantizes actual native layers, verifies reconstruction
rel-L2 below0.02 and whole-model output rel-L2 below0.04, propagates nonzero finite
input gradients and retains packed codes. These bounds describe a tiny random
fixture, not official-weight image quality. Quantization rejects any eligible
layer with reconstruction rel-L2 over0.05; official acceptance remains separate.

The vendored source changes one activation cast: packed Linear compute dtype
must replace INT8 storage dtype in `_Block.forward`. Original source provenance
and the modification are recorded in `vendor/SOURCE.md`. The shared common
ConvRot implementation is reused; no alternate adapter algebra is introduced.


## Shared conditioning boundary

`conditioning.py` reuses the common VAE normalization implementation and packs
32 raw channels into128 model channels in channel-outer 2x2 order. Decode applies
the exact inverse. FP32/BF16 tests compare packed statistics/order against the
upstream formula, including finite nonzero raw-latent gradients. `encode_prompts`
retains thinking-enabled chat formatting, sequence truncation, one unpadded
Qwen forward per prompt and the true-length mask. A reference comparison uses
the upstream pipeline method; an optional differentiable path retains embedding
gradients for future TE training rather than baking in upstream no_grad.

Foundation plus conditioning: **35 CPU tests passed**, with compilation, actual
production imports and an uninitialized CUDA assertion. This does not accept
actual Qwen weights, training ownership or a production UI path yet.
## Generation runtime foundation

`runtime.sample_latents` implements the official FP32-noise/FP32-CFG/Euler path,
negative-branch block skipping and additional positive SLG with its timestep
window. Six tiny actual-model recipes match upstream latent outputs exactly:
CFG on/off, SLG off/on, CFG1/SLG1 identity and a bounded skip window. Source
initialization uses the selected flow sigma and the original noise. Strength0
and a black mask return source exactly; per-step masked source restoration also
preserves keep-region previews. Shared cancellation unwinds before the next
prediction. Nonfinite predictions and malformed dimensions/guidance are refused.

Native/conditioning/runtime suites: **50 CPU cases pass**, with compilation,
real imports and no initialized CUDA context. This is a callable runtime
foundation; API/backend/UI registration remains pending. No official-weight
image generation or additional sampler support is inferred from these tests.


A real tiny `AutoencoderKLFlux2` (four down/up stages,8x ratio,2 raw channels)
also passes encode-mode, seeded posterior sampling, packed 8-channel geometry,
32x48 RGB decode and nonzero finite decoder-to-latent gradients. This exercises
the actual codec class, independently of the BatchNorm formula fixture, while
remaining distinct from official VAE-weight quality acceptance.
## Qwen3.5 packed conditioner

The shared TE loader constructs real Qwen3.5 empty parameters with initialized
nonpersistent CPU buffers and reuses the strict DiT shard/marker reader. Eligible
language Linears use ConvRot; embeddings, Vision, and recurrent time/gate
projections `in_proj_a/b` stay floating. The actual small two-layer Qwen fixture
contains GDN and full attention. Native state tensors restore exactly; its
FP32 CPU output comparison allows absolute3e-6 (observed maximum1.32e-6).
Packed output rel-L2 is below0.03 for this random fixture, input-embedding
gradients remain finite/nonzero, and BF16 loads retain FP32 quantization scales.
Official TE weights and prompt quality still require acceptance.

At the Qwen-converter phase: **54 CPU cases passed**, compilation/real imports included,
CUDA uninitialized. Conversion now supports `--component text_encoder` into a
shared local directory. Downloads validate Range offset/total and resume staged
bytes after a read timeout. An exclusive artifact lock refuses a second writer
and is removed on normal completion or exceptions; stale locks require diagnosis.
The original Base converter exited after a network timeout; its process handles
were confirmed absent before attempting continuation. SFT completed all three
converted shards with readback/SHA receipts and no source staging remaining.


## Local component assembly

`loader.load_components` resolves variant-local or sibling-shared TE/tokenizer/VAE
with explicit overrides and local-only loading. It validates TE/DiT hidden width
and the codec packed channel count/8x geometry. The actual small-class fixture
saves and reloads MOSS, Qwen3.5, a real tokenizer and FLUX.2 VAE, encodes positive
and negative prompts and produces finite32x48 RGB with step previews. Shared
asset acquisition tests cover both Git blob and LFS SHA verification, idempotent
reuse and corrupt-file refusal without replacing existing bytes.

**57 CPU tests pass** with compilation/real imports/CUDA-uninitialized checks.
Official Base/SFT packed artifacts also pass strict CPU load; their bounded
[deployment receipt](../audits/MOSS_IMAGE_CONVROT_DEPLOYMENT_2026_10.md) distinguishes
this from pipeline quality or GPU acceptance. Generation/training/API/UI
registration remains pending rather than being implied by the factory.