# Iris-3B integration

Current acceptance overview (2026-10-23). Later audit sections supersede earlier
phase-specific pending/refusal notes. CPU receipts cover their stated fixtures
and combinations; official-weight GPU receipts are separate bounded runs.
The plan is [IRIS_3B_IMPLEMENTATION_PLAN.md](IRIS_3B_IMPLEMENTATION_PLAN.md).
The [2026-10-14 main integration re-audit](../audits/IRIS_3B_MAIN_INTEGRATION_REAUDIT_2026_10.md)
records the repaired test contracts, shared guidance migration and current merge acceptance.

| Surface | Current implementation / acceptance | Authoritative receipt |
|---|---|---|
| 2026-10-23 main / MOSS integration | Merged into main; shared inputs, concept packing and native channel-basis contracts preserved; independent ports and Control dispatch retained; 867 CPU tests, 568 frontend contracts, type-check and isolated build pass | [Unified feature table and bounded GPU acceptance](../audits/IRIS_MOSS_MAIN_INTEGRATION_2026_10_22.md); historical owner build/type-check pending notes are superseded, browser acceptance remains open |
| Merged-main GPU acceptance | Official ConvRot 1024px/100-step generation; BF16 Full and packed LoRA update/save/latest step3 with exact639/618 optimizer restoration; tiny FP32/BF16 residual/hybrid CUDA checks | [Fixed eight-case receipt and limits](../audits/IRIS_MOSS_MAIN_INTEGRATION_2026_10_22.md); broader official-weight compositions and browser/quality remain open |
| Basic generation | Native RGB and INT8 ConvRot, explicit sampler/CFG, image operations | [Official-weight GPU generation](../audits/IRIS_3B_GPU_GENERATION_2026_10.md) |
| Basic training | Full and LoRA shared-trainer paths with bounded official-weight runs | [Full GPU](../audits/IRIS_3B_GPU_FULL_2026_10.md), [LoRA GPU](../audits/IRIS_3B_GPU_LORA_2026_10.md) |
| Reference Full | Qwen image prefixes and optional dense Vision/decoder updates; Vision-only and mixed workers retain learned Vision and ve metrics | [Public Full CPU](../audits/IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md), [dense worker CPU](../audits/IRIS_3B_DENSE_VISION_RESUME_WORKER_CPU_AUDIT_2026_10.md), [Vision-only worker CPU](../audits/IRIS_3B_VISION_ONLY_PUBLIC_WORKER_CPU_AUDIT_2026_10.md) |
| BF16 reference Full | Vision-only, Vision+decoder and mixed DiT+Vision+decoder; autocast off/on, exact CPU optimizer/EMA/latest continuation and learned-bundle generation | [BF16 reference CPU](../audits/IRIS_3B_BF16_REFERENCE_CPU_AUDIT_2026_10.md) |
| Reference LoRA | Frozen Vision; transformer, decoder or mixed adapter updates | [Public LoRA CPU](../audits/IRIS_3B_PUBLIC_REFERENCE_LORA_CPU_AUDIT_2026_10.md) |
| Reference ReLoRA | Floating bases, frozen Vision; complete merged/EMA conditioner companions | [Public ReLoRA CPU](../audits/IRIS_3B_PUBLIC_REFERENCE_RELORA_CPU_AUDIT_2026_10.md) |
| Reference Control | Standard/LLLite, frozen Vision/RGB base, optional dense decoder; complete v4 continuation | [Public Control CPU](../audits/IRIS_3B_PUBLIC_REFERENCE_CONTROL_CPU_AUDIT_2026_10.md) |
| Reference gradient routing | Batch-wide decoder freeze with RGB/Control/Vision gradient paths; public stop/latest worker receipts for all four methods | [Shared-loop CPU](../audits/IRIS_3B_GRADIENT_ROUTING_TRAINING_CPU_AUDIT_2026_10.md), [all-worker CPU](../audits/IRIS_3B_GRADIENT_ROUTING_ALL_WORKER_CPU_AUDIT_2026_10.md) |
| Separate Vision source | Compatible local Qwen3-VL directory for training and request-scoped generation; retained decoder/tokenizer and rollback; Full keeps checkpoint Vision, frozen adapters/Control reject changed identity | [Training CPU](../audits/IRIS_3B_TRAINING_VISION_SOURCE_CPU_AUDIT_2026_10.md), [Generation CPU](../audits/IRIS_3B_GENERATION_VISION_SOURCE_CPU_AUDIT_2026_10.md), [worker CPU](../audits/IRIS_3B_TRAINING_VISION_SOURCE_WORKER_CPU_AUDIT_2026_10.md) |
| Saved Full summary base → LoRA | Frozen original summary plus zero-output additive payload, exact summary-base identity; six families and native/residual/hybrid CPU training/generation/resume | [Additive-base CPU](../audits/IRIS_3B_GLOBAL_ADDITIVE_BASE_CPU_AUDIT_2026_10.md) |
| Packed summary base → additive LoRA | Four packed formats, floating added payload; LoRA/LoHa/LoKr direct cases and native/residual/hybrid shared continuation, native runtime FP8 | [Packed-base CPU](../audits/IRIS_3B_GLOBAL_PACKED_BASE_CPU_AUDIT_2026_10.md) |
| Saved summary inspection / settings | Header-only floating/packed single/sharded inspection; saved dimensions shown in editor, explicit setting action and mismatch notice; API CPU and frontend static review | [Inspection CPU](../audits/IRIS_3B_GLOBAL_INSPECTION_CPU_AUDIT_2026_10.md); owner build/type-check/browser pending |
| Control inherited topology / editor | Public explicit residual/hybrid inheritance, shared inspector/preview/retry, method-scoped save validation, frozen base update/save/latest continuation | [Public topology CPU](../audits/IRIS_3B_CONTROL_PUBLIC_TOPOLOGY_CPU_AUDIT_2026_10.md); owner build/type-check/browser and GPU pending |
| Control saved-summary settings | Header inspection/retry and explicit frozen-base reuse preserve region/DiT settings; public runner records the Control method before region preflight | [Control settings CPU](../audits/IRIS_3B_CONTROL_GLOBAL_SETTINGS_CPU_AUDIT_2026_10.md); owner build/type-check/browser and GPU pending |
| Current main U-Net integration | Merged `7d24f293`; Iris fusion/multigrid/offload/artifact contracts retained, full-rank region REPA and four-method projector continuation CPU subsets | [Main merge CPU](../audits/IRIS_3B_MAIN_UNET_MERGE_CPU_AUDIT_2026_10.md); official GPU / owner UI pending |
| Region Block Swap | Native/residual/hybrid Full/LoRA and Standard/LLLite; fixed weights across regions, host gradient accumulation and conventional AdamW continuation CPU subsets; threshold fallback | [Region Block Swap CPU](../audits/IRIS_3B_PARTITION_BLOCK_SWAP_CPU_AUDIT_2026_10.md), [hybrid CPU](../audits/IRIS_3B_PARTITION_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md); hybrid replay/ReLoRA/folding and fused refused, physical CUDA / owner UI pending |
| Packed region Block Swap | Four packed formats: native/residual/hybrid Full explicit floating materialization and LoRA frozen bytes; native folding, runtime FP8, MNT/GAS continuation and generation rollback CPU subsets | [Packed swap CPU](../audits/IRIS_3B_PARTITION_PACKED_BLOCK_SWAP_CPU_AUDIT_2026_10.md), [hybrid CPU](../audits/IRIS_3B_PARTITION_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md); physical CUDA / owner UI and broader compositions pending |
| Packed Control region Block Swap | Four packed formats, Standard/LLLite native/residual/hybrid and native folded; frozen bytes, REPA/crop/regularization, public constructor save/latest and generation CPU subsets; carried H2D-only recipe reset UI | [Packed Control swap CPU](../audits/IRIS_3B_PARTITION_PACKED_CONTROL_BLOCK_SWAP_CPU_AUDIT_2026_10.md), [hybrid CPU](../audits/IRIS_3B_PARTITION_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md); physical CUDA / owner UI and broader compositions pending |
| Packed Control swap numerical continuation | Four formats, Standard/LLLite native/residual/hybrid and native folded; step2 explicit cross-directory resume matches continuous step4 Control/projector/optimizer/scheduler and Python/PyTorch RNG CPU subsets | [Control continuation CPU](../audits/IRIS_3B_PARTITION_CONTROL_SWAP_CONTINUATION_CPU_AUDIT_2026_10.md), [hybrid continuation CPU](../audits/IRIS_3B_HYBRID_CONTROL_SWAP_CONTINUATION_CPU_AUDIT_2026_10.md); physical CUDA / broad compositions and owner UI pending |
| Common REPA auxiliary execution | Shared Full/LoRA projector helpers initialize configured losses and forward crop arguments; public Standard/LLLite native/residual/hybrid and swap/folded subsets assert actual loss calls | [Common REPA auxiliary CPU](../audits/IRIS_3B_COMMON_REPA_AUXILIARY_CPU_AUDIT_2026_10.md); earlier constructor-only auxiliary claims corrected, physical CUDA / broad compositions pending |
| Region REPA | One full-image teacher grid and area-weighted core alignment; native/residual/hybrid Full/LoRA and Standard/LLLite Control, projector ownership/save/latest CPU subsets | [Region REPA CPU](../audits/IRIS_3B_PARTITION_REPA_CPU_AUDIT_2026_10.md); official GPU / owner UI and broader compositions pending |
| Native region TREAD | One cached local route per region shared with Control and auxiliary replay; routed-span dropout exclusion, mixed/no-op region handling and actual continuation CPU subsets | [Region TREAD CPU](../audits/IRIS_3B_PARTITION_TREAD_CPU_AUDIT_2026_10.md); official GPU / owner UI pending |
| Native region folded BlockSkip + Block Swap | Fixed weights through folded full/middle passes; Full/LoRA and Standard/LLLite gradients, auxiliaries, MNT/GAS/threshold continuation and summary/REPA CPU subsets | [Folded swap CPU](../audits/IRIS_3B_PARTITION_FOLDED_BLOCK_SWAP_CPU_AUDIT_2026_10.md); conventional CPU-capable optimizer/groups0, physical CUDA / owner UI pending |
| Native region folded BlockSkip | Folded trunk and Control branch execution through core loss and auxiliary replay; front/back/both-edge gradient and actual continuation CPU subsets | [Region BlockSkip CPU](../audits/IRIS_3B_PARTITION_BLOCKSKIP_CPU_AUDIT_2026_10.md); official GPU / owner UI pending |
| Native region stochastic depth | One full-canvas mask shared across regions and Control/seam replay; native Full/LoRA, global-summary updates and Standard/LLLite lifecycles; residual/hybrid remain refused | [Region stochastic-depth CPU](../audits/IRIS_3B_PARTITION_STOCHASTIC_DEPTH_CPU_AUDIT_2026_10.md); official GPU / owner UI pending |
| Region SNR/Energy regularization | Original full-image statistics through canvas derivative and sequential replay; Full/LoRA native/residual/hybrid, Standard/LLLite, seam/dropout and trained-summary CPU subsets | [Region regularization CPU](../audits/IRIS_3B_PARTITION_REGULARIZATION_CPU_AUDIT_2026_10.md); official GPU / owner UI pending |
| Region RGB crop loss | One full-image crop, existing four metrics/SNR band, shared auxiliary replay and crop RNG retention; CPU gradient and actual lifecycle subsets | [Region crop CPU](../audits/IRIS_3B_PARTITION_CROP_LOSS_CPU_AUDIT_2026_10.md); official GPU / owner UI pending |
| Patch-only RGB runtime | Default and Math SDPA FP32 CPU Full/LoRA native/residual/hybrid, hybrid/native/residual swap and native folding; crop/regularization MNT/GAS continuation and3 RGB samplers/source masks | [Patch-only CPU](../audits/IRIS_3B_PATCH_ONLY_TRAINING_CPU_AUDIT_2026_10.md), [default CPU](../audits/IRIS_3B_PATCH_ONLY_DEFAULT_CPU_AUDIT_2026_10.md); prior strict precision gap closed for these fixtures, physical CUDA / broad compositions pending |
| Short native model inspection | Valid small native streams return physical metadata with null U-Net initializer; OpenAPI/type parity and native-only editor guards preserve model inspection/counts | [Small inspection CPU](../audits/IRIS_3B_SMALL_NATIVE_INSPECTION_CPU_AUDIT_2026_10.md); owner build/type-check/browser pending, U-Net bounds unchanged |
| Inspected Block Swap bounds | Main plus enabled pixel streams set strict count-1 bound and block share; stale/error metadata handling, non-editor inspection/retry; disabled pixel ownership corrected | [Inspected count UI/CPU](../audits/IRIS_3B_INSPECTED_BLOCK_COUNT_UI_AUDIT_2026_10.md); owner build/type-check/browser pending |
| Resident region optimizer guidance | Conventional groups0 guidance; CPU-capability qualifier only for active region swap; Full/LoRA GPU-optimizer request/preflight preservation CPU evidence | [Resident optimizer UI](../audits/IRIS_3B_RESIDENT_REGION_OPTIMIZER_UI_AUDIT_2026_10.md); actual GPU optimizer / owner UI pending |
| Training memory recipe recovery | Explicit checkpoint enable, region groups schema reset and existing H2D-only recovery; region-specific conventional optimizer guidance; served defaults / actual TSX callback tests | [Memory UI recovery](../audits/IRIS_3B_TRAINING_MEMORY_UI_RECOVERY_AUDIT_2026_10.md); owner build/type-check/browser pending |
| Loaded quantized export job | Native strict single/sharded writer; INT8/ConvRot/E4M3/E5M2, owned conditioner preservation, new-destination publication and busy/model-identity guards | [Export job CPU](../audits/IRIS_3B_QUANTIZED_EXPORT_JOB_CPU_AUDIT_2026_10.md); owner UI and official GPU pending |
| Owned runtime FP8 decoder export | Ordinary/reference learned bundles snapshot E4M3/E5M2 effective weights; exact FP32/BF16 tiny-Qwen CPU outputs and live state preservation | [Decoder export CPU](../audits/IRIS_3B_RUNTIME_DECODER_EXPORT_CPU_AUDIT_2026_10.md); larger floating bundle, owner UI / official GPU pending |
| Packed export topology / summary | 24 actual API jobs, native/residual/hybrid × four formats × summary on/off; 72 RGB sampler reload comparisons; unaligned CPU floating Linear repair | [Export topology CPU](../audits/IRIS_3B_PACKED_EXPORT_TOPOLOGY_CPU_AUDIT_2026_10.md); official GPU / owner UI pending |
| Hybrid region Block Swap | Full/LoRA and inherited Standard/LLLite, conventional groups0; real CPU gradient/lifecycle and four packed-format subsets | [Hybrid swap CPU](../audits/IRIS_3B_PARTITION_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md); replay/ReLoRA/folding refused; standalone support in the following receipt, physical CUDA / owner UI pending |
| Full-frame hybrid Block Swap | Region disabled: Full/LoRA and inherited Standard/LLLite, four formats, host accumulated gradients/groups0, actual continuation and matching-inspection UI | [Full-frame hybrid CPU](../audits/IRIS_3B_FULLFRAME_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md); replay/ReLoRA/folding/fused refused, physical CUDA / owner UI pending |
| Accumulated Adafactor / floating CPU alignment | Conventional Adafactor for region and full-frame hybrid Swap; Full/LoRA/Control continuation, preserved clipping UI; unaligned floating Linear repair | [Adafactor CPU](../audits/IRIS_3B_ACCUMULATED_ADAFACTOR_CPU_AUDIT_2026_10.md); CPU-copy cost, physical CUDA / low precision / owner UI pending |
| Hybrid Swap EMA | AdamW/Adafactor Full/LoRA and inherited Standard/LLLite, region off/on; actual cadence/shadow/export/resume CPU cases | [Hybrid EMA CPU](../audits/IRIS_3B_HYBRID_SWAP_EMA_CPU_AUDIT_2026_10.md); physical CUDA / precision / broader components and owner UI pending |
| Training options | 398 central-default fields individually evaluated with evidence and refusal scope | [Option census](IRIS_3B_TRAINING_OPTION_CENSUS.md), [machine-readable review](IRIS_3B_TRAINING_OPTION_REVIEW.json) |
| Frozen Vision recovery | Same run retries after exact source restoration; LoRA/ReLoRA/Standard/LLLite workers stop at4, resume latest to6 with contiguous loss history and cleared error | [Recovery worker CPU](../audits/IRIS_3B_VISION_SOURCE_RECOVERY_WORKER_CPU_AUDIT_2026_10.md) |
| Failure diagnostics | Worker reason retained through process monitoring and detail/status APIs; Control latest includes rejected-bundle cause; new start clears stale error | [Source-change worker CPU](../audits/IRIS_3B_VISION_SOURCE_CHANGE_WORKER_CPU_AUDIT_2026_10.md) |
| Frontend | Static review plus 125 passing AST/VM cases across eleven suites, using fresh branch ASGI capabilities/defaults | [Completion audit](../audits/IRIS_3B_COMPLETION_AUDIT_2026_10.md); owner build/type-check/browser acceptance pending |

Dense Vision remains Full-only. Complete content/window receipts, broad worker
scopes, official-weight reference/GPU compositions and
owner UI acceptance remain open. U-Net/global-summary integration and individual
controls have their scoped receipts in the sections below; their presence does
not imply that every option combination has been accepted.

## Native contract

`core/models/iris_3b/vendor/` contains Apache-2.0 upstream model, neural layers,
flow, text and downstream code at revision
`a8d15239dea469aba042cfa56ca3bb4e450d5ebc`. LICENSE and NOTICE are preserved.
Imports are adapted to the SushiUI package namespace. The upstream distributed
trainer/dataset/optimizer loop is not part of this vendored package.

The release has 2,987,511,888 model parameters and 639 checkpoint tensors.
Its 8 dual-stream and 16 single-stream trunk blocks feed a 4-block pixel head.
It processes normalized RGB directly, with patch stride 16, and has no VAE.
Qwen3-VL supplies 12 selected hidden layers plus the prompt attention mask;
the layerwise aggregation module inside Iris remains trainable.

`loader.py` reads native config.yaml/model.safetensors packages and SushiUI
single/sharded artifacts. It constructs on meta, checks every native tensor
shape and finite floating values, casts explicitly, and assigns state strictly.
It validates packed INT8/ConvRot/FP8 sidecars before installing packed modules.
The common single-file writer owns sharding. External Qwen3-VL is resolved from
a local sibling or an explicit local override; the loader does not download it.

`runtime.py` implements the native velocity objective and DPM++ 2M integration,
plus Euler and Heun over the same shifted flow grid. Sampling supports negative
CFG, request-scoped progress/cancel, source-pixel img2img, and mask compositing.
One mask value denotes generated pixels. Zero-strength img2img returns the source.
The upstream null disk cache lacks base-weight identity and remains bypassed.
Generation conditioning now uses the shared live-encoder CPU LRU (see below).

The model loader and pipeline recognize Iris native directories, raw release files
and exported artifacts. The generation API routes txt2img/img2img/inpaint through
the pixel sampler; outpaint uses the existing canvas/inpaint orchestration. The
four image panels consume the schema-owned 100-step/CFG-3/DPM++ defaults, and
GET /samplers reports the three implemented choices. Explicit sampler requests
remain authoritative. Preview treats predicted clean RGB as pixels without a VAE.

The training registry exposes Full, LoRA, ReLoRA and Standard/LLLite Control.
Generation controls and their quantization/component/memory combinations are
architecture-gated by current capability tables and runtime contracts. Their
individual acceptance boundaries are recorded in the later audit sections.

## Shared training integration

The Iris handler and `ops/iris_3b_ops.py` implement pixel encoding, masked
layerwise text conditioning, the native discrete/shifted velocity objective,
shared MNT noise, normalized reconstruction mixing, image-token REPA captures,
predicted-clean diagnostics and periodic samples with stop cleanup. The shared
sampler's [0,1] values are unshifted index density; conversion to native integer
indices precedes the release's sigma/model-time lookup. Shared REPA depth is
zero-based while native capture keys are one-based.

The full-parameter adapter owns transformer gradient selection, component LR and
strict artifact writing with step/epoch metadata. The local text encoder is
frozen by default; Full can train its dense language decoder and bundle its weights. The registry, dataset flow, mask collation, transformer ownership,
checkpoint restoration, CFG null-caption stage and schema/UI sample defaults are
connected. All four text-residency modes are exercised through FullParameterTrainer.
Text cache keys include the encoder config, template revision and local weight/tokenizer
content hashes. RGB inputs bypass the wasteful latent disk cache. Checkpoints honor
output dtype without changing live parameters, and retain the local TE reference
when saved outside the original package directory.

Full TE training is connected with bounded CPU receipts below; TE adapters remain pending. Dense DoHa/DoKr and shared block swap are connected in subsequent phases. Non-shared
attention selections fail before the model loads. Full training is CPU verified;
actual-weight GPU/API and owner UI acceptance remain pending.

## Shared LoRA integration

LoRA, LoHa, LoKr and dense DoRA train native Linear modules through BaseLoRAAdapter and generates
through AdapterSession. Shared modulation cores are excluded because their hidden
block references require explicit rebinding when replaced. PixelEmbedder reads
Linear width, so the Iris training wrapper preserves in_features/out_features.
The session supports multiple files, strength, apply_to_unet and step ranges,
restoring original modules after success, cancellation or failed installation.
Architecture metadata and exact target/rank/alpha sets are checked on resume.
File scanning identifies Iris independently of the loaded model. Each of the four
pairs passes the real-tree save/restore/session/stack gate and a real shared-trainer
resume/update gate (nine Iris adapter cases total). AdapterSpec's architecture mirror
is synchronized with all 18 registry entries. The older shipped-pair fixture remains
stale for five architectures; this is separate from the per-Iris round-trip gates.

The real tiny-tree gate trains 56 targets and restores branch tensors through
LoRATrainer. Full model output differs from the generation composite by at most
4.47e-8 in the measured FP32 case due to addition order; acceptance uses rtol 1e-6,
atol 1e-7. CPU shared LoRATrainer dataset updates, state/checkpoint save, resume and
continued update pass. Public pipeline scheduling/cancel and module identity
restoration pass. Actual release-weight GPU and owner UI acceptance remain pending.

## Shared attention

`attention.py` rebinds the native SelfAttention, JointAttention and single-stream
forward functions per instance, preserving the vendor code and process-wide
function globals. Native/Flash/Sage/TQ requests dispatch in BHSD layout through
`core/attention`; GQA, masks, training capability and kernel-failure policy remain
owned by that subsystem. Text adapter mask calls resolve to native for maskless
kernels. Generation restores the original methods at request exit; training and
full-checkpoint reload install routing when components load. Gradient-enabled
calls use training policy, including checkpoint replay; sampling uses inference.
SLA and legacy diffusers generation selection are refused before encoder staging.

Ten CPU gates cover native output/parameter/input-gradient parity, deepcopy,
instance isolation, all seven tiny-model call sites, mask/mode resolution,
cancel cleanup, public selection/refusal and real full/LoRA trainer updates with
checkpoint replay. Fake registry kernels prove selection; they do not prove that
external Flash/Sage/TQ GPU kernels run. Settings copy and API capability values
now expose the connection. Owner build and actual GPU kernel acceptance remain
pending.

## Packed artifacts and offline conversion

The loader accepts strict SushiUI INT8, INT8 ConvRot and FP8 files, preserving
packed weights, FP32 scales and U8 markers. Floating checkpoint export may change
output dtype; packed export refuses dtype conversion. The native timestep MLP
reads parameter dtype, so packed execution installs the same timestep computation
using the declared compute dtype. The vendor source remains unchanged.
Replacing a shared modulation owner also rebinds each hidden block reference;
loading and conversion both preserve dual/single alias identity. Packed-base
training and explicit full materialization are described below.

`subapps/fp8_quantize/quantize_iris_3b.py` converts a CPU-resident native/exported
source and writes a SHA256/per-layer error audit. ConvRot rotates in FP32 using
Comfy-Kitchen, then stores eligible K-multiple-of-256 weights as INT8. Other
weights stay floating; repacking an already packed model is refused. Native
runtime INT8/E4M3/E5M2 is now public with atomic publication (see the runtime
quantization audit below). Qwen3-VL runtime E4M3/E5M2 conversion is also connected (see text runtime audit). The UI export
job remain pending.

The official T2I derivative is installed at
`<PRIVATE_PATH>`: 198 converted layers,
4,773,867,824 bytes, maximum measured per-layer relative RMS weight error
0.0116988551. CPU BF16 reload (about 3 seconds), all core aliases and a finite
[1,3,32,32] native forward (about 3.85 seconds) passed with CUDA uninitialized.
This is actual-weight execution/compatibility, not prompt/image-quality or GPU
acceptance. Original release weights and LICENSE/NOTICE remain alongside it.

Packed regression coverage includes malformed markers/scales/geometry refused
before TE loading, exact byte round trips, input gradients, frozen forward and
public generation/progress for all three formats (15 CPU cases). Output rounding
after reload is tested at rtol 1e-6/atol 1e-7 while stored tensors match exactly.
The derivative SHA256 is
`32b3731e69d6d3d81468e709edf85d3e37ac13b574c4e4db66cf7a64c3e131b5`,
recorded in the local audit and download manifest.

## Quantized training contract

INT8, ConvRot and FP8 bases support additive LoRA, LoHa and LoKr through the
shared trainer. Training pins each packed Linear to autograd-visible dequantized
execution, including no-input-gradient layers; it does not change global kernel
flags. Checkpoints record the base format counts, compute dtype and forward
contract. Resume requires the same contract. Generation restores that execution
for the request and restores flags/modules after success, cancellation or failure.
Dense DoRA remains supported; packed DoRA refuses before tree modification.

Full training requires the existing `full_finetune_dequantize_int8_base` opt-in.
It restores packed Linear weights to FP32/FP16/BF16 on CPU before optimizer setup,
rebinds hidden modulation aliases and records the lossy starting-weight provenance
in full checkpoints. Floating checkpoint resume retains provenance without requiring
the original opt-in again. API preflight and the full-training checkbox include Iris.
The checkbox reads the existing schema default; no separate default was introduced.
The optimized frozen-base ConvRot training controls and final ConvRot export job
remain pending. This phase uses dequantized execution, not fused-training acceptance.

The 27 CPU cases cover three formats and three additive families through both
native-tree and actual shared-trainer save/resume/update paths, full trainer
materialization and continuation, packed DoRA refusal, cancellation rollback,
and materialized native forward/input-gradient parity. Actual-weight GPU training
and owner frontend build/type-check remain pending. Frontend static review covers
checkbox visibility for full training, payload omission for other methods/models,
schema defaults and restored recipe state; generation and cancellation reuse the
existing operation paths.

## Verification as of 2026-10-10

- Shared-attention phase: Iris, training-capability/CFG and attention-validation
  suites passed 196 cases and 64 subtests. The standalone conduit runner passed
  32 CPU checks and skipped 14 CUDA checks. Changed Python compiled, real
  routes/pipeline/trainers imported and OpenAPI parsed with CUDA uninitialized.
  The wider training-attention fixture still lacks Qwen's required `config` field;
  that existing fixture failure is separate from Iris's real-trainer gates.
- Quantized-training phase: all Iris tests plus shared training capability, CFG
  resolver and metric-demand gates passed (145 cases). Changed Python compiled,
  routes/pipeline/full and LoRA trainers imported and OpenAPI parsed with CUDA
  uninitialized. Frontend static review passed; owner build/type-check is pending.
- Iris native/generation/hooks/full-trainer plus shared capability/CFG suites:
  115 tests passed after the packed-artifact phase, including the architecture-mirror gate. All changed Python compiled, routes/full trainer/train runner
  imported and OpenAPI parsed with CUDA uninitialized. Shared sample plumbing
  reached 120 passes before an existing Ideogram4 fixture expected refusal despite
  its current experimental sample capability. Owner frontend build/type-check is
  still pending; static review covered training model/default transitions and
  schema-owned sample sampler selection.
- `backend/tests/iris_3b_full_trainer_test.py`: real CPU FullParameterTrainer updates,
  checkpoint/state saving and restoration pass for on-the-fly, swap, pre-encoded
  cache and CPU prefetch. Resumed training creates the next checkpoint. A two-item
  batch combines CFG null captions, shared-noise MNT, gradient accumulation and
  scheduled DPM++ PNG samples. These cases use a deterministic tiny encoder;
  real Qwen encoding was verified separately, as recorded below.
- The cross-architecture velocity-sign AST suite encounters an existing YuE2
  token-loop handler without a delegated ops import. Iris velocity/reconstruction
  math is covered independently by exact loss/gradient comparisons below.
- `backend/tests/iris_3b_native_test.py`: 11 CPU cases passed. They exercise the
  dual/single GQA trunk, layerwise text adapter and pixel head, independent
  velocity/time math, native solver output equality, mask/source preservation,
  cancel, exact saved tensor restoration, strict refusal and optimizer continuation.
- `backend/tests/iris_3b_training_test.py`: 9 CPU cases passed. Independent
  native sigma/time/velocity and reconstructed pixels match all loss scalars
  exactly for weights 0/0.4/1; gradients agree within rtol 1e-6/atol 1e-8 across
  independently expressed MSE reductions. Native activation checkpointing matches
  gradients exactly. Full adapter save plus optimizer continuation, both REPA
  trunk depths, pixel geometry/diagnostics and sample progress/stop cleanup pass.
  All Iris tests together: 27 passed. These are handler/adapter CPU checks,
  not full trainer or running-API acceptance.
- `backend/tests/iris_3b_generation_test.py`: 7 CPU cases passed for public model
  detection, PIL output/progress/seed, exact source/mask preservation, error/cancel
  cleanup, per-architecture omitted versus explicit sampler defaults and RGB preview.
  Combined with native tests: 18 passed. Changed Python compiled, routes/pipeline
  imported and OpenAPI parsed with CUDA uninitialized.
- Frontend static review covered model types and schema-default transitions in all
  four image panels. Owner build/type-check and actual API/GPU image acceptance
  remain pending; CPU mixin tests do not substitute for those checks.
- 122 upstream native/flow/text/activation-checkpoint tests passed against the
  vendored namespace. Three upstream distributed-trainer/Muon cases were excluded
  because those implementations are deliberately not vendored. Official configs
  were supplied from the pinned source snapshot. This is not shared-trainer coverage.
- Official T2I release revision `7445443349bc9abe3c96f01ff793e2098ca012b3`:
  every header shape matches the meta native model; strict BF16 CPU loading passed
  with CUDA uninitialized. This is weight compatibility, not image-quality acceptance.
- Qwen3-VL revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`: real CPU
  encoding of a positive and empty prompt passed. States were [2,300,12,2560],
  masks [2,300], finite, with zero states at pad positions and CUDA uninitialized.
- Official T2I/depth/upscaler packages and local TE are downloaded. All seven
  safetensors SHA256 values match pinned Hugging Face LFS hashes. The local
  model directory carries the download manifest and LICENSE/NOTICE.
- All 32 vendor Python files were compared with pinned upstream bytes; only
  namespace imports and modification notices differ. UPSTREAM_MANIFEST.json
  records original and normalized adapted hashes.
- Single/sharded saved weights restore exactly. CPU optimizer continuation loss
  matched exactly in the measured tiny case, while the largest updated-weight
  difference was 7.45e-8 after tensor layouts changed on reload. The test uses
  rtol 1e-6/atol 1e-7 for continued updates and exact equality before continuation.
- Main hybrid work through `1a373c16` was merged into the independent branch.
  This includes verified Anima lifecycle, mutable-update fencing and replay weight
  residency. The merged CPU regression covers hybrid planning, fences, offload and
  all Iris paths: 109 passed, 6 CUDA-only cases skipped; changed backend compiled,
  imported and OpenAPI parsed with CUDA uninitialized. The owner's Anima GPU
  receipts are retained from main; they do not prove Iris hybrid acceptance.
  Iris native hybrid execution was connected in the subsequent phase below.

## Iris residual/hybrid connection

Main commit `99e1d0ca` is merged, adding graph-preserving CPU compressed-skip
storage, checkpoint-local restore transfers and schema/editor policy persistence.
Main commits `00f108e9` and `3ffbaeb2` are also merged: compressed skips can
recompute their encoder prefix with original RNG, and module initialization preserves
exposure RNG. Iris native main/PiT replay is verified with none/full/selective-layer
checkpointing, text/input/all-parameter gradients and differentiable feature captures.

Iris now installs the shared residual and learned hybrid runtime outside vendored
source. The trunk carries native text as an unchanged-width prefix and pools only
the image tail. Each block splits/concatenates text and image and regenerates image
RoPE for its current patch grid. Native text masking and text RoPE remain intact.
Coarse feature captures are resized to the original patch grid differentiably.

PiT streams have `[B, patch_count, p*p*d_pix]` ownership. All pixels of one patch
stay together; native per-block reshape, pooled semantic conditioning and patch-grid
RoPE preserve its global attention across patches. Public presets use main regions
4..20 and nested 10..14, plus pixel region 1..3. The official stream widths are
2560 and 4096. At 1024 pixels these use patch grids 32x32, nested 16x16 and
32x32 respectively; the learned hybrid adds 7,738,368 parameters.

Strict single/sharded artifact loading restores topology and hybrid modules before
state validation. Shared full training installs new modules before optimizer creation;
residual LoRA saves/restores topology and generation borrows it with cleanup.
Hybrid supports full-parameter and LoRA training with complete structural payloads. Hybrid REPA uses restored image grids at every trunk tap. Block swap and partition
combinations remain refused by shared preflight; these are outstanding integration work.

CPU acceptance covers independent output/input/base-gradient oracles, learned-module
updates, checkpoint replay, nested rectangular batched grids, differentiable captures,
CPU skip declarations, packed INT8/ConvRot/FP8 hybrid artifacts, malformed metadata,
real full/residual-LoRA trainer updates, sample generation and resumed continuation.
The expanded regression passed 228 tests and 21 subtests, with four skips. The final
Iris rewiring suite has 25 cases. The merged regression passed 427 tests and 107
subtests, with twelve CUDA-only skips. Backend compilation, real API/pipeline/trainer imports
and OpenAPI parsing run with CUDA uninitialized. Official package inspection uses
headers and meta-only parameter census; actual-weight hybrid GPU images, memory,
throughput and owner frontend build/type-check remain unverified.

Frontend static review covers schema-owned presets, both stream editors, model-info
parameter counts/topology, asynchronous previews and existing cancellation/validation
paths. No owner build/type-check result is claimed.

## EMA lifecycle

The shared `use_ema`, `ema_decay`, `ema_update_every` and `ema_device` options
apply to Iris full and additive training. CPU acceptance covers residual full,
learned hybrid full and residual LoRA with decay 0.5 and update interval two:
step one keeps the initial shadow; resumed step two applies the power-corrected
decay 0.25. Native and learned hybrid parameters have real named shadow ownership.
Full EMA exports reload with exact averaged parameters/topology; the LoRA EMA
export produces the same generation as swapping the shadow into its training model.

Shared EMA state now records the applied-update counter and restores it with the
shadow, preserving update cadence across a checkpoint between EMA updates.
Older state files use their checkpoint step as a best-effort counter; this is an
approximation when prior logical steps did not equal applied optimizer updates.
Invalid negative/noninteger counters leave the initialized shadow and cadence intact.
EMA must remain enabled in the resumed run's config; the state does not enable it.
The Iris/EMA/resume/capability regression passed 146 CPU tests, with one CUDA-only
skip. Changed backend files compiled and real API/trainer imports kept CUDA
uninitialized. Frontend static review confirms schema-owned EMA defaults and
controls disabled until defaults load; owner build/type-check remains pending.
CUDA shadow placement and actual-weight GPU costs remain acceptance work. Existing
shared fused-backward/Block-Swap restrictions continue to apply.

| Public option | Iris implementation | Evidence / remaining gate |
|---|---|---|
| `use_ema` | Shared full/additive shadow and separate loadable export | Real residual full/hybrid full/LoRA CPU gates |
| `ema_decay` | FP32 shadow, power-corrected interval decay | Averaged-parameter and generated-output oracles |
| `ema_update_every` | Applied-update cadence saved/restored | Resume between updates; legacy and invalid-state cases |
| `ema_device` | Shared CPU or parameter-device shadow placement | CPU verified; CUDA placement/cost unverified |

## Main U-Net follow-up

Main was inspected through `2c0fccaa` after this worktree inherited code through
`3ffbaeb2`. The newer tracked diff contains Anima quality/teacher-initialization
receipts and the hybrid guide; it does not add production rewiring code. The
owner's native-teacher context and its test are still untracked on main and have
not been copied or claimed as integrated here. Their ownership/RNG restoration
contract was reviewed; Iris would need its RGB/native conditioner fit inputs and
independent numeric acceptance. Anima held-out quality results do not establish
Iris hybrid quality.

## Training memory ownership

Iris Block Swap now connects to the shared mutable conductor after full/adapter
trainability is set. Its layer order is native trunk followed by Pixel head;
`blocks_to_swap` selects the tail of that combined list. Shared modulation cores
stay outside transfer ownership. Initial staging moves only resident weights and
keeps streamed blocks on CPU, preserving packed frozen buffers. Full packed
initialization materializes on CPU before staging when explicitly enabled; the
adapter does not repeat the already-completed materialization or whole-model move.

CPU transfer-engine acceptance covers native/residual full and LoRA/LoHa/LoKr
with floating, INT8, ConvRot and FP8 bases, ring sizes one and two, batched rectangular
inputs, two fused per-parameter SGD updates, input/text gradients, parameter identity,
dirty writeback and parking/restoring slots. This uses the real shared conductor
hooks/fences/engine with CPU transport; physical CUDA transfer and real optimizer
GPU acceptance remain pending. Full update parameters are exact in the CPU oracle;
adapter updates allow rtol 1e-6/atol 1e-12 after a measured 1.11e-15 difference
in a 9.01e-9 LoRA update from changed autograd view layout.

The combined Iris/staging/mutable-residency/capability regression passed 254 tests
and 356 subtests, with six CUDA-only skips. Final early-refusal checks passed eight
cases; changed backend compiled and real API/trainer imports kept CUDA uninitialized.

Early validation refuses invalid layer counts, missing checkpointing, non-CUDA
requests and H2D-only mutable policy. Hybrid Block Swap remains refused. Iris fused
optimizer groups now keep each streamed block in a separate ownership partition,
with resident weights in their own partition. Positive counts require Block Swap
and at least `blocks_to_swap + 1` groups. Larger requested counts split partitions
without crossing owners and preserve the exact optimizer count. Zero retains the
shared per-parameter route; shared precision/accumulation/EMA restrictions apply.

Groups count the parameters participating in the current backward graph, using
original leaf nodes captured by the conductor. This lets a streamed block update
and release its slot even when a group contains an unused parameter. CPU native
AdamW ring-one replay agrees with ordinary resident AdamW for two updates; an
injected unused-parameter probe exercises this branch, and disabling participation
tracking reproduces the transfer deadlock. The incomplete-group fallback does not
apply a completed subset twice. Invalid overlapping/incomplete ownership partitions
are refused before optimizer construction.

Eight real shared-trainer CPU cases cover full/LoRA, native/residual and per-parameter
Adafactor/grouped AdamW: optimizer updates, dirty writeback, checkpoints, named
optimizer-state restoration and continuation all pass. Full checkpoint tensors
match live parameters exactly. Transport is CPU in these oracles; physical CUDA,
and Iris-specific MNT/accumulation combinations remain unaccepted. The public CUDA requirement remains intact.

Packed/floating real-trainer coverage now passes 32 cases across INT8, ConvRot,
FP8 and floating bases: full/LoRA, native/residual and Adafactor/grouped AdamW.
LoRA retains the packed forward contract and frozen buffer values; full training
requires explicit materialization and preserves its lossy-source provenance on
resume. Every restored optimizer state tensor/counter is compared exactly against
the saved state before the continuation update; a fresh-state fallback fails the
check. Full exported tensors still match the live model exactly. These are CPU
transport/state tests; CUDA kernel accuracy and memory acceptance remain pending.

At fused ownership commit `848cd78c`, the Iris/fused-resume/capability/mutable-transfer selection passed 402 tests
with six CUDA-only skips. A broader selection also exposes 18 failures in
`fused_partial_step_oom_test.py` and `fused_path_grad_scaler_test.py`; replaying the
unchanged HEAD trainer reproduces the same 18 failures (missing current stub
attributes, stale source-string checks and a registry count fixed at 13).
These are recorded separately; the full shared fused suite is not claimed green.
Changed backend compilation, real API/trainer imports and OpenAPI parsing pass
without initializing CUDA. Frontend static review covers capability visibility,
ownership constraints and schema-sourced group defaults; owner build/type-check
remains pending.

Activation dispatch uses a separate `iris_3b` family keyed by RGB dimensions and
batch, preventing latent-image measurements from calibrating the pixel model.
Existing shared saved-tensor sync/async offload policies remain in use; actual Iris
GPU memory calibration and transfer measurements are outstanding. Frontend static
review confirms the capability-controlled Block Swap control and Iris ownership
explanation; owner build/type-check remains pending.

| Public option | Iris implementation | Evidence / remaining gate |
|---|---|---|
| `blocks_to_swap` | Combined trunk/PiT tail via mutable conductor | CPU replay/writeback ownership; physical CUDA acceptance pending |
| `block_swap_ring_size` | Shared transfer slots | Rings 1/2 CPU oracle; CUDA slot measurements pending |
| `use_pinned_memory` | Shared master/staging policy | Pageable CPU oracle; physical pinned transfers pending |
| `block_swap_h2d_only` | Refused for mutable Iris swap | Explicit preflight refusal |
| `gradient_checkpointing` | Native full checkpoint for both stacks | Required by mutable replay; output/input/text/update oracles |
| `num_optimizer_groups` | Separate resident/streamed ownership; exact requested count; graph participation | CPU AdamW updates/save/resume and unused-parameter ring-one negative control; physical CUDA/packed-group acceptance pending |
| `activation_dispatch_enable` and predictor controls | Shared dispatch with separate RGB family | Predictor isolation verified; Iris GPU calibration pending |
| `activation_offload_transfer_mode`, `activation_offload_pinned_budget_mb` | Shared sync/async saved-tensor staging | Iris-specific GPU transfer acceptance pending |

## Implementation table (intermediate)

The exhaustive [training defaults census](IRIS_3B_TRAINING_OPTION_CENSUS.md)
currently lists all 385 central defaults: 47 have bounded CPU evidence, one
Min-SNR control is unused with a shared notice, and 337 remain individually
unevaluated. Static references in that census are lookup
candidates, not support declarations. The review JSON records explicit evidence
and scope; `tools/audit_iris_3b_training_options.py --check` verifies coverage and
freshness without importing the trainer. Dataset/concept-specific fields outside
`TRAINING_DEFAULTS` still require a separate audit. This is an intermediate table,
not completion of the requested option evaluation.

Iris now applies shared SNR/Energy regularizers to differentiable predicted RGB
x0, using the shifted noise sigma for adaptive weighting. `regularization_type`
selects `snr`, `energy`, `both`, or disabled (`none`/null); every shared runner
branch initializes the same selection through one helper. Positive weight values
alone do not enable a loss. API/config/helper defaults read the central table;
invalid modes, penalties and nonfinite/negative weights are refused.

The frontend checkboxes change selection while retaining weights for re-enabling.
Restored single/both/disabled modes map to their respective controls and request
values. The SNR label describes power/spatial-variance statistics. Owner frontend
build/type-check and physical GPU/image-quality acceptance remain pending.

CPU numerical acceptance covers 72 cases across FP32/FP16/BF16, SNR/energy/both,
penalty modes, adaptive weighting and energy normalization, with independently
computed losses and parameter gradients. Manual variance reduction differs from
Torch's variance gradient by a measured 3.8e-8 in a 6.7e-4 gradient; FP32 gradient
comparison uses rtol 1e-5/atol 1e-7. Six real shared full/LoRA trainer cases verify
selected loss calls, finite updates and checkpoint writing. API/default selection,
YAML forwarding and atomic invalid-config refusal are checked separately. No
Iris image-quality improvement is inferred from these mathematical/wiring checks.

The shared loss-notice source audit now resolves imported module aliases and the
YuE2 dedicated token loop. Iris, Qwen and Ming explicitly declare their existing
non-consumption of VAE crop-decode loss; the known refusal set matches current
architectures. The existing Min-SNR warning remains appropriate for Iris's native
velocity objective.

Regularization plus shared loss-notice regression passes 121 tests. The broader
Iris/config/default-roundtrip/capability/crop-aux selection passes 394 tests and
six subtests, with one failure and 27 setup errors confined to the unchanged
`crop_decode_aux_gradient_test.py`: its historical `095206c0` object is absent
(confirmed by `git cat-file`), and its Z-Image fixture lacks `transformer_original`.
The Z-Image ops and historical crop test are unchanged by this phase; the broader
suite is not claimed green. Changed backend compilation, real imports and OpenAPI
parsing pass with CUDA uninitialized. Frontend mode/state/types/request/defaults
were statically reviewed; owner build/type-check remains pending.


### Shared generation CFG controls

`guidance.py` wraps the pinned solver without editing vendor code. Constant CFG
with threshold disabled delegates to native `_model_out`; Euler, Heun and DPM++
outputs are bit-exact at CFG 0, 0.5, 1 and 3 in the native tiny CPU fixture.
Shared linear/quadratic/cosine/exponential schedules use absolute shifted sigma
(noise at 1, clean at 0), including strength-truncated image operations; Heun
recomputes guidance at its correction sigma. SNR-based guidance measures the
current conditional-delta/unconditional norm ratio and uses the shared limiter.
`cfg_rescale_snr_alpha` affects `snr_based` only, as in the existing shared helper.
Zero unconditional norm uses that helper's no-SNR fallback. Dynamic threshold
uses per-sample raw-output percentile clipping and a minimum mimic scale; the
shared helper does **not** divide the clipped output by its threshold.

Controls resolve from central generation defaults and reject unknown schedules,
nonfinite/negative values, nonpositive power/mimic scale, percentile above 100,
and exponential power above 700 before text encoding. Dynamic schedules encode
negative conditioning even at unit base CFG; below-unit and zero schedule bounds
are preserved. Generation capability gates for CFG schedule/advanced CFG are
opened. The training sample connection is verified in the following section.

Four image-panel types, JSON/multipart transport, loop overrides, queue fields,
SNR-only alpha visibility and threshold state were statically reviewed. Explicit
zero schedule values now survive panel fallback and gallery display. Existing
slider ranges still start at 1; subunit schedule bounds are reachable through API
and restored parameters. Frontend build/type-check is owner-run and pending.
Actual-weight GPU and running-API lifecycle acceptance remain pending.

Verification: generation/guidance tests pass 111 cases, including shifted-strength
inpaint preservation and cancellation for all three samplers. The broader Iris
suite passes 420 cases (collected before the final three inpaint cases were added).
Changed backend compilation, real route/trainer/runtime imports and OpenAPI parsing
pass with CUDA uninitialized. No endpoint, request field or default was added;
existing public CFG fields now reach the Iris generation runtime.

Main was read through `2b59232a` after this phase. Commits `3c4bc073` and `2b59232a`
add exclusive native-teacher ownership and hybrid initialization lineage checks
across topology/index/shard metadata. These committed changes are not yet merged
into this Iris worktree; Iris needs native RGB calibration and initialization
provenance save/restore validation before claiming parity. Owner's uncommitted
Ming/Qwen changes were only inspected in status and remain untouched.


### Training sample CFG parity

The native Iris training sample now resolves all seven CFG controls from the
shared `SampleContext` before moving/encoding models and passes them to the same
`GuidedSolver` used by generation. Dynamic schedules encode negative conditioning
at base CFG 1. Existing model/encoder residency and training-mode cleanup applies
on cancellation and failures. Full and LoRA use the same handler.

The sample capability allowlist now admits sampler, four CFG schedule fields,
SNR alpha and both threshold fields. Shared YAML construction, runner resolution
and PNG metadata use this allowlist. Schedule type remains independent of the
unsupported scheduler/NAG controls, which stay omitted. OpenAPI's sample-capability
example includes the Iris keys. No request field or central default was added.

Training UI shows all six schedules, including SNR-based when alpha is supported.
Iris sampler choices are its actual DPM++/Euler/Heun set, independent of the loaded
**generation** model: `/samplers` otherwise drops DPM++ while a different flow
model is loaded. Sample import/restore keeps zero numeric values; blank CFG end
stays null. Other blank fields serialize as omitted and resolve to central
defaults. Capability/type/default/state/metadata paths were statically reviewed;
owner frontend build/type-check remains pending.

CPU evidence covers all six schedules across actual full/LoRA periodic sampling,
nondefault CFG controls in saved PNGs, YAML/runner round-trip, invalid pre-encoding
refusal and cancellation mode/device restoration. Advanced sampling's numerical
oracle and native default bit parity are in `iris_3b_guidance_test.py`. Actual-weight
GPU, live API sample updates and owner UI acceptance remain pending.

The older `training_sample_arch_gate_test.py` has five existing failures: its
source-string audit cannot see the already-shipped Iris sampler delegation,
and its SenseNova/Flux assertions assume schedules are still unsupported.
The same five failures were reproduced using the unchanged HEAD capability table;
this phase does not claim that historical test suite passes.

The final Iris-wide CPU suite passes 442 tests, with CUDA uninitialized.
Changed backend compilation, real routes/full/LoRA/ops imports, OpenAPI parsing
and exhaustive option census checks pass. The census now records 61 bounded CPU
option reviews, one unused-key notice and 323 still awaiting individual evaluation;
it is an interim implementation table. Frontend changes are statically reviewed,
including preserving imported CFG 0. Owner build/type-check remains pending.
Main has since advanced to `97058afa` (transactional native teacher fitting) and
`6639584c` (Ming/Qwen initialization lineage); merging and Iris-specific validation
of those commits is the next U-net integration work, not accepted by this phase.


### Native teacher initialization and lineage

The Iris worktree incorporates main through `97058afa` (transactional hybrid
module fitting), including exclusive native-teacher ownership, initialization
lineage and Anima/Ming/Qwen artifact restoration. Owner's later uncommitted
fitting/export work is not copied. Iris's rewired forward now delegates to the
native class forward while the teacher temporarily removes topology; native RGB,
layerwise text/mask and PiT ownership remain unchanged. No vendor file is edited.

Iris topology metadata includes the shared initialization record and hash.
Single/sharded loaders validate topology/lineage agreement **before tensor
loading**, restore learned modules and restore the record. Removing topology or
switching from hybrid to residual removes stale initialization. The origin digest
is preserved across subsequent fine-tuning; it is not a hash of current trained
weights. Packed-full floating-materialization provenance remains a separate record.

`iris_3b_initialization_test.py` runs real RGB data-noising and captured native
Euler-trajectory teacher fitting on floating, INT8, ConvRot and FP8 bases. Both
main and PiT boundary modules update; all native tensors remain bit-exact.
Success/cancellation/failure preserve parameter flags, module modes and RNG,
clear gradients and roll back learned weights on failure. Stored tensors remain
bit-exact across single/sharded round-trips; changed/missing/malformed shard
lineage is refused before `read_state_dict`. Fitted artifacts cannot be fitted
again. Actual full training and optimizer-loaded continuation preserve origin
on floating and opt-in materialized INT8 checkpoints.

CPU output comparison uses `rtol=1e-6, atol=1e-7`: identical safetensors tensors
have different storage alignment, changing FP32 GEMM rounding by at most
`5.96e-8` in these fixtures. A diagnostic found timestep-Linear storage offsets
0 versus 28 modulo 64; allocator-aligned clones eliminated the difference.
This does not weaken exact stored/native tensor assertions.

Main merge is `06f7b1a8`. The focused Iris/shared/Anima/Ming/Qwen initialization
tests pass 69 cases; the combined Iris-wide and changed hybrid regression passes
511 tests. All merged/changed backend files compile and real route/model/trainer
imports pass with CUDA uninitialized. The exhaustive option census still matches
385 central defaults.
This is bounded tiny-model calibration and artifact verification, not an
actual-weight quality result or a production initialization recipe. Public
initialization publication/UI, calibration policy and actual-weight GPU quality
remain acceptance work. No API parameter/default is added in this phase.


### Layer-wise LR decay and edited-run defaults

Iris `depth_blocks` now uses the same full forward-ordered list as mutable block
swap: all trunk blocks followed by all PiT blocks. Previously PiT parameters were
outside the depth map. Shared layer decay applies `base_lr * factor^(N-1-depth)`;
non-block embedders, shared modulation cores, final head and learned hybrid modules
retain base LR. Adapter parameters inherit the depth of their installed Linear.
Default factor 1 leaves the exact original group object/structure untouched.
Positive fused optimizer ownership groups still reject layer decay through the
shared preflight; this phase does not change that combination boundary.

Independent CPU rate/identity coverage includes native/hybrid full, both streams,
non-block ownership, factors .5/.9/1 and invalid factors. Actual full and LoRA
AdamW/constant updates and optimizer-loaded continuation use the same three-group
structure on the tiny 2-trunk/1-PiT model. Changed decay/group structure continues
to require the shared optimizer reset policy, rather than misapplying saved state.

Shared run-edit extraction now converts nested request default models to plain
JSON dictionaries. Missing legacy concept-order defaults previously leaked a
Pydantic object into direct helper->YAML regeneration, producing Python object
tags that `safe_load` refuses. Saved concept values still override central defaults;
JSON/safe-YAML round-trip is tested. No endpoint/request/default changes are made.
The older LR test's U-Net refusal expectation now includes shipped SDXL Chimera.

The focused Iris/shared LR and edited-run tests pass 122 cases. The broader
Iris/LR/concept/default regression passes 666 tests and six subtests. Changed
backend compilation, real route/full/LoRA/arch imports, OpenAPI parsing and the
385-option census check pass with CUDA uninitialized. The census now records
63 bounded CPU reviews, one unused-key notice and 321 pending individual reviews. Existing frontend
number types, capability visibility, factor range and config transport were
statically reviewed. LR decay value and empty-blur default now resolve from the
central training schema; before defaults arrive, a restored explicit value stays
available and an otherwise unset input waits for the schema. No frontend
build/type-check was run. GPU acceptance and
remaining per-option evaluation continue separately.


### Noise coupling and timestep density acceptance

`iris_3b_mnt_test.py` adds 29 bounded CPU cases. Five configured distributions
(uniform, normal, logit-normal, beta, custom) reach the native unshifted index
selection, shift, integer-truncated model time and RGB interpolation. Loss and
parameter gradients match an independent float64-grid native oracle. Endpoint
0/1 draws keep the native final-index clamp. Shared stratification matches the
sampler quantiles; beta falls back to IID, and off/MNT=1 remain inert.

Actual shared full/LoRA runs cover four noise modes, trajectory alpha 0/0.7/1,
three-iteration odd antithetic windows and three applied AdamW updates. Captured
native forward inputs match clean/noise/grid math exactly. Separate anchor and
innovation fixtures verify the intermediate trajectory formula, including its
unit-variance coefficient. Actual full/LoRA optimizer resumes transition from
uniform to logit-normal over three applied MNT updates, retain checkpoint update
position 3, complete at 6 and export the new checkpoint. This does not accept all
morph curves, mixture interpolation, mid-morph resume, accumulation or fused
combinations. Nested adaptive sampling is currently refused for every
architecture by a shared preflight; Iris adaptive support remains ongoing work.

Frontend static review checks optional request types, four noise-mode choices,
alpha range, conditional stratification display and existing request/YAML runner
transport. These controls now resolve MNT count/mode/alpha and stratification
from the central schema, including empty numeric blur. Saved explicit values
remain visible while the schema loads, and unresolved stratification is disabled.
Owner build/type-check and actual-weight GPU acceptance remain pending.

The Iris and shared MNT/stratification/morph/RNG regression passes 590 tests.
New test compilation and real API/full/LoRA/ops/test imports pass with CUDA
uninitialized. The census check records 67 bounded CPU reviews, one unused-key
notice and 317 pending reviews among 385 central defaults. No API schema/default
or backend runtime behavior changed in this acceptance pass.


### Public hybrid initialization execution

Main's committed initialized-export, cancellation job, recipe lineage and training
controls through `cb558ce7` are merged; owner's uncommitted work is excluded.
Iris now binds the shared initialization job to native RGB data-noising and
captured native DPM++ velocity trajectories. It fits only the declared hybrid
modules, preserves floating or packed native weights, excludes held-out items
from fitting, and restores flags, modes, attention callables, topology, residency
and RNG after success/cancellation/failure. The native encoder output is cast to
the model execution dtype; BF16 is covered as well as FP32 and packed formats.

The source preflight checks selected/loaded path, model configuration, exact
native tensor layout and values after loader dtype conversion, no adapters or
existing rewiring, resident ownership and output nonexistence. Official packages
and single/indexed floating/INT8/ConvRot/FP8 sources are accepted. Export streams
the original native weight
payload bytes, rebases raw official names under `transformer.`, appends only fitted
module tensors and preserves initialization lineage/configuration. Source
checksum/identity, module checksum, temporary-file cleanup and no-overwrite
publication are verified. Source selection in job status retains the requested
package path so the UI can use the published artifact from a directory source.

`iris_3b_initialization_job_test.py` has 28 CPU cases covering independent shifted
data-noising input/model-time math, excluded held-out conditioning, captured native
velocity targets, floating/BF16/three packed formats and official package payload
preservation; source identity/preflight refusals; successful/cancelled exclusive
jobs; source/module changes and copy cancellation. A real in-memory dataset and
ASGI HTTP requests cover schema, start/status, saved artifact inspection and
404/409 errors, without starting a server. Existing shared ownership/cancellation
and Iris teacher/artifact tests remain relevant. No official-weight GPU fitting
quality or memory performance is claimed by these tiny cases.

The training editor exposes the initializer for native Iris and Anima. The panel
checks schema support for its actual architecture and shares job progress,
cancellation, error handling and completed-result selection. Inspection exposes
Iris lineage; selection refreshes the model list, selects the artifact, switches
to inherited topology and clears unrelated resume state. API documentation is
updated first and frontend request/response/default/polling/use-result paths are
statically reviewed. Owner build/type-check and running-owner API/GPU acceptance
remain pending.

The broader integration regression exposed a pre-existing Iris probe failure
when Ming initialization inspection handed it a JSON manifest. The architecture
probe now returns non-match for safetensors header errors; direct Iris loading
still raises the strict error. A negative-format test and the real Ming bundle
inspection cases cover this dispatch boundary.

The complete Iris/shared hybrid regression passes 667 tests with 12
CUDA-dependent skips after the dispatch fix. Changed backend compilation and real
API/loader/initializer/trainer imports pass, OpenAPI parses, and CUDA remains
uninitialized. The unchanged 385-option census check passes (67 bounded CPU
reviews, one unused-key notice, 317 pending individual reviews).


| Surface | Current state | Remaining gate |
|---|---|---|
| Official source/license | Vendored, pinned; LICENSE/NOTICE preserved | Continued file-level parity audit |
| Official package / floating loader | CPU and standalone basic GPU txt2img verified against real T2I weights and TE | Broader GPU operations and live API lifecycle |
| Native/shared artifact save/reload | CPU single/sharded; official native BF16 full single-file and all 639 named parameters / optimizer entries restored on GPU | Other formats / topologies / publication and public lifecycle |
| Native/shared velocity training hooks | Public full trainer; CPU math/gradients/MNT/reconstruction/REPA captures and EMA save/resume/export verified | Remaining options and GPU EMA acceptance |
| DPM++ / Euler / Heun sampling | Public pipeline and shared CFG controls CPU verified; basic DPM++ actual-weight GPU txt2img recorded | Euler/Heun/advanced-control GPU and running API lifecycle |
| Img2img / mask / outpaint | CPU fixed-step schedules, image/float-pixel resize filters, pure-noise outpaint initialization and common orchestration/paste verified | Advanced outpaint controls, live API/GPU acceptance |
| Generation LoRA / training adapters | Dense six-family and packed additive CPU lifecycle; official ConvRot rank-8 LoRA GPU updates / strict optimizer continuation / saved-adapter 1024px generation verified | Other algebras / bases / topologies, public lifecycle; packed decomposition refused |
| Native ControlNet generation | Standard/LLLite, RGB/RGBA, all four image HTTP routes, PNG/gallery, malformed-input refusal and failure/recovery CPU verified | Official-weight GPU, live server and owner UI/build acceptance |
| Full / LoRA / ReLoRA / ControlNet training | Public full/LoRA; official floating BF16 full and ConvRot LoRA GPU continuation; gated ReLoRA bundle download/relocated resume CPU verified | Extended ReLoRA / ControlNet GPU, other options / precision / topology and public lifecycle |
| Cache / REPA / loss options / memory options | Four TE modes, content-identified cache, MNT/CFG/accumulation, RGB SNR/Energy/both and REPA hooks CPU verified | Remaining individual options, memory paths and GPU acceptance |
| RGB crop auxiliary loss | L1/MSE/YCbCr-DC/LPIPS, native full/LoRA and L1/MSE/DC hybrid updates/relocated continuation CPU verified; no VAE, crop measured in pixels | Official-weight GPU quality/performance, lower precision, hybrid LPIPS trainer and owner UI/build |
| Resolution curriculum / crop / ordinary bucketing | Native full/LoRA RGB input, phase caches and mid-epoch/boundary continuation CPU verified | Batch>1, multiple-base curriculum, priority/concept/hybrid combinations and actual-weight GPU |
| Shared attention | Native/Flash/Sage/TQ conduit wiring, mask/GQA/mode policy and full/LoRA replay CPU verified | External GPU kernels and owner build |
| INT8 ConvRot / INT8 / FP8 | CPU packed artifacts and actual-weight ConvRot basic GPU txt2img; public GEMM/UI/active-policy metadata; native runtime INT8/E4M3/E5M2 with atomic failure/cancel rollback, repeat generation, export/restore and residual/hybrid CPU acceptance (see runtime quantization audit) | Official-weight DiT/text runtime memory/quality/CUDA acceptance, UI export job and optimized training |
| Depth / restoration | Public dedicated API, shared queue panel and gallery/raw-depth download; CPU ASGI plus official-weight native GPU depth / 9-tile restoration verified | Owner UI/build, live lifecycle/resource acceptance and broader quality / downstream training |
| Iris U-net/hybrid | Public residual/hybrid full/LoRA; native RGB teacher fitting/rollback, public initialization job/publication, lineage, streams, gradients, packed artifacts, train/resume and generation CPU verified | Block swap/partition integration and actual-weight GPU acceptance |
| Iris guidance-target training | All ten shared guidance/null-sigma options wired through Full/LoRA, ordinary/partition paths and schema-backed UI; native sigma, fresh detached text-prefix teacher, global RGB cap, CPU gradients/continuation verified | Official weights/CUDA quality and performance, live REST/browser, owner build/type-check and wider auxiliary/swap/fused combinations |
| Iris partition training | Native/residual/hybrid Full/LoRA region backward, global coordinates, loss oracle, MNT/GAS, checkpoint/resume, API/YAML/runner and UI settings wired; CPU subset verified | Swap/fused/auxiliary combinations, live REST and CUDA/owner UI/quality acceptance |
| Iris global summaries | Public Full/LoRA on native/residual/hybrid; full-module payload ownership, optimizer/save/resume, generation strength/step ranges and rollback, canonical/legacy API/YAML/UI controls; bounded CPU verified | Hybrid structural strength/range restrictions, extended partition combinations, live REST/owner UI and CUDA performance/quality |
| OpenAPI / public defaults / frontend | Image model/default/sampler and generation CFG controls wired; static review | Remaining advanced controls, full operation review; owner build |
| Native VAE training | Non-applicable to VAE-free Iris | Public preflight refusal |

The final table will enumerate each public training option and distinguish
implementation, CPU verification, actual-weight GPU verification and owner UI/build
confirmation. Pending rows are ongoing work, not accepted capability boundaries.

## REPA residual/hybrid acceptance

`iris_3b_repa_test.py` checks rectangular image-only taps before, inside and after
pooling, residual/full hybrid graphs and activation checkpointing against independent
cosine-loss and all-parameter gradient oracles (16 cases). Eighteen actual CPU full
or residual-LoRA runs verify projector optimizer ownership/LR, sidecar saves and
explicit/`latest` optimizer continuation across three tap depths. The frozen teacher
is an offline test encoder; real SigLIP2/tagger and official-weight GPU acceptance
remain pending. Pixel targets are supported; the SDXL latent-stem target is refused.

Resume now reads the adapter checkpoint's projector rather than the native base's
sidecar. Model checkpoint discovery excludes `.repa.safetensors` so `latest` cannot
select a projector as a denoiser. Iris resolves `latest` before reading topology.

Verification: Iris plus shared REPA/checkpoint regression passed 691 tests; the
final LoRA-only resume guard was then rechecked by all 38 Iris REPA cases. Changed
Python files compile and real API/trainer imports leave CUDA uninitialized. Frontend
static review covers capability visibility, API request fields, central-default
fallbacks, explicit zero preservation and SDXL-only latent-stem selection. Owner
frontend build/type-check and real-teacher/GPU acceptance are pending.

## Shared scheduler and optimizer options

`iris_3b_scheduler_test.py` runs all nine selectable scheduler names (including
the warmup alias) through actual Iris full/LoRA training, accumulation widths 1/2
and global/unet-component schedules. The group override runs use layer decay
with three groups. An independent scalar oracle checks warmup, floors, plateau,
WSD linear decay, REX and annealed cosine cycles after every scheduler advance;
midrun checkpoint resume preserves the same-total position and optimizer state.
AdamW FP32 groups carry the supplied betas, epsilon and weight decay. Every
clipping call is compared with an independent concatenated FP64 gradient norm
and all scaled gradient tensors. Retaining three optimizer saves keeps the
intermediate resume state. Eighteen request/YAML/edit cases preserve every
setting, including the public-to-runner warmup alias and group schedule mapping.

The frontend LR controls and blur resets now read central API defaults. Missing
values defer controls/preview; explicit zeros survive. Static review covers the
preview's debounce/cancellation/error path and saved-run overrides. Owner build
and type-check, actual-weight GPU, other optimizers, runtime retarget commands
and optimizer-reset rewarmup combinations remain pending.

Verification: all 90 Iris scheduler/optimizer/serialization cases plus the shared
scheduler vocabulary and group/depth suites passed (280 tests). The new test
module compiles; real trainer/API imports left CUDA uninitialized. The 385-row
option census passes regeneration checks: 89 bounded CPU reviews, one explicit
unused-option notice and 295 options still awaiting individual assessment.

## Main synchronization: native Ming initialization

Merged main through `847c5954` (native Ming Design/Layer initialization jobs and
indexed-shard export). Shared dispatch/schema now retains Anima, Qwen, Ming and
Iris; package output is used by Qwen/Ming, standalone output by Anima/Iris. The
Iris RGB teacher, packed-source and native restoration paths remain intact.
All 56 Iris/shared/Ming initialization/export/job tests passed. Changed Python
files compile and real API/initialization imports leave CUDA uninitialized; the
OpenAPI parses. Frontend static review covers schema-driven visibility, the
package/file output distinction and existing job ownership/cancel/result paths.
Owner UI/build and official-weight Iris GPU acceptance remain pending.

## Indexed Iris hybrid initialization

Public initialization now accepts SushiUI `.safetensors.index.json` sources, in
addition to single files and official packages. Index mappings must name adjacent
shards with exactly their declared tensor keys and matching native metadata.
Duplicate JSON keys, missing shards, path escapes and metadata/layout disagreement
are refused before fitting. Source identity binds the index and every shard in
sorted filename order using length-prefixed names and per-file SHA-256; single
file identity remains its ordinary SHA-256 for existing lineage compatibility.

Publication copies each shard's native payload bytes in order, adjusts tensor
offsets in the new header and appends fitted modules. It writes one standalone
checkpoint beside the index and never overwrites a destination. Index reads are
bounded to 16 MiB, native payload copies to 8 MiB chunks; only fitted module
tensors are materialized for export. Source checksums/identities are checked
before atomic publication, and cancellation/failure removes the temporary file.

`iris_3b_sharded_initialization_test.py` has 15 CPU cases: FP32/BF16/INT8/ConvRot/FP8
preflight, fitting, native payload byte comparison, strict lineage reload and
finite hybrid forwards matching the fitted model; malformed sources, index/shard
changes after fitting, cancellation during header verification and completed/copy-cancelled
exclusive jobs. An export
guard fails if any native tensor is materialized. Native model/RNG restoration
and original source bytes are verified. Actual-weight GPU and owner UI/build
acceptance remain pending. The panel explains indexed input/standalone output
and the required external text-encoder assets.

Verification: all Iris initialization/lineage tests and shared/Ming job/export
regressions passed (86 tests). Changed Python files compile, real API/initializer
imports leave CUDA uninitialized, OpenAPI parses and the option census passes.
Frontend static review confirms existing schema visibility, selected-index job
ownership, cancellation/error display and result selection; owner build/type-check
remains pending.

### Image controls acceptance

Iris now consumes `img2img_fix_steps` from the central generation defaults.
Fixed mode expands the native shifted schedule and takes the requested number
of final steps; disabled mode retains the previous native schedule truncation.
Strength zero returns the resized source without a model evaluation. The source
and mask remain in RGB pixel space.

`resize_mode=image` resizes RGB bytes before normalization. `latent` is the shared
API spelling for channel-wise float-pixel filtering in Iris, displayed as
“Resize Pixels (float)” in the img2img/inpaint panels. Both modes implement true
Pillow Lanczos, bicubic, bilinear and nearest filters. No VAE is involved.
Outpaint full strength starts generated pixels from pure seeded noise; guided
lower strength retains the noised canvas. The common outpaint path still owns
canvas placement, outward mask blur and final seam/paste policies.

`iris_3b_image_controls_test.py` verifies 48 CPU cases: independent resize and
schedule/input oracles, all three samplers, partial strength endpoints,
cancellation, pure-noise initialization, and actual common outpaint/inpaint
orchestration across blur/strength combinations. Exact preserved-rectangle
assertions explicitly disable paste feathering; the common default feather
policy intentionally blends its boundary. Advanced outpaint controls and real
GPU images remain pending. Frontend contracts/default fallback and labels were
reviewed statically; the owner still runs build/type-check.

### Checkpoint option acceptance

The shared trainer now honors epoch save units at actual completed batch passes.
All four image-training runner branches pass the epoch interval explicitly;
nominal item-count conversion is retained only as a diagnostic estimate.
Iris full/LoRA CPU runs verify 3 batches over 4 epochs with MNT 1/2, step versus
epoch intervals, final-save deduplication, weight retention 3, optimizer retention
1, run-name/state pairing and finite exported tensors. Two additional runs
verify final saves before the first epoch interval and midway through a later
pass. Full output is BF16;
LoRA follows its own FP32 adapter dtype rather than `output_dtype`. These are
bounded CPU receipts, not live API, GPU or changing-dataset resume acceptance.
The training panel now explains completed-epoch semantics and sources the edited
save control defaults from the schema. Owner build/type-check remains pending.

### Normalized attention guidance

Iris generation and training previews now consume all six existing NAG controls.
The per-forward attention route applies the shared L2 normalization/blend to
image tokens after joint attention and before native gates/projection. Text
outputs and the CFG unconditional branch remain unchanged; the guided image
attention is written to both positive and NAG-negative groups. Text adapter and
PiT self-attention retain their native operation. The instance-local override
restores previous routes even if an attention operation raises.

`nag_sigma_end` uses the noise-to-signal ratio `s/(1-s)` of the native flow level,
matching the shared sigma interpretation; zero keeps NAG active throughout.
Blank NAG negative prompt uses the operation's negative prompt. NAG off,
alpha zero and scale one skip extra conditioning/model batches. The original
sampler remains bit-exact when NAG is disabled.

CPU receipts cover the independent attention-output formula, CFG on/off across
three samplers, cutoff values, nested routing and errors, actual full/LoRA Heun
previews, YAML/runner controls, and residual/hybrid topology retention. Related
regression: 209 cases, plus three rewired/error cases. Actual-weight GPU,
external-kernel NAG acceptance remain pending. Packed CPU acceptance is recorded
below. Four image
panels now source NAG numeric fallbacks from central defaults and preserve zero
values; the capability response exposes NAG and all training-preview fields.
The training panel explains Iris cutoff units; owner build/type-check is pending.

### Packed NAG and upstream hybrid adapter payloads

Main through `cd621bf7` is merged into the Iris worktree. It adds complete
auxiliary-module payloads and request-session restoration for hybrid adapters,
plus owner's real Ming Design/Layer initialization receipts. Those receipts do
not establish Iris GPU acceptance. The subsequent integration below enables Iris
hybrid adapter training/generation through the shared structural payload contract.

`iris_3b_packed_nag_test.py` covers INT8, INT8 ConvRot and FP8 across Euler,
Heun and DPM++ with CFG 1/3: 18 FP32 CPU cases on the 256-wide native fixture.
Both normal packed execution and the pinned dequant function used by trained
adapters produce finite samples. Pinned execution is compared with a model
materialized from the same packed basis (`rtol=5e-5`, `atol=5e-6`). Packed tensor
bytes survive save/reload exactly and sampling leaves source bytes unchanged.
Pinned reload uses `rtol=2e-6`, `atol=2e-7`.

Normal ConvRot execution also quantizes activations and is a different function
from floating materialization. Its normal save/reload sample comparison uses
an explicit absolute CPU bound of .001 (0.1275 of one RGB byte level); normal
INT8/FP8 use `rtol=2e-6`, `atol=2e-7`. A ConvRot Heun case exceeded the latter
strict bound by about 5.2e-5, so normal ConvRot samples are not claimed bit-exact.
The cause of that numerical difference remains uncharacterized. These bounded
fixture receipts do not prove real-weight GPU quality or external kernel parity.


### Hybrid adapter training and generation

Main through `3b4b49d9` is merged. Iris excludes `rewiring_modules` from low-rank
linear targets and registers the complete learned spatial/skip module once through
shared `FullModulePayload`. The optimizer owns its floating parameters alongside
LoRA/LoHa/LoKr or dense DoRA branches. Artifacts carry exact structural scope,
topology and initialization lineage; the structural payload has no alpha tensor.
Resume restores topology before adapter injection and rejects incomplete or
non-finite tensors before copying weights. Generation prepares a structural
replacement, installs it under the adapter session, and restores original module
identity, topology and provenance on normal completion or cancellation. Structural
payload owners require strength one and the complete denoising interval.

The training frontend now permits validated hybrid drafts with LoRA as well as
full training, while preserving draft/path validation and model-switch invalidation.
The shared editor describes complete structural checkpoint ownership. Static UI/API
review is complete for these paths; owner build/type-check and GPU acceptance remain
pending. CPU tests use genuinely teacher-fitted Iris fixtures, exercise all four
adapter pairs on native and inherited hybrid bases, and cover structural optimizer
ownership/update, frozen base preservation, save/resume, inference restoration,
malformed tensors and unsupported structural strength/scheduling. Actual shared
trainer dataset continuation covers explicit and latest checkpoint selection.

The combined Iris LoRA/rewiring and shared hybrid training/payload regression passes
124 tests with 8 architecture capability skips. Changed backend files pass
`py_compile` and real imports with CUDA initialization stubbed; the CUDA context
remains uninitialized. The exhaustive option census remains 385 entries: 98 CPU
partial receipts, 286 individually unassessed options and one shared unused-option
notice. This phase expands hybrid acceptance without declaring the remaining
training option audit complete.


### Dense DoHa / DoKr option acceptance

Iris now enables all six pairs in the two authoritative adapter capability rows.
DoHa and DoKr use the shared weight-decomposition epilogue over native Iris Linear
targets. The architecture owns target discovery; no duplicate algebra or vendor
patch was introduced. Packed INT8/ConvRot/FP8 bases refuse all three decomposed
families before pinning dequantization or changing the module tree.

CPU acceptance compares every discovered target with the independent dense
Hadamard/Kronecker and row-magnitude oracle at strengths 0, .35, 1 and -.4.
Native trainer and teacher-fitted hybrid round trips include both new pairs:
updates, frozen base ownership, save, exact resume, generation stacking and
cancellation restoration. Real dataset continuation covers both new pairs on
native bases; the hybrid shared dataset receipt is ordinary LoRA. API-to-YAML/runner preserves
all six pairs and the public capability payload advertises the same generation
and training sets. The combined Iris and shared algebra regression passes 309
tests. Backend compilation and real imports complete without a CUDA context.

Static review of `LoRASelector`, API family types and training capability helpers
confirms that DoHa/DoKr are offered through the served capability set. Training
adapter initial values and numeric blur resets now use schema defaults, and the
five duplicate defaults were removed from the local definitions file. Owner
frontend build/type-check and official-weight GPU acceptance remain pending.
Rank/alpha acceptance here is the bounded FP32 4/6 fixture, not every custom
adapter option or dtype combination.


### ReLoRA merged-base artifact foundation (public training still gated)

The shared ReLoRA trainer cannot resume after any merge because its original
artifact contains adapters without the changed base. Iris now writes an ordinary
native floating base companion alongside each ReLoRA adapter checkpoint, including
pre-merge recovery checkpoints. Export temporarily unwraps low-rank targets and
restores the same wrapper objects even on write failure. The reference records a
sibling filename, whole-file SHA-256, step/epoch and completed merge count. Loading
rejects malformed records, path escape, missing files, changed bytes and inconsistent
metadata. Generation requires the recorded companion base; selecting an ordinary
unmerged base refuses before injection. The normal loader records companion identity.

Checkpoint listing excludes the reserved `_relora_base.safetensors` companion suffix,
and checkpoint membership rotates the base together with its adapter. Exact numeric
latest resolution continues to choose adapter checkpoints rather than companions.
CPU forced-internal ReLoRA training at interval one verifies three step-unit and two
epoch-unit merges over three updates. Loading each final base+adapter reproduces the
live model, and export failure restores wrapper ownership. These receipts are obtained
by bypassing the public architecture refusal **only inside tests**.

Public ReLoRA remains refused and the frontend reflects that capability. Remaining
required work includes extended EMA/fused/streamed memory integration
and actual-weight GPU
acceptance. Existing LoRA/shared retention regression and this foundation pass 93 CPU
tests; changed backend compilation and imports leave CUDA uninitialized. This is an
artifact foundation, not a claim of completed public ReLoRA support.


### ReLoRA merged-base continuation (public training still gated)

Iris selects and verifies the recorded companion before loading the model or text
encoder. Training-state merge counters must agree with the adapter/base record.
Ordinary LoRA resume also refuses a ReLoRA adapter against the wrong base. Text
encoder lookup retains the originally selected package location.

ReLoRA state records the CPU/device random streams and the last optimizer reset.
The streams restore at the resumed batch boundary, after setup has consumed its
own random draws. An empty optimizer state is accepted only when an exact full-reset
receipt, step filename, optimizer class and parameter names agree; other empty
states follow the shared refusal path. This prevents a legitimate reset from
starting an extra warmup. Epoch merges now recognize the first optimizer update
when gradient accumulation delays it beyond the first batch.

The CPU fixture resumes at steps four and six through native/residual topology,
step/epoch merge periods, and accumulation one/two. It compares random streams,
inputs, learning rates, scheduler position, merge counts and weights against an
uninterrupted run. FP32 weights use absolute tolerance 1e-7 and scalar losses two FP32 epsilons;
this is not a bitwise claim (observed differences include 7.45e-9 in a
post-merge weight and 1.19e-7 in a resumed residual-model loss). Corrupt
counter/reset/random records refuse before text encoder construction. Tests still
bypass only the public capability gate. Public training UI continues
to reflect that gate; extended
EMA/fused/offload, MNT and actual-weight GPU acceptance remain pending.

Continuation/reset-receipt tests pass 21 CPU cases; the accompanying artifact,
LR-schedule, ordinary-LoRA, checkpoint-option, interrupted-save and retention
regressions pass 128 cases. Backend compilation and real imports leave CUDA
uninitialized. Frontend static review confirms training method refusal reads
`training_unsupported` from the served capability table; owner build/typecheck
remains pending.


### ReLoRA recovery generation retention

New Iris pre-merge exports live under `relora_premerge/`. They are independently
ordered by step/merge number and use the configured checkpoint keep count (zero
keeps all). Their base companions rotate as a pair. Recovery exports no longer
compete with ordinary checkpoints, appear as latest resume candidates, or cause
same-step DB/EMA cleanup. Recovery pruning waits for a known complete checkpoint
bundle at or beyond the newest recovery step; orphan companion cleanup obeys the
same gate. Unknown filenames are preserved.

Three real tiny ReLoRA runs with keep counts zero/one/two verify the latest normal
adapter, base, optimizer and state survive; complete recovery pairs are retained
and old pairs removed together. Incomplete bundle progress preserves recovery
files. These three cases and 35 shared ReLoRA schedule cases pass after the final
retention change; earlier resume/artifact/interrupted-save/space regressions also
passed. Public ReLoRA remains gated: extended EMA,
fused/offload, MNT and real-weight GPU acceptance are still separate requirements.

Owner main through `506344c7` is merged into this worktree. Its Qwen hybrid
partition context and Anima codec/quality evidence are retained; Qwen partition
plus Iris hybrid-adapter regressions pass 25 CPU cases and changed backend modules
compile/import without CUDA initialization. Anima compute improvements do not
prove quality recovery. Iris operates in RGB without a VAE, so codec-swap results
are not Iris acceptance evidence. Owner frontend build/typecheck remains pending.


### ReLoRA complete save publication and ordinary failure rollback

Periodic/final and interrupted Iris ReLoRA saves now stage the native base,
adapter, training state and optimizer together in an owned directory on the same
volume. A strict, versioned `_relora_bundle.json` inventories sibling members and
whole-file SHA-256 values. Configured EMA and REPA sidecars are mandatory. A missing
or changed member refuses resume before model loading. Extra filenames and path
escape refuse. Recovery generation exports remain independent base/adapter pairs,
not optimizer-resumable training bundles.

Publication backs up overwritten members, installs the new set, then installs its
manifest last. Ordinary stage/publication failures restore previous bytes. If OS
errors also prevent rollback, surviving backups are retained at the reported
transaction path. This is not power-loss atomicity. Automatic process-exit recovery is described below. Incomplete saves do not trigger independent state/optimizer rewrites
through the emergency handler. A successful save registers the final adapter path
in the DB and marks the complete stages; the base/manifest cannot become the DB's
primary checkpoint by unordered path selection.

Interrupted saves use the last completed batch's epoch/position, not the next
unprocessed batch. A real stop-flag run resumes step three and completes step four.
The first-save estimate includes the dense base; later estimates count every
manifest member, including configured EMA weights/state. Recovery/export IO and
large-weight hashing latency have not been measured here.

The new bundle tests cover failures in weights/state/optimizer/EMA writes and
adapter/base/manifest publication, successful same-step overwrite, corrupted or
missing members, retained backups after failed rollback, EMA inventory/stale-member
removal, space accounting and stop/resume. Combined with the existing native/
residual continuation, retention, ordinary LoRA, shared LR, DB, interruption and
space tests, 178 CPU cases pass. Backend compilation and real imports leave CUDA
uninitialized. Public ReLoRA stays gated for extended
EMA/fused/offload/MNT/REPA/real-weight GPU acceptance; frontend continues to read
that refusal from the served capability table. Owner build/typecheck is pending.


### ReLoRA recovery after abrupt process exit

Each owned save transaction has a flushed, atomically replaced journal recording
its creator PID, adapter name, publication plan and original byte identities.
Windows process checks use read-only process handles. An active writer is left
untouched and prevents a second save/resume against that output. Failed transactions
and transactions whose creator exited are eligible for recovery before the next
save or resume selection.

Recovery verifies sibling paths, strict inventories and hashes before changing
files. A complete published new manifest wins; otherwise proven original members
are restored and the old manifest is installed last. A first save interrupted
before commit leaves no new checkpoint. Changed/missing backups or unknown files
refuse and remain on disk. Restoration can be repeated after another interruption.
Transaction cleanup checks the resolved owned directory before recursive removal.
An empty pre-journal transaction is removed only after its creator has exited.
These guarantees cover abrupt process exit, not storage-device/power failure.

Real venv child processes exit without Python unwinding at seven publication
boundaries. Tests verify exact old bytes or a complete committed new bundle,
first-publication absence/commit, live-writer exclusion, invalid journal retention,
changed backup refusal, constructor recovery before latest selection and a second
abrupt exit during restoration itself. Recovery,
bundle, native/residual continuation and retention suites pass 65 CPU cases.
Compilation and real imports leave CUDA uninitialized.

Static monitor review identified a remaining delivery gap: checkpoint download
currently serves one file, so Iris ReLoRA needs bundle export to retain its base
and resume sidecars. Public training remains gated for that and extended EMA,
fused/offload, MNT, REPA and actual-weight GPU acceptance; owner frontend
build/typecheck remains pending.


## Release license reconfirmation

The official [Iris model card](https://huggingface.co/speridlabs/iris-3b)
declares Apache-2.0 for the released weights. The
[code LICENSE](https://github.com/speridlabs/iris-3b/blob/a8d15239dea469aba042cfa56ca3bb4e450d5ebc/LICENSE)
is Apache License 2.0. The external
[Qwen3-VL-4B-Instruct model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
also declares Apache-2.0. The downloaded original package and vendored code
retain LICENSE/NOTICE; the ConvRot derivative retains its provenance and the
original floating checkpoint. Verification date: 2026-10-10.

## Actual-weight standalone GPU generation

The bounded receipt is recorded in
[IRIS_3B_GPU_GENERATION_2026_10.md](../audits/IRIS_3B_GPU_GENERATION_2026_10.md).
It uses the production Iris mixin and local actual Qwen3-VL encoder in a separate
process, leaving the owner's running backend and selected model untouched.
The native 1024px, 100-step, CFG-3 DPM++ image visibly follows the fox/snow
prompt. The 256px four-step smoke images have severe grid artifacts and are
functional execution receipts only. These observations do not validate all
prompts, sampling controls, external attention kernels, training, adapters or
residual/hybrid GPU quality. They supersede earlier blanket GPU-pending statements
only for the explicitly recorded basic txt2img cases.

The owner's main was also read through `d55585f2`. The later Anima experiments
still decline a quality/default acceptance: conditional/null difference errors
remain and CFG amplifies them. These results cannot establish Iris hybrid
quality. No owner preset or run was changed; these latest documentary experiments
have not yet been merged into this branch, whose previous owner merge is
`506344c7`.


## Complete bundle download and relocated continuation

GET `/training/runs/{run_id}/checkpoints/{checkpoint_filename}` now exports
Iris ReLoRA adapter selections as an uncompressed ZIP64 archive containing the
exact manifest inventory and manifest. EMA adapter selections resolve the same
primary bundle. Export validates the complete bundle, hashes each member while
copying, and checks that the manifest bytes did not change. Incomplete or changed
bundles return 409; ordinary files remain single-file downloads and nested VAE
checkpoint directories remain ZIP downloads. Archive work runs in a worker
thread; successful responses and normal failures remove their owned temporary
directory. Resolved containment replaces the previous sibling-prefix check.

Downloaded bundles can be moved to a renamed folder and resumed into another
output folder. Iris ReLoRA state/optimizer/EMA reads use the validated checkpoint's
parent and saved prefix for that step; the new run's name and output directory
are restored before further saving. Tests exercise HTTP extraction, the next
training update and a new complete save, with EMA on/off and both same/different
output folders. Source files remain unchanged when export fails. This is bounded
CPU continuation, not extended EMA numerics or actual-weight ReLoRA GPU acceptance.

Frontend static review: CheckpointList uses the axios-owned `/api/v1` URL builder
and a native anchor, preserving browser streaming/cancellation without retaining
a multi-GB Blob in JS. The response owns its download filename and ZIP format;
HTTP errors remain visible in the opened browser tab. Step/epoch labels accept
hyphens and underscores and display step zero correctly. No new application
loading state or client-side full-file buffering was introduced. Owner build,
type-check and live browser download acceptance remain pending. Disconnect during
archive preparation and large real-weight ZIP/disk-capacity acceptance remain
unverified; REST idle status is not a GPU/external-job lock.

ReLoRA's public gate remains closed for extended EMA/fused/offload/MNT/REPA and
actual-weight GPU acceptance. Bundle delivery is no longer its stated blocker.


Verification receipt for this change: the download/bundle/continuation group passed
63 CPU cases and skipped two Windows symlink-creation cases; the strengthened
download/recovery/retention/capability group passed 49 and skipped the same two.
The groups overlap in 19 passing download cases (93 unique passing cases total).
The relocated EMA cases assert a successful shadow-state load and the next EMA
counter, while native/residual continuation regression retains its existing
weight/loss tolerances. Imports and compilation of all changed backend files and
OpenAPI parsing pass with CUDA uninitialized. The census remains 102 partial CPU
reviews, 282 pending individual reviews and one shared unused-key notice; this
bundle change does not broaden those per-option claims.


## Epoch-dynamic RGB crop and bucket planning

Iris full/LoRA now use the shared crop planner: each image/epoch selects a
full-image or constrained crop window and a largest-fitting or smaller bucket.
The planner and bucket grid use the loaded architecture's pixel alignment
(16 for release Iris). Planned windows reach the existing PIL crop/resize path
before Iris RGB normalization. Dynamic crops force on-the-fly encoding; fixed
pixel/latent caches cannot represent changing windows. Bucketing is required.
Invalid zero-sized bucket candidates after alignment are excluded, with an
explicit error if the requested resolution admits no positive candidate.

The native and LoRA CPU fixtures use patch 16 and nonuniform RGB images.
The four presentation quadrants, explicit/derived crop seed, actual weight
updates, intermediate checkpoint restoration and exact resumed RGB inputs are
verified. Separate planner cases cover both aspect/position/smaller-bucket modes,
all three full-image positions, deterministic RNG isolation and small-source
fallback. Inputs match an independent PIL crop/resize oracle within 2e-7.
Training fixtures use source 128×96, base grids 32/64, probabilities 0/1, area
ratio .8 and source minimum 64; planner cases use source 211×157 and grids
128/256. These are functional bounds, not actual-weight GPU performance or all
augmentation combinations. Priority/concept training, changed datasets, random
multi-resolution mode and crop-related resolution curriculum combinations remain
separate acceptance work. Fixtures restore original source dimensions before
resume, matching the real dataset reload contract.

API/YAML/edit round trips preserve explicit crop values and resolve omitted
values from `TRAINING_DEFAULTS`. The frontend shows the controls for Iris, uses
schema-owned defaults, and submits the switch only for supported architectures
with bucketing enabled. Its Iris text describes RGB inputs; SDXL micro-conditioning
is not presented as an Iris feature. The selector is still preserved in the plan
fingerprint, but changing it does not change Iris's cropped pixels or model
inputs. Owner build/type-check and live UI acceptance remain pending.

Verification: 214 CPU tests passed across Iris crop training, batch-loop alignment,
non-bucket epoch alignment, resume bookkeeping and temporal bucketing. The shared
non-bucket test fixture now delegates the existing bucket-metadata helper used by
its caption-sync method. Changed backend modules passed compilation and guarded
real imports without initializing CUDA. The option census records 113 CPU-partial,
270 unassessed, one static/model-input-inapplicable and one shared-unused entry
(out of 385); these counts do not imply complete option or GPU acceptance.

### Ordinary RGB bucketing and Python augmentation RNG continuation

`enable_bucketing`, `base_resolutions`, `bucket_strategy` and
`multi_resolution_mode` reach the shared Iris training path. The bounded CPU
matrix uses native patch-16 full and LoRA training, resize/center crop/random
crop, max/random resolution assignment, four 128×96 nonuniform RGB sources,
base grids 32/64, seed 23, batch size one and eight steps. An independent PIL
oracle checks the actual normalized RGB inputs. Resume at steps two and four
must reproduce every remaining input exactly. Random resolution assignment is
performed at setup and may select the same resolution for all images; it is
not a per-epoch resampling contract. Seed 17 with four items exercised that
valid all-largest case; seed 23 exercises both grids.

This uncovered an Iris random-crop continuation defect: the checkpoint retained
the epoch shuffle RNG but discarded the live augmentation RNG. Iris state JSON
now includes `iris_step_python_random_state`; the ordinary unchanged-dataset
resume path restores it after replaying and slicing the batch list. Older
checkpoints without the field retain their previous behavior. This is an RGB
input continuation guarantee, not a claim of identical final training weights
or complete Torch/CUDA RNG restoration. Changed datasets and concept ledger
paths are not included in this receipt. Other architectures are unchanged.

API-to-YAML bucketing fallbacks now read `TRAINING_DEFAULTS`. Frontend bucket
fallbacks read the served schema, and the random-mode explanation describes
independent selection and the small-dataset case. Static review checked API field
names, disabling bucketing, resolution collapse, and the existing crop gate;
owner build/type-check and runtime UI verification remain pending. Fixed RGB
caches, batch sizes greater than one and priority/concept/curriculum combinations
remain outside the new matrix.

Owner main was inspected through `8483e928`: fresh hybrid initialization versus
native/legacy at a 240-second model-compute budget is documentary Anima evidence.
It reports no consistent advantage over legacy and does not accept a new quality
default. Iris has no VAE; the codec-swap measurements and Anima quality receipts
do not establish Iris acceptance. No owner-main files were changed.

Verification: 105 CPU cases passed across the 28 new ordinary-bucketing cases,
45 epoch-dynamic crop cases, resume bookkeeping and Iris ReLoRA continuation.
Changed backend modules and the new test passed `py_compile` and real imports;
CUDA remained uninitialized. The regenerated census has 117 CPU-partial,
266 unassessed, one static/model-input-inapplicable and one shared-unused entry
among 385 defaults. Frontend build/type-check remains owner-run.

### RGB resolution curriculum, caches and continuation

`iris_3b_curriculum_test.py` exercises real shared full/LoRA trainers with native
patch-16 backbones, two nonuniform 192×192 RGB sources, base 128, scale .5,
one requested warmup step, batch size one and two epochs/four steps. The switch
rounds up to the first epoch's two-step boundary. Sixteen runs cover bucketing
on/off, RGB `swap_onthefly`/`pre_encoded_cache`, and resume at steps one/two.
Captured clean RGB tensors at the real `iris_3b_ops.train_step` boundary are
checked against independent PIL resizing, with shapes 64,64,128,128. Continuation
inputs match the corresponding uninterrupted tensors exactly. Both warmup and
normal image caches are populated before training in precache mode; a phase
switch does not reuse pixels from the wrong grid.

Ten additional full/LoRA runs cover disabled curriculum, zero warmup steps,
scale .9 snapping back to base 128, warmup longer than the complete run, and
active full-image epoch crop planning. Crop planning explicitly takes precedence
and disables the curriculum. This boundary is reflected in OpenAPI and the UI;
the frontend warning is limited to an active SDXL/Iris crop configuration with
bucketing enabled. API/YAML omitted and explicit curriculum values are checked
against the central defaults. Backend and UI fallbacks now read those defaults.

These receipts establish RGB data-pipeline and resume-input behavior. They do
not establish identical final weights, actual-weight GPU training, multiple-base
or random curriculum, batch sizes greater than one, priority/concept combinations,
or hybrid graph acceptance. Frontend review covers schema names, default source,
edit values and warning conditions; owner build/type-check and UI acceptance
remain pending.

Verification: 79 CPU cases passed across 28 curriculum cases, 28 ordinary
bucketing cases, non-bucket epoch alignment and resume bookkeeping. Changed
backend modules and the new test passed compilation and real imports with CUDA
uninitialized. Census: 120 CPU-partial, 263 unassessed, one static/model-input-
inapplicable and one shared-unused entry out of 385 defaults.

### Dedicated downstream packages and native runtime

`core/models/iris_3b/downstream.py` introduces local-only preflight and a dedicated
runtime for official depth and restoration exports. A local package must contain
config, model and empty-prompt safetensors; its task must match the requested
operation. Preflight checks the full expected model key/shape inventory on meta,
floating weight dtypes, finite prompt geometry and a nonempty binary mask.
Restoration also validates sigma and patch-aligned tile settings. The actual
`<PRIVATE_PATH>` and `upscaler` packages passed this CPU/header/prompt
inspection; their full model tensors were not loaded or inferred for this receipt.
No remote download fallback is available in the new wrapper.

T2I inspection now rejects any declared downstream `task`. Restoration shares
ordinary Iris backbone weight keys and previously could pass the T2I inspection,
which would apply the wrong denoising contract. The dedicated runtime retains
upstream `DepthPredictor`/`Restorer` math and frozen empty-prompt conditioning;
no text encoder is loaded. Depth returns the float relative-log-depth array plus
its upstream percentile colorization. Restoration returns the native RGB image,
including overlap fusion and optional wavelet color correction.

The runner supplies shared attention selection, tile progress, cancellation
before/after model work, and CPU offload in `finally`. Restoration checks each raw
floating tile for nonfinite values before the native clamp; depth checks the raw
returned array. This does not certify the entire restoration fusion/color-fix
floating pipeline against overflow. Callback failure and reentrant operation
refusal release runtime ownership and leave the model reusable. Cancellation
cannot interrupt an individual model forward; it is observed between forwards.

`iris_3b_downstream_test.py` checks depth native parity at max-side 0/8/16,
restoration parity for three small square/rectangular inputs × scales 1/2 ×
color-fix on/off, tile progress completion, cancellation, nonfinite predictions,
callback/reentrant cleanup, wrong-task/T2I refusal, malformed prompts and weights,
invalid restoration settings and missing-local-package no-network behavior.
These use tiny patch-4 CPU fixtures, not official-weight GPU acceptance.
Public operation routing, REST contracts/defaults, frontend controls and persisted
raw-depth downloads are the next integration steps; this runtime is not yet a
user-facing shipped operation. Existing generation/training registries are unchanged.

Verification: 47 CPU cases passed across dedicated downstream, native artifact/flow
and production T2I pipeline tests. Changed backend files passed compilation and
real imports with CUDA uninitialized. Vendored upstream files were not modified.

### Public downstream API, shared queue and raw-depth delivery

`POST /api/v1/generate/iris-downstream` accepts an uploaded image, required local
task package path, task, depth max-side, restoration scale/color correction/input
budgets and shared attention selection. Defaults live in `IRIS_DOWNSTREAM_DEFAULTS`
in `param_defaults.py`, served by `/schema/iris-downstream-defaults`; OpenAPI is
updated for multipart inputs, defaults, bounds, result and error contracts.
The operation uses `start_generation`, the coordinated generation slot and the
context-preserving executor. `/cancel` is honored before model load and between
forwards. Cancellation of the awaiting task shields and drains its worker before
releasing the GPU slot. This code path is present; real client disconnect and
GPU/train coordination are not yet accepted by a runtime receipt.

No selected T2I model is required or replaced. The dedicated model loads on CPU,
runs on the configured pipeline device and is offloaded/released after its work.
Restoration input budgets only downscale; original/effective/output dimensions
and original source hash are persisted. A resize emits `iris_input_budget`.
The frozen task model and empty prompt run independently of T2I LoRA or CFG.

Each result is saved as a unique gallery PNG with full Sushi parameters. Depth
also publishes a float32 `.depth.npy` beside it, and
`GET /api/v1/images/{image_id}/iris-depth` requires an Iris depth gallery record
and a resolved path inside the outputs directory. Publication errors before DB
commit remove this request's owned PNG/NumPy files. Committed records retain
their artifacts; thumbnail failure produces a warning. NumPy downloads are
relative log depth, not metric depth.

The new Iris depth/restore tab uses the global generation queue, including its
no-loaded-model dispatch path, persistent-in-session result ownership, shared
progress and non-modal failures. Queue payloads explicitly include all request
fields and the uploaded image. Panel defaults come from the server; saved local settings are overlaid by type,
and task changes clear the package path. FileReader ownership prevents stale/unmounted uploads
from updating state. Output image and raw depth download links are available in
the panel; the gallery detail also offers the raw-depth link after navigation.

Static frontend review covered API form names/default source, queue claim/dispatch
and panel ownership, tab deep links, upload lifetime, cancellation and failure
handling, unmount/remount result visibility and gallery downloads. Owner build,
type-check, actual browser operation, large requests, and official-weight GPU
inference remain separate pending gates. CPU HTTP tests use real tiny native
models and an isolated SQLite gallery, with the GPU coordination slot stubbed;
they do not establish actual GPU scheduling or training pause behavior.

Verification: 52 CPU tests passed across downstream ASGI routes, native runtime
and the existing T2I production pipeline. The new HTTP cases exercise real tiny
native models, SQLite gallery persistence, exact float32 depth download shape,
invalid form/image/package errors, cancellation before load and during tiles,
failed DB publication cleanup, input-budget resize provenance/warnings and
absolute/relative traversal refusal. A blocked CPU worker fixture verifies that
awaiting-task cancellation keeps the coordinated slot and generation reservation
until the worker ends, then releases both; physical GPU behavior is not inferred.
Changed backend files passed compilation and real imports without initializing
CUDA. The owner backend was not restarted or changed. Owner UI/build and actual
weight GPU downstream inference remain pending.


### Official downstream GPU inference and autocast correction

Official depth and upscaler packages now pass standalone production-runtime GPU
inference on the accepted 1024px fox image. Depth emits finite 1024px float32
relative log depth and its colorized PNG. Restoration applies the central input
budget to 512px, runs nine overlapping 1024px tile forwards and publishes 2048px
with native color correction. All raw predictions are finite before clamp.
Evidence and limits: `docs/audits/IRIS_3B_GPU_DOWNSTREAM_2026_10.md`.

The first physical depth run exposed mixed Q/K/V dtype under FP32 weights and
BF16 autocast. The Iris instance-local conduit now reproduces native SDPA's
eligible-input autocast before shared validation. CPU native/routed forward and
backward comparisons cover FP16/BF16; external backends receive half inputs in
mocked tests. This does not close actual Flash/Sage/TQ GPU acceptance. The shared
dispatch contract and vendor are unchanged. Attention/runtime/HTTP regression:
62 CPU cases; compilation and real imports pass with no CPU-test CUDA context.

Owner main was read through `dc1a85f9`: Qwen native-codec INT8 hybrid LoRA now has
bounded three-update restoration/generation evidence, and Anima's experimental
packed-64 codec retains the reduced token grid with improved held-out cycle MSE
versus its matched pooled-16 baseline. DiT/RoPE/noise-field and free-running
packed-codec generation remain unverified there. These cross-architecture probes
are not Iris acceptance; the packed codec experiment is not adopted here.

The operation implementation table reflects bounded basic official-weight GPU
acceptance. Live REST/GPU coordination, owner UI/build, broader quality, training
and remaining training-option coverage stay pending; the full integration goal
remains open. Previous downstream paragraphs' GPU-pending statements are superseded
only within this explicitly recorded inference scope.


### Official-weight LoRA GPU continuation and frontend precision

The official ConvRot T2I-derived base with the real local Qwen encoder completes
rank-eight FP32-LoRA updates at 512px under BF16 mixed precision. Two updates are
saved and restored with exact adapter branch hashes and exact named comparison
of all 618 optimizer entries. A third update changes the adapter and advances
all counters to three. The probe uses native attention, full checkpointing,
pre-encoded TE cache and on-the-fly RGB, batch/GAS/MNT one; it does not accept
other algebras, full FT, topology changes, offload, previews or fine-tuning quality.
Evidence: `docs/audits/IRIS_3B_GPU_LORA_2026_10.md`.

Static frontend review found that Iris selection entered the SD1.5/SDXL FP32/
FP16 preset. Iris now initializes weight/training/output/VAE precision and mixed
precision from the fetched central training defaults, with restored recipes
preserved through the existing explicit-dtype guard. Precision fallbacks and
checkpointing use schema values rather than duplicated literal defaults; their
legacy initial-object entries are removed. Until defaults arrive, absent fields
are disabled and checkboxes stay controlled. User edits at the current model
are not reapplied by these effects. Request types are optional and the existing
pass-through list carries all precision/checkpointing fields to create/update;
no API or OpenAPI contract changed. Owner build/typecheck/browser checks remain
pending; static review does not establish runtime UI acceptance.

The option census now records 120 bounded CPU reviews, four bounded GPU precision
reviews, 259 individual reviews pending and the two existing notice/non-applicable
rows, totaling 385. Neither review status is a whole-option/all-value declaration.

Owner main was read through `920a8487`. Its experimental Anima packed head noise
projection fixes a near-solid-color collapse but still leaves stripe/block and
composition failures, and is not promoted. Iris uses its own RGB flow and PiT;
this experimental codec/noise contract is not adopted or treated as Iris evidence.


The saved step-three official ConvRot LoRA also reloads through the production
generation mixin and completes 1024px/100-step DPM++ generation at strength one.
All 100 raw model predictions are finite before preview clamp. The accepted
PNG is visually coherent; no quality improvement or controlled speed claim is
made. Adapter SHA links training to generation in the audit JSON. The transient
owner-API connection failure in the first generation attempt is terminal before
its idle-checked retry; all probe process IDs are absent after exit. Public
REST/GPU coordination and owner UI acceptance remain distinct open gates.


### Full constructor resume and official-weight GPU restoration

A physical full probe exposed that selecting the checkpoint in FullParameterTrainer
construction loaded its weights but did not pass that selection to the shared
training loop. Without repeating the train argument, optimizer/state continuation
silently restarted. The wrapper now forwards the constructor selection only when
the loop argument is absent; explicit values and None retain existing semantics.
The train_runner already forwards an explicit argument, so the finding does not
establish a public API failure. YuE2's separate AR loop is unchanged.

Two new tiny native CPU cases fail before the fix for path and latest, then verify
exact named optimizer state restoration, step three only and counters three after
it. Shared wrapper override/no-resume and existing full/epoch-bookkeeping checks
pass (24 cases), plus 176 checkpoint/bucketing/curriculum/scheduler/hybrid-LoRA
regression cases. Compilation and real production imports keep CUDA uninitialized
in those CPU processes. Frontend static review of the existing optional resume
field, persisted recipe restore and create/update pass-through finds no new form
or API contract required. Owner UI/build remains a separate gate.

Official original floating weights now train all 639 BF16 tensors / 2,987,511,888
parameters at 512px. Two updates change 431 tensors' bytes; all parameters are
finite. The saved BF16 model restores all named parameter hashes exactly; every
one of 639 optimizer entries matches saved tensors/scalars exactly, then step
three advances all counters and changes the model. AdamW's moments are BF16 here,
not FP32 masters. Scope and cleanup/timing limits are recorded in
`docs/audits/IRIS_3B_GPU_FULL_2026_10.md` and its audit JSON.

The census now has 120 bounded CPU reviews, five bounded GPU reviews (precision
and native AdamW), 258 individual reviews pending, plus the two existing notices,
totaling 385. Existing precision/resume/output/scope rows link the additional full
GPU evidence; this is not all-value, all-combination or quality acceptance.

Owner main was read through `5b1d3a0a`, which explicitly qualifies concurrent GPU
packed adaptation timings. No such prototype or timing claim is adopted here.


The saved step-three full model also reloads for 1024px/100-step DPM++ generation
through the production mixin. All 100 raw predictions are finite, and the
checkpoint SHA still matches the training artifact. The sleeping fox is
recognizable, but visible grid/block artifacts preclude quality acceptance.
The full GPU audit records image/hash, allocator and instrumentation scope.
Status polling now uses the measured responsive IPv4 endpoint; historical
localhost timing overhead must not be interpreted as a model speed difference.


### API-default optimizer and Schedule-Free form correction

Official ConvRot Iris LoRA now passes the same bounded 512px lifecycle with the
API-default optimizer name adamw8bit: every one of618 adapter tensors updates,
all618 named optimizer entries restore exactly, and step3 alone continues.
Both sessions prove the actual bitsandbytes AdamW8bit class and1190 uint8 state
tensors; the probe rejects native AdamW fallback. This does not establish all
API defaults or full BF16 AdamW8bit training. Evidence and allocator scope are
in `docs/audits/IRIS_3B_GPU_BNB8_2026_10.md` and its linked JSON.

Six tiny CPU option checks plus full/resume regression pass19 cases. Cautious,
Schedule-Free, r, weight_lr_power and RAdam are explicitly notified as ignored
when requested with ordinary AdamW; Lion Schedule-Free refuses before factory
or fallback. Enabled Iris RingBuffer numeric/GPU acceptance remains open.
The census now has125 bounded CPU reviews, five bounded GPU reviews,
253 individual reviews pending and two notices, totaling385.

Static frontend review finds Schedule-Free was shown for both optimizers that
support cautious, although Lion Schedule-Free is refused by the backend.
A separate capability now offers it only for AdamW8bit RingBuffer. Optimizer
changes reset stale Schedule-Free fields from central defaults; restored recipes
are preserved with a warning and explicit reset action. API field types and
payload persistence remain unchanged. Owner build/typecheck/browser verification
and Block Swap combinations remain distinct open gates.

Main was read through8f4c864e: wider Anima skip rank at unchanged LR degrades
held images, while lower skip-only LR partly recovers them. The private
per-group-LR initializer lacks public API/provenance and quality acceptance.
These are experimental controls without runtime-default changes, so they are
not adopted or claimed as Iris U-net evidence.


The saved AdamW8bit-trained adapter also completes production-mixin
1024px/100-step generation with309 targets, all100 raw predictions finite and
the adapter SHA matching training. The image is coherent fox/fur/snow; the
bnb audit records PNG/allocator scope without attributing quality improvement.


### Native objective detection and pre-load validation

Shared prediction detection previously reported DDPM/epsilon for Iris. The
actual official FP32, ConvRot and saved BF16 full headers reproduce it; native
config inspection now returns flow/velocity for each. Actual Iris flow math
was already correct, so the finding concerns labels/auto resolution rather than
claiming earlier GPU updates used a DDPM loss.

Iris requests now accept noise_process auto/flow and prediction_target
auto/velocity only, independently of strict_validation. API request validation
and direct trainer component hooks reject incompatible objectives before real
weights/TE load. Raw full generation of training YAML now uses central auto
rather than legacy add_noise. Directory/single/shard, metadata precedence,
invalid native flow, API/YAML/edit and actual tiny full updates are checked;
related CPU regression totals107 passes. OpenAPI/runtime description/default
agreement and frontend optional types/payload/restoration are reviewed. Restored
invalid choices remain visible and correctable; new incompatible choices are
disabled. Owner build/typecheck/browser and live REST remain pending.

See `docs/audits/IRIS_3B_OBJECTIVE_CONTRACT_2026_10.md` and its JSON for exact
scope. Census is128 bounded CPU reviews, five bounded GPU reviews,
250 individual reviews pending and two notices, total385.


### RGB diagnostics and interval consumption

The VAE-only diagnostic consumer previously omitted Iris single-step companions
and reference channel statistics, despite the native x0 producer. RGB conversion
and [-1,1] GT statistics now supply them without a VAE. Evaluation interval was
also unused at sample call sites; it now gates matching sample-boundary steps,
with0 disabling evaluation while normal sampling continues. The form exposes the
interval and explains RGB metrics/reference needs; defaults come from the API.

Native full diagnostics/debug/tracking off/on have exactly equal losses and all
parameter tensors. Updates/save/resume, debug RGB content and interval0/2/3 are
checked, plus LoRA/full request-YAML-edit preservation.45 distinct CPU cases pass;
three historical/shared checks remain explicitly excluded for an absent baseline
commit and inherited Ming/YuE2 declaration style. GPU and owner UI/build are not
accepted by these checks. See `docs/audits/IRIS_3B_DIAGNOSTICS_2026_10.md`.
Census is134 bounded CPU reviews, five bounded GPU reviews,244 pending individual
reviews and two notices, totaling385.


### Run-owned diagnostic reference uploads

Iris diagnostics now expose a reference upload on the first sample prompt.
Create/update copy temporary reference and condition uploads to content-addressed
`sample_inputs` inside the run; deleting UI temporary images no longer invalidates
saved diagnostic GT. Existing filesystem paths remain external dependencies.
Five new CPU cases cover both fields, deduplication, temp deletion, atomic publish
failure cleanup, actual Iris RGB diagnostics and OpenAPI/runtime agreement.
Together with Iris diagnostics regression,19 cases pass. Backend compile and real
import pass without initializing CUDA. API route wiring and frontend optional
fields, payload/restoration, removal and visible upload errors were reviewed
statically; live REST and owner build/typecheck/browser remain pending. Index-based
async upload selection can still race prompt reordering; this is not a cancellation
or concurrency acceptance. Old saved assets remain until run-folder cleanup.
Census counts remain134 CPU,5 GPU,244 pending and2 notices, total385.

Main was checked through7d702763. Its fine-tuned Anima native/hybrid routing
comparison still fails composition on both routes; it does not identify native
body drift as the dominant cause. Higher correction-module Full FT LR and boundary
RNG capture are proposed experiments, not public defaults to adopt for Iris.


### Create/update HTTP verification and upload invalidation

The run-owned reference path now has real HTTP evidence in an isolated FastAPI
ASGI app with SQLite, not the owner's running server: LoRA and full each execute
POST creation, GET params and PUT update through the existing router. Persisted
DB/YAML paths agree, both uploads remain readable after temp deletion, and updates
while running return400 without changing the persisted prompt. All seven upload
cases pass. No training starts and CUDA remains uninitialized; these cases do not
establish public start/queue/cancel behavior or official-weight HTTP generation.

Static frontend review found index-based upload completion could attach to a
changed prompt. Completion now requires unchanged prompt-array identity and the
latest upload token; replacement/removal/unmount invalidates old results and
cleans returned temporary images. Prompt edits deliberately require retry rather
than inferring the intended new row. Save is refused while tracked uploads remain;
read/server upload failures are displayed. Remove clears state before awaiting
remote deletion. Browser execution/build/typecheck remain owner acceptance gates,
so this supersedes the previous noted race at source level only.
Census counts remain134 CPU,5 GPU,244 pending and2 notices, total385.


### Full-checkpoint INT8 ConvRot inference export

Iris floating full checkpoints can now use the shared manual export API and the
existing automatic normal-completion export dispatch. The separate export folder
contains a SushiUI denoiser checkpoint and per-layer conversion report. Only
aligned Linear layers are quantized; other tensors remain floating. The Qwen text
encoder remains external. Floating weights, state and optimizer files are retained
for resume. API preflight accepts Iris full only; the config form and monitor
expose the existing option/button, with no new default or API parameter.

Single/shard conversion, strict packed reload and finite forward, unchanged source
bytes, duplicate refusal, overwrite, publish rollback and packed/external source
refusal are CPU checked. An independent ASGI app exercises POST/GET manual export
through the real background job and confirms completed output.37 related Iris,
Qwen and Ming export/upload cases pass; a subsequent schema test checks exact
OpenAPI/runtime/default agreement. Backend compile/import keep CUDA untouched.
Automatic completion uses the existing runner branch and is statically reviewed,
not an end-to-end training-worker acceptance. Official saved full-weight export,
GPU generation of the new derivative, browser and owner build/typecheck remain
pending. This does not reverse the prior native full-checkpoint image-quality
limitation. Census:135 CPU,5 GPU,243 pending and2 notices, total385.

Main3262bcb8 records matched Anima Full FT correction-rate arms: structural
LR5e-6 versus5e-5 still fails two-person composition. The tenfold recipe is rejected
as a default remedy; native update reproducibility and quality remain open. Iris
inherits none of these experimental settings. Frozen-body fitting is a proposed
diagnostic, not replacement for full training support.


### Component refusal and architecture-specific applicability

Six unsupported component settings now fail request validation and direct Iris
component preflight before native/TE weights load: text/image/vision encoder
training, reference conditioning, vision-gradient routing and vision_encoder_path.
Constructor defaults cannot mask config-only requests. Diagnostic sample references
remain valid and independent. This makes the existing pending boundary explicit;
it does not implement those training features.112 distinct CPU cases pass across
component/objective/upload suites and four config-only regressions. Backend compile
and real imports leave CUDA uninitialized. Frontend capabilities already disable
TE/reference training and sanitize non-SD vision settings; owner browser/build is
still pending. Restored unsupported recipes receive the API validation error.

44 other-model controls now have individual source-path applicability review:
Chimera stage/bridges/flow calibration, SenseNova MoT/refiner phases, YuE2 ABC
planner and SDXL custom-TE bridging. See
`docs/audits/IRIS_3B_ARCH_SPECIFIC_OPTIONS_2026_10.md`. They are recorded separately
from unfinished portable features, not counted as working Iris implementations or
runtime refusal tests. No blanket portability claim is made for Qwen-prefixed
partition/ConvRot aliases, bridge tuning, crop losses, TREAD or memory controls.
Census:135 bounded CPU support reviews,5 bounded GPU reviews,6 CPU refusal reviews
of pending integration,44 foreign-architecture static reviews,193 unassessed and
2 prior notices, total385. Six refusal rows remain implementation work.

Main8ca14ab7 adds a frozen-body Anima diagnostic with better coarse two-person
structure at CFG4, remaining anatomy/scene defects and fragmented CFG1 outputs.
It changes clipping and stochastic-rounding draw consumption too; it does not
establish a sole cause or replace full training. Teacher field retention in joint
adaptation is only a next experiment. No Iris default or topology is changed by
these observations.


### Conditioning bridge trainability and component learning rate

Iris now accepts shared train_adapter/adapter_lr for full and LoRA. Null preserves
its prior policy: y_embedder inherits train_unet and belongs to the existing unet
group. Explicit true/false independently trains/freezes the bridge, and an explicit
choice or rate gives its selected parameters a separate adapter group. Full owns
all bridge parameters including normalization; LoRA owns only adapter branches on
bridge Linears. train_unet=false plus train_adapter=true selects bridge-only
training. LR0 holds selected bridge weights still while optimizer counters advance.
The external Qwen text encoder remains frozen and its training gate stays pending.

Actual tiny full/LoRA2-update save and step3 continuation covers default, frozen,
independent LR, bridge-only, LR0 and inherited bridge with independent LR. Changed
parameter domains match ownership, group rates/components match independent
expectations and saved full/LoRA inference matches the trained model. API/YAML/edit
preserve controls; runner and frontend empty-scope guards now allow explicit Iris
bridge-only. OpenAPI/runtime/default descriptions agree; negative/nonfinite LR is
refused.101 related bridge, existing Iris full/LoRA and shared LR cases pass.
Compile and real imports leave CUDA untouched. The initial new-test failures were
an incorrect learning_rate argument location, corrected in the test; no training
API signature was changed. The runner-test call order was also corrected before
final verification, and its negative empty-scope case verifies refusal remains.

Frontend card, types, request payload and submit guards were statically reviewed.
Owner build/typecheck/browser, official-weight GPU bridge updates, actual public
training worker and explicit bridge controls with packed/hybrid/block swap or
other adapter families remain acceptance work. Default adapter-family regression
passes; that does not prove every new combination. Census is137 bounded CPU,5
bounded GPU,6 pending-component refusal reviews,44 foreign-model static reviews,
191 unassessed and2 notices, total385.

Mainb5ce05ec tests joint Anima training with a frozen native-field teacher anchor.
Its matched222 updates reduce field error but held outputs still fail composition
and retain a horizontal band, so the recipe is rejected as a default remedy.
Teacher compute/memory are separately recorded. Guided conditional/unconditional
field retention is only the next experiment; no Iris training loss/default changes.


### Concept exposure continuation and raw YAML preflight

The real tiny native full/LoRA trainers now have occurrence-aware restart evidence:
fixed multiplier2 and uniform_int2..3, caption shuffling, CFG-null shared across
MNT2, GAS2, swap_onthefly/cpu_prefetch, strict and rebase_remaining. Saving at
MNT step2 and resuming through4 reproduces noisy RGB, times, text embeddings and
masks bitwise. There are two optimizer updates, not four; rebase saves its version2
ledger, strict does not. LoRA final weights match exactly. Full initial restored
weights match exactly, but its first restarted forward differs by4.47e-8 and a
selected weight gradient by6.82e-13 on the measured CPU case. Across the three
full cases, final weight maximum absolute difference is1.49e-8, moment difference
up to7.45e-9, and optimizer group settings are identical. These are measured
numerical differences, with their kernel cause unproved; no production resume
repair is claimed. Full assertions use rtol1e-7/atol2e-8, forward rtol1e-6/atol1e-7.
Dataset changes, other concept settings and GPU continuation remain acceptance work.

Raw YAML preparation now invokes Iris objective/component/bridge validation before
dataset preparation. The minimal full YAML generator previously inherited generic
train_text_encoder=true despite Iris having no TE training implementation; the
central architecture-default table now declares false. New raw full/LoRA tests
verify that default and the pre-load image-component/cache-policy refusals. Existing
API and direct trainer validation remain. No API fields were added.69 related
concept, bridge and component CPU cases pass; py_compile and real imports leave
CUDA uninitialized. An initial test launch used a nonexistent suite filename and
was rerun with the correct component suite. UI concept controls, API type, defaults,
capability guard and resume-policy choices were statically reviewed; owner build,
typecheck/browser and actual worker execution remain unverified. Census is139
bounded CPU,5 bounded GPU,6 pending-component refusals,44 foreign-model static
reviews,189 unassessed and2 notices, total385.

Main d24a4ee2 adds a no-training Anima restored-stage diagnostic over12 cases and
28 blocks: fitted field error improves while restored block20 feature error does
not. Its normalized image-grid diagnostic has six CPU tests. This motivates a
matched field-only versus intermediate-feature-alignment experiment, without
proving a generation cause or accepting a public remedy. No Iris training loss,
structural initialization or defaults adopt this experimental change.


### Dataset-selection resume and unfinished accumulation windows

Actual tiny full/LoRA continuation now replaces selected dataset b with c while
retaining a. Under rebase_remaining, the version2 ledger preserves the completed
prefix exactly, removes b's remaining entries, includes c's two multiplier
exposures and does not reexecute completed occurrence IDs. Independently recorded
clean RGB rows match the revised ledger. First restarted loss evaluation observes
exact saved weights and every saved optimizer state tensor/counter. Strict rejects
selection changes; concept rebase rejects a retained caption/tag change before
loss evaluation and before creating step3 weights. These are real trainer tests,
not source-fragment execution. Dataset reordering, path/dimension edits, other
caption modes and GPU/public worker execution remain unverified Iris scopes.

Existing policy rebuilds epoch0, can repeat old a exposures and preserves optimizer
progress. With explicit global target8, two old plus six new updates reach8. With
one epoch and no explicit target, the new six-exposure plan supplies global target6;
two old updates count toward it and only four new exposures execute. The initial
new test assumed eight in the epoch-derived case and failed; source and real
execution establish the shared total-target semantics, so no production stop-rule
change is made. The frontend explanation now states completed steps count toward
the limit and that a larger limit is needed to train an entire restarted epoch.
Its types, default resolution, three policy choices, request spread, concept
serialization and edit restoration were statically reviewed. API/YAML/edit
roundtrips cover all three policies for both methods. Owner build/typecheck,
browser acceptance and HTTP worker start/cancel/resume remain separate.

An added MNT2/GAS3 multiplier test saves step2 before the first optimizer update,
with nonempty named pending gradients, and resumes to step6/two updates. All saved
gradients match exactly before the first restarted backward. Inputs
remain bitwise equal; LoRA final weights match exactly. Full maximum absolute
weight difference is2.43e-8, with that case's atol3e-8 and rtol1e-7; earlier GAS2
assertions keep atol2e-8. The additional tolerance follows measurement and does
not declare bitwise full continuation. Existing shared gradient persistence works;
there is no production resume repair in this change.69 distinct cases pass across
Iris and shared epoch/ledger/gradient suites, with the strengthened ten-case concept
suite rerun afterward. py_compile and real imports keep CUDA uninitialized. Census
counts stay unchanged.

Main18c618b2 rejects the matched200-update Anima field-plus-feature recipe after
held images worsen. Frozen body hashes and65 optimizer counters are verified, but
16/20 taps are native block outputs before local refinement, not full stage output.
The prior diagnostic carries the same limitation. Post-refiner inspection and
compressed concat fusion are future experiments; no Iris recipe/default changes.


### Native patch-trunk stochastic depth

Shared block_skip_rate/protect_start/protect_end were assembled by BaseTrainer
but ignored by Iris. They now reach the native Iris forward through its training
ops. The shared Bernoulli planner runs once outside checkpoint regions; dropped
trunk blocks are identities and executed eligible residuals are scaled by1/(1-p)
for both image and text streams. Protected blocks run unscaled. Pixel refinement
always runs. Off/default/eval and fully protected forwards preserve outputs exactly,
and zero/all-protected/eval paths consume no mask RNG. Sampling does not pass the
training configuration and also gates on eval. Existing shared cap above0.35 is
retained; central defaults replace touched literal fallbacks. Native topology only:
existing rewiring validation rejects dropout, and Iris preflight refuses its
unimplemented Block Swap/TREAD/folded BlockSkip combinations before weight loading.

A real random-mask continuation test initially failed. Native ordinary checkpoint
state did not preserve the Torch RNG used by this new feature. Stochastic-depth
Iris state now carries CPU and selected-device CUDA RNG in a validated version1
JSON record; it is restored once before the first resumed batch. Default/off
checkpoints do not acquire the record. Older records without it remain loadable,
but are not evidence of exact stochastic continuation. Same-device CPU epoch-boundary and mid-epoch restart
reproduces masks, noisy RGB/time/text inputs and optimizer parameter step counters;
LoRA final weights are exact, full uses rtol1e-6/atol1e-7. CUDA restoration, device
migration, samples during random-mask continuation, MNT/fused/EMA and concept
combinations with dropout remain acceptance work. Invalid record tests verify live
CPU RNG stays unchanged on refusal. No CUDA replay claim follows from CPU tests.

The independent oracle replaces dropped blocks with identity modules and wraps
kept eligible dual/single blocks with algebraically independent residual blending.
All parameter gradients match with and without checkpointing; backward does not
redraw masks, and pixel attention still receives gradients. Actual full/LoRA .2
and .9/capped.35 runs verify skipped weights unchanged, eval-mode periodic samples,
saved step2/step3 continuation and optimizer counters. API/YAML/edit preserves all
three controls and published/runtime descriptions/defaults match. Raw YAML and
constructor Block Swap refusal precede weight loads. Iris now declares consumption
of block-loop features, so shared REPA rejects eligible taps and accepts protected
taps. Actual combined REPA+dropout/GPU and full quality remain unaccepted scopes.

Frontend types, PARAM_KEYS/request pass-through, edit/preset restoration, central
default loading, capability-based visibility and save/error paths were statically
reviewed. Both native Anima and Iris get the shared controls; other architectures
are declared unsupported because they do not consume these settings. That table
is a UI applicability fact, not a new foreign-architecture runtime refusal claim.
Owner build/typecheck/browser and public worker acceptance remain pending. Initial
new tests also exposed an incorrect central-default alias introduced in this edit;
it was fixed before final verification. Test-only mistakes (single-stream attention
attribute, omitted training duration and preempting FP16 fixture guards) were fixed
without changing those existing contracts. An intermediate OpenAPI text replacement
left stale multiline text; it was corrected and parsed before tests. Census is142
bounded CPU,5 bounded GPU,6 pending-component refusals,44 foreign-model static
reviews,186 unassessed and2 notices, total385.

Main6abfb9e1 confirms a post-refiner stage mismatch on12 cases and introduces an
experimental zero-output compressed concat correction with six CPU cases. It is
not installed by the public topology factory or accepted for quality/artifact
lineage. This suggests a matched fusion comparison, not a proved degradation
cause. No Iris fusion, initialization, training-loss or public default adopts it.


The final related regression run passes162 cases; two additional mid-epoch random
continuation cases also pass, totaling164 distinct cases. The strengthened
stochastic suite is rerun after preserving the original positional y_mask argument
order. py_compile and real imports leave CUDA uninitialized. No owner build or
live worker result is implied.

Main2dafe7f4 verifies private concat integration over11 CPU cases and200 matched
GPU updates after fixing new-module residency. All100 optimizer counters and35
new gradient tensors are observed, but held color/face/figure quality worsens at
new-branch LR0.00025 and the recipe is rejected. A smaller new-branch LR is the
next experiment. Public topology/artifact/default acceptance remains open; no
Iris structural change adopts this experiment.


### Native image-token routing (TREAD)

The four existing TREAD controls now reach native Iris full/LoRA training and the
frontend. One shared random image-token subset runs through the configured patch
trunk span; its image RoPE rows use the same indices, every text token remains,
and bypassed image tokens retain their pre-span values. The original patch grid
is restored before timestep fusion and the pixel stack. End is capped at trunk
depth; start must be below it. Selection is outside checkpoint recomputation.
Default/off/eval, zero ratio and rounded-zero dropped counts are exact no-ops
without a new RNG draw. The batch shares one selection, matching the shared
helper's bounded formulation rather than independent per-example masks.

This supersedes the earlier blanket TREAD/dropout refusal: stochastic depth now
excludes the routed span. Its combined native forward and tiny actual full/LoRA continuation are CPU checked;
CUDA and quality acceptance remain pending. Block Swap, folded
BlockSkip and rewired/hybrid topology combinations remain refused or unavailable.
Shared REPA rejects taps inside the routed span; a tap outside it is structurally
accepted, without claiming actual combined REPA training acceptance.

The existing version1 Iris RNG checkpoint record now activates for either native
randomized feature. Actual full/LoRA step2→4 CPU continuation reproduces masks,
noisy RGB/time/text inputs and optimizer counters; LoRA final weights are exact,
full uses rtol1e-6/atol1e-7. The combined case uses rate0.35, seed3 and routing block0 only: block1 is both
kept and dropped across four steps. Both routing and dropout mask suffixes match
after resume. Per-parameter optimizer counters match baseline, including counters2
for dropped-block parameters versus4 elsewhere. An earlier seed17/rate0.2 case
dropped nothing and could not verify this path; strengthening the test exposed
that a universal counter4 assertion was wrong, not a production counter defect.
Sampling directly after the baseline run uses all64
patch tokens; training uses32 in this fixture. This does not establish random
continuation with interleaved samples, old missing RNG records, CUDA migration,
concept/MNT/fused/EMA combinations or general quality.

An independent gather/per-token-stack oracle checks output and all gradients for
spans in dual blocks, single blocks and the entire trunk, with checkpoint none/full.
The initial oracle needed matching RoPE hooks in later routed blocks and the new
sample test initially used the wrong architecture method name; both test mistakes
were corrected. API/YAML/edit preserves the four fields and OpenAPI/runtime
central defaults and descriptions agree. Raw constructor start-depth validation
precedes weight loading. Frontend types, PARAM_KEYS/pass-through, edit/preset,
central-default loading and capability gating are statically reviewed. Toggle-off
retains stored numeric values and the backend ignores them while disabled.
Owner build/typecheck/browser and live worker acceptance remain pending.

Census after this bounded subset is146 CPU,5 GPU,6 pending-component refusals,
44 foreign-model static reviews,182 unassessed and2 notices, total385. GPU routing,
measured throughput/peak memory and held-prompt quality are not accepted by these
CPU results.

Main c3828b7d also rejects the lower-rate concat recipe despite field-error
improvement: held blue-magenta colors and fragmented faces persist. Its frozen-body
trajectory diagnostic does not support increased error on student-owned inputs
for the two bounded prompts; velocity geometry is dominated by orthogonal error,
not a scalar amplitude defect. This supports neither global output scaling nor a
public Iris topology change. Quality-preserving U-net/hybrid acceptance is still
open; no experimental recipe is adopted here.

Final related CPU regression passes210 cases, then the strengthened routing suite
passes20 including two added actual combined cases, for212 distinct cases. Changed
backend files pass py_compile and real imports with CUDA uninitialized.


### Partial patch-trunk checkpointing and ordinary RNG continuation

The existing `dit_gradient_checkpointing_blocks` now applies to Iris, including
native, residual and hybrid forwards. Null preserves the native global policy;
0 disables trunk checkpoint regions; an explicit count checkpoints a prefix.
Pixel regions and hybrid refiners follow the global checkpoint switch. A count
cannot turn checkpointing on when that switch is off. Mutable-swapped main blocks
retain checkpointing outside the prefix, with the ownership boundary computed
from trunk plus pixel blocks. This avoids retaining storage that the conductor
will reuse. A CPU ring1 oracle compares input gradients within rtol1e-5/atol1e-7 and
fused-updated weights exactly with the resident reference; this is not physical CUDA transfer acceptance.

Validation reads native depth from the package header before weight load, rather
than trusting the released24-block count. Raw YAML and constructors reject bool,
noninteger, negative and excessive values; legacy raw Qwen spellings are resolved
with conflict checks. API/YAML/edit/default/description parity is checked against
tiny saved depth2. The frontend exposes the count independently of tiled training,
which remains unsupported for Iris. Input types and PARAM_KEYS/pass-through,
edit/preset and existing create/error paths are statically reviewed. The count is
retained while the global switch is off and only affects execution when enabled.
Owner build/typecheck/browser and public worker checks remain outstanding.

Actual full/LoRA prefix0/1/2 save-at-step2 then continue-to-step4 initially failed
on final weights, exposing an ordinary Iris resume gap: only randomized trunk
features recorded Torch RNG, although native noise and timesteps also consume it.
All new Iris training checkpoints now record the same version1 CPU/selected-device
CUDA RNG record and restore it once before the first resumed batch. The legacy
`iris_stochastic_rng_state` key is retained for compatibility. This supersedes the
earlier default/off no-record behavior. Older missing-record checkpoints still
load, but cannot establish exact RNG continuation; CUDA/device migration remains
unaccepted. The corrected CPU test checks exact noisy RGB/time/text suffixes,
exact LoRA final weights and full rtol1e-6/atol1e-7, plus eval samples. A fixture
mistakenly passed gradient_checkpointing as a constructor keyword and omitted
required training_method in one refusal request; those tests were corrected.
The transfer fixture also initially omitted the mutable optimizer fence protocol;
its fused-update oracle now follows the existing conductor contract.

The new suite passes39 CPU cases: native/residual/hybrid prefix/global policies,
all parameter gradients, mutable transfer replay, real trainer/sample/resume and
preload/API/YAML guards. Changed backend files pass py_compile and real import
with CUDA uninitialized. Throughput, memory savings, official-weight GPU, all
MNT/EMA/fused/REPA/randomized-depth combinations and held quality remain unverified.
The census is147 bounded CPU,5 bounded GPU,6 pending refusals,44 foreign-model
static reviews,181 unassessed and2 notices, total385.

Main a8b37659 adds private full-channel depthwise skip restoration:12 CPU cases,
200 matched frozen-body updates and129,024 new weights, but held face/limb/color
quality still fails despite lower field error. The temporary wrapper is explicitly
not publicly exported and its preview misses capture overhead. Its rejected recipe
does not change Iris topology, initialization, quality acceptance or defaults.

The final related regression run passes322 CPU cases with CUDA uninitialized,
including existing mutable memory, stochastic depth, TREAD, REPA, dataset rebase,
concept continuation and configuration/capability suites. The16 existing mutable
optimizer-test scheduler warnings are reported by pytest; no GPU or owner build
acceptance is implied.


### Activation dispatch controls and selected-device telemetry

Iris already has its own full-RGB workload family in the shared activation
dispatcher. All8 existing controls reach full/LoRA config and edit round trips.
The audit found total VRAM queried GPU0 while other queries used the current
CUDA device. All live allocated/reserved/free/total/peak queries and allocator
caps now explicitly target the trainer device; a CPU trainer returns before any
CUDA telemetry even when another process/device makes CUDA available. This fixes
predictor budgeting for a selected nonzero GPU without claiming physical hardware
acceptance. Other architectures use the same corrected shared method.

Twelve new CPU cases use virtual CUDA2 telemetry and an instrumented context/mock
async engine. Independent cold-start arithmetic on RGB32×48/batch4 verifies
fast/offload/escalate decisions and micro2; fixed/fused execution lowers threshold
instead of splitting. Reported packed-byte/peak inputs check calibration and
exclude lowered-threshold offload measurements from the default predictor.
The test verifies context arguments, bounded-budget engine creation/reuse and
family-isolated predictors. Those mock bytes are not measured Iris GPU transfers.
It does not execute pinned allocation, CUDA events, D2H/H2D or micro-batch training
gradients. Physical memory/performance/quality and public worker acceptance remain
open. The real tiny full/LoRA constructor/API/YAML/edit checks are CPU only.

The existing frontend dispatcher defaults now come from the central schema rather
than repeated false/true/sync/2048/1 literals. Seed coefficient, initial resident
fraction and saved-tensor threshold are exposed using existing typed PARAM_KEYS
fields, with empty values omitted so server defaults apply. Input/preset/edit,
request pass-through, async budget visibility and create/error paths are statically
reviewed. Owner build/typecheck/browser verification is still pending. An initial
text replacement touched unrelated float controls; static diff review caught it,
and the final change is limited to dispatcher controls.

Related regression initially reports258 passes,3 hardware skips,356 subtests and
14 stale shared OOM-test failures. The recovery implementation is AST-identical
to HEAD: mocks lacked is_qwen_image_21/is_ming_image_01, an old assertion expected
an earlier policy predicate/elif spelling, and a registry-size13 assertion predated
18 registered handlers. The repaired tests retain real partial-update detection,
no unsafe retry, fatal-error precedence and generic diffusion exception propagation.
They inspect the current predicate behavior and distinguish the explicit YuE2 AR
route (block swap/fused groups unavailable) from the shared diffusion loop.
LoRA's resume prelude and the YuE2 route in both wrappers are now accounted for.
Final OOM+Iris dispatch suites pass61 cases, yielding272 distinct passing related
cases plus3 skipped hardware tests and356 subtests. Backend py_compile/real import
and the final tests leave CUDA uninitialized. This is not a passing GPU gate.

The census is154 bounded CPU,5 bounded GPU,6 pending refusals,44 foreign-model
static reviews,174 unassessed and2 notices, total385. Anima-specific CPU-offload
checkpoint flags are separate from these shared dispatcher controls and remain
unassessed for Iris in this subset.

Main a7f4ef42 compares paired field anchoring with normalized conditioning contrast
on200 matched frozen-body exposures. Contrast error improves while field error
and held face/figure quality worsen; the recipe is rejected and remains private.
No Iris objective, topology or initialization adopts it. Fusion-boundary diagnosis
and quality-preserving public U-net acceptance remain open.


### Dispatcher preflight validation

The shared dispatcher now validates raw settings before dataset preparation and
constructor model loading. Margin and seed coefficient must be finite and
nonnegative; resident fraction is finite in[0,1]; threshold is a nonnegative
integer. Raw flags require booleans, transfer mode accepts sync/async (existing
case-normalization retained for direct callers), and pinned budget remains an
integer in[64,16384]. Invalid values are refused even while dispatch is disabled,
so enabling a stored recipe later cannot reveal a poisoned predictor. Zero margin,
seed and threshold, fraction0/1 and budget endpoints remain accepted.

OpenAPI was updated first and API range/finite defaults/descriptions match runtime
schema. API retains Pydantic's existing coercion; raw YAML/constructor type checks
are stricter, so this is not a claim that API rejects every coercible bool/string.
Twenty-four added Iris tests verify malformed settings, raw missing-model preflight,
constructor refusal before weight loader, API bounds and endpoint/default parity.
Frontend min/max controls and existing request error propagation were statically
reviewed; owner build/browser validation remains outstanding.

The initial related run passes90 cases. A broader shared/Anima/Ming/YuE2 pass
reports133 passes and one stale Ming expectation: its conditioner LoRA path is
already allowed by unchanged HEAD code. The fixture now accepts that path and adds
a ReLoRA refusal control. Final Ming+Iris suites pass51; the combined distinct
set is185 passing CPU cases. No production Ming training boundary changed.
Backend py_compile and real imports leave CUDA uninitialized. No GPU transfer,
performance or all-architecture combination acceptance follows from these tests.
The census remains154 bounded CPU,5 bounded GPU,6 pending refusals,44 foreign
static reviews,174 unassessed and2 notices, total385.

Main cb1b4ad4 introduces optional private channelwise boundary-detail fusion with
15 new plus32 existing CPU cases and matched active/zero-rate frozen-body arms.
Two gains totaling4096 weights improve the bounded CFG4 face/two-person examples; CFG1 still
fragments. It remains a candidate pending held prompts and matched Full FT, with
no public preset/factory/payload/UI adoption. Iris will follow the accepted public
contract; no unaccepted topology change is imported here.


## Generation conditioning cache (2026-10-10)

| Surface | Implemented evidence | Remaining acceptance |
|---|---|---|
| Generation positive / CFG / NAG conditioning cache | Shared weak-owner CPU LRU, native tiny sampler miss/hit byte parity, input/contract invalidation and cancellation cleanup | Official Qwen3-VL/GPU residency, latency and peak-memory measurement |

`conditioning.py` stores positive, unconditional and NAG embeddings with masks as
explicit tensor tuples; the shared copier does not copy `TextEncoding` dataclasses.
A hit returns independent CPU tensors and skips encoder staging/forward. Misses
publish only after all required branches encode successfully and offload the
encoder on success or error. The runtime still transfers conditioning to the
sampling device; transformer offload and cancellation remain request-scoped.

Keys cover the live encoder identity, model identity, tokenizer metadata, encoding
device, dtype/config, selected layers, length, prefix/suffix token IDs, pad ID and
active branch prompts. Unit constant CFG and disabled NAG omit unused negatives;
nonconstant unit CFG still needs null conditioning. Seed, resolution and sampler
changes reuse unchanged conditioning. Reloaded encoder objects cannot reuse an
old object's entry, and weak-owner collection removes its entries. This assumes
the generation encoder remains frozen; in-place edits to its weights are not an
exposed operation. The shared LRU is globally capped at eight entries, not bytes;
large layerwise Iris tensors can still retain substantial CPU memory. No disk
cache is introduced. Training and downstream encoders are outside this change.

Verification: 243 related CPU cases pass, including 29 new Iris cache cases and
3 sampler × txt2img/img2img/inpaint native output parity, scheduled CFG, NAG,
cache-hit cancellation/retry, tensor-copy isolation, device/config/tokenizer/key
changes, encoder replacement/collection and failed-encode nonpublication. Device
invalidation uses an instrumented encoder; it is not GPU transfer acceptance.
An existing Krea2 shared-cache fixture used the obsolete `guidance` key; only its
fixture was updated to `cfg_branch_guidance` after confirming production Krea2
source matches HEAD. Changed files compile and import with CUDA uninitialized.
Frontend static review confirms existing CPU-encoding, CFG/NAG fields reach all
four image routes and queue dispatch; no API fields/defaults or UI controls were
added. Owner frontend build/type-check and actual-weight GPU cache checks remain
pending. Main remains at private detail-fusion candidate `cb1b4ad4`; no public
factory/payload/default adoption is inferred from that bounded experiment.


## Generation text-encoder override (2026-10-10)

| Surface | Implemented evidence | Remaining acceptance |
|---|---|---|
| Per-generation `text_encoder_path` / Default restore | Qwen3-VL header preflight, atomic local load, original encoder/tokenizer/config restoration, toy real-weight native generation/cache parity and ASGI 400 refusal | Official 4B/GPU residency and quality; full successful HTTP/gallery override lifecycle and owner UI execution |
| Shared frontend selector | Iris enabled in all four image panels; Qwen3-VL candidate filtering/help, existing queue/retry request field and Default selection | Owner build/type-check and UI acceptance |

The generation-only override accepts a standalone local dense Qwen3-VL directory
or a directory with a `text_encoder/` child. Before a generation opens, the gate
checks model family, hidden width and availability of every Iris-selected layer;
packed/quantized encoder configs are refused. It reuses the native text template,
layer extraction and mask convention. Matching geometry alone does not prove
quality with alternative encoder weights. Training's component contract is
unchanged; this does not enable external text-encoder fine-tuning.

Selection constructs a frozen CPU replacement completely before rebinding the
component references. Same-directory requests reuse the selected object. A failed
load leaves the prior encoder, tokenizer, config and original snapshot intact,
and raises a request error rather than silently generating with another encoder.
Default restores the actual original references, even after multiple overrides.
The original decoder remains retained on CPU while overridden; this can double
encoder host memory. Prompt-cache owner identity isolates different encoders and
permits reuse when restoring the original. Both tokenizer and Qwen model loads
are local-files-only. Direct sampling refuses an override that was not applied.

Verification: 98 distinct related CPU cases pass. The 14 new cases include two
real local toy Qwen3-VL packages (2 layers, width32), frozen encoder state,
different conditioning after a weight switch, native generation and cache-hit
byte parity, nested-directory resolution, idempotence/default restoration,
header-only rejection, malformed configs and failed loads from both the original
and an already-overridden state. Real ASGI txt2img rejects an incompatible encoder
with HTTP400 without opening generation; candidate classification and the shared
OpenAPI field are checked. Compilation and real imports complete with CUDA
uninitialized. Frontend static review covers enabled architecture, filtering,
field propagation for all four panels/queue and the existing error/default paths;
owner build/type-check is pending. No API parameter/default was introduced.

Main advanced to `ba40bf6c` while this work was in progress. Its private detail
fusion candidate completed held-prompt checks and matched222-update supervised
Full FT controls. Both converted arms lose figures/hands/objects more than the
native control despite similar active/zero-rate losses; the recipe is rejected
for default/quality acceptance. Inference gain-off ablations also preserve the
original coarse compositions, so earlier initialization gains do not establish
a direct inference benefit. No public payload/default promotion or Iris adoption
follows from these measurements. Follow the next retained-information/update
allocation investigation before porting an accepted improvement.


## Public image-route encoder acceptance and output collisions (2026-10-10)

| Surface | Implemented evidence | Remaining acceptance |
|---|---|---|
| Successful HTTP encoder selection / cache / switch / failure / Default restore | Real ASGI on txt2img, img2img, inpaint and outpaint; real toy native Iris and local Qwen3-VL; isolated gallery DB, PNG and thumbnail publication | Official 4B/GPU and owner UI execution |
| Rapid repeated image publication | Exclusive PNG creation, collision suffix allocation, 24 simultaneous fixed-clock saves, failed-write cleanup and explicit-name refusal | Owner runtime deployment |

`iris_3b_encoder_override_api_test.py` now exercises the full shared image routes,
real pipeline dispatch, sampler, Qwen encoding, PNG writer, thumbnail writer and
SQLite gallery. Each route generates with its original encoder, selects another,
repeats through the cache, switches to a nested-directory third encoder, refuses
a weight-load failure while preserving the selected encoder, then restores the
original references and cached conditioning. Every successful image publishes its
own row/file; failures publish no row and the status endpoint snapshot returns to
idle on the next success. Positive/CFG/NAG encoding performs three calls on a miss
and none on repeated/restored hits. Original/default output bytes match. Inpaint's
keep half is preserved; outpaint's placed rectangle is exact with the explicit
`outpaint_paste_feather_px=0` request (the shared default is24 and intentionally
permits feathering). PNG metadata keeps the selected encoder's display name,
while gallery parameters retain the local full path. The fixture isolates DB,
outputs and notifications and substitutes a CPU-only GPU slot; this is not GPU
coordinator/official-weight acceptance. This supersedes the prior successful-HTTP
encoder-lifecycle gap, not the remaining GPU/UI gates.

The acceptance exposed a shared output collision: timestamp-to-seconds plus seed
produced the same filename for rapid repeated images. The writer overwrote the
first PNG, and gallery then refused the duplicate filename. `image_utils.py` now
opens every destination exclusively and allocates a numbered alternative only
for an automatically named collision. Explicit names still refuse overwrite.
A failed write removes only its own reserved file. Frozen-clock sequential and
24-thread tests preserve distinct pixels/metadata and verify failure cleanup;
all four public route lifecycles retain five independent gallery outputs each.
No endpoint, parameter or default changed.

Main advanced to `6631b079`. Its five starting-state gradient exposures do not
support structural-gradient domination as the quality-regression cause; native
mid/deep-stage directions differ strongly after conversion. Separately, main
fixed shared ordinary training clipping which had covered only optimizer group0.
That public correctness fix remains to be brought onto this Iris branch and
verified with its multiple optimizer groups. Private boundary fusion remains
unaccepted; no default adoption follows from these gradient measurements.


Final related verification for this increment:58 CPU cases pass across the public
Iris encoder lifecycle, override preflight, collision writer, Ming grouped/partition
outputs and generation-cost metadata. Changed files compile and import with CUDA
uninitialized. Existing transformer deprecation warnings remain. Frontend static
review confirms the four image panels and queue retain `text_encoder_path`, the
server's per-request error reaches their existing failure path and gallery paths
remain available for local reuse; no frontend code changed in this increment.
Owner UI/build/type-check and official-weight GPU acceptance remain pending.


## Shared all-group gradient clipping adoption (2026-10-10)

| Surface | Implemented evidence | Remaining acceptance |
|---|---|---|
| Ordinary `max_grad_norm` across all optimizer groups | Main6631b079 method and both ordinary call sites adopted; analytical norm/update/duplicate/absent-grad tests; real Iris full/LoRA body+bridge groups, accumulation and CPU GradScaler parity | GPU FP16/unscale, mixed-device optimizer groups and official-weight acceptance |
| Max Grad Norm UI | Schema-owned default, unset/empty handling and shared-group explanation; existing fused-route notice retained | Owner build/type-check and UI execution |

The old ordinary step paths clipped only optimizer group0. This branch now uses
main's `_clip_global_grad_norm` in both the GradScaler and unscaled step paths:
it computes one norm over all unique optimizer parameters. Separate native-body,
bridge, layer-rate and structural groups therefore share the same clipping
coefficient. Single-group behavior, absent gradients and fused-path policy remain
unchanged. Only the public correctness fix and its four analytical tests were
ported from6631b079; its private Anima experiments were not adopted as Iris recipes.

The two new Iris cases each run actual full/LoRA training with separate denoiser
and bridge groups under two rates, four minibatches, accumulation2 and two AdamW
updates. Every clipped gradient is compared with an independent FP64 summed
norm and coefficient. Both groups contribute nonzero gradients and update
moments. Enabled CPU GradScaler(scale8) exercises scale/backward/unscale/step;
its unscaled gradients and final parameters match the plain FP32 run. This is
CPU branch coverage, not GPU FP16 acceptance. The toy config uses nonzero
modulation initialization so both groups have live gradients on the first step;
the ordinary zero-initialized fixture legitimately had a zero bridge gradient
there and was unsuitable for that particular acceptance assertion. Matched LoRA
initialization seeds are explicit. The official model's initialization is unchanged.

The frontend no longer hardcodes1.0 for this control or its fused-warning gate.
It consumes the published training default, displays empty while unavailable and
keeps cleared values unset. Static review confirms zero handling, optional API
field propagation and the existing fused warning. No API parameter/default changed.
The option census retains154 bounded CPU/5 bounded GPU/174 unassessed entries;
`max_grad_norm` evidence and scope are updated, not promoted to broad GPU acceptance.

Main subsequently advanced to `f4e52d61`: a private factory-described boundary
rank-extension control copies existing coordinates and zero-pads new outputs.
Although its bounded field loss improves, held samples still degrade and the
recipe is rejected for default quality. Module reload evidence does not prove
optimizer/resume acceptance. No Iris capacity/default adoption follows from it.


Final verification:232 distinct CPU cases pass (51 shared/global/Iris clipping
and181 bridge/scheduler/EMA/fused-group/OOM regressions). The adopted helper's AST
matches6631b079 and both ordinary call sites use it. Changed backend/test files
compile; real route/trainer imports and test runs leave CUDA uninitialized.
The generated option census passes its consistency check. Frontend static review
is complete for this control; owner build/type-check and GPU acceptance remain
pending.


## Optimizer-reset warmup acceptance (2026-10-10)

| Surface | Implemented evidence | Remaining acceptance |
|---|---|---|
| `rewarmup_on_optimizer_reset` on/off | Real native Iris full/LoRA, GAS1/2, missing/restored optimizer sidecar and per-group curve/counter checks | Official weights/GPU, fused/mutable/offload Iris resumes, optimizer-class switches, mixed fresh/restored tensors within one group and runtime-retarget combinations |
| Full FT bridge added on resume | Named load preserves body moments; newly enabled bridge starts fresh and alone receives the ramp | Other trainable-scope/topology changes and GPU |
| LoRA bridge added on resume | Four constructor refusal cases preserve the checkpoint and enforce recorded target scope | This extension remains unsupported; refusal is not implementation |

The existing shared reset-warmup path is wired through Iris. Sixteen cases resume
real step4 checkpoints after ordinary two-group training, comparing on/off and
missing/present optimizer state. Body cosine and bridge linear schedules are
checked independently at the actual optimizer-step boundary. Warmup composes at
the resumed scheduler position, with the GAS1/2 axis conversion; the underlying
curve does not restart. Zero-LR steps preserve each group's parameters while
moments still accumulate. Restored optimizers keep their original counters;
fresh ones count only subsequent updates. Four more Full FT cases add a bridge
that was frozen before saving: named body moments restore and only the new
bridge gets the fresh ramp. Iris LoRA deliberately requires the same adapter
target scope, so its four analogous cases verify refusal rather than an extended
resume capability. No production training algorithm change was needed here.

Four public request-to-YAML-to-edit cases preserve both boolean values and the
configured warmup. The UI already uses the central default and exposes the
checkbox only when warmup is positive; its help now explains partial restoration.
The existing OpenAPI description records fresh-only ramping and Iris LoRA's
scope constraint. No parameter/default was added. Evaluation moves this one
option from unassessed to bounded CPU evidence (155 CPU,173 unassessed of385).

Main is now at `a45853c1`. Its private spatial-phase boundary branches have
bounded layout/gradient/context tests and a200-update Anima fit, but held samples
still lose heads/figures and show bands/deformed detail. The recipe is rejected
for a default, has no public topology/optimizer/resume lineage and is not adopted
for Iris. The default runtime remains unchanged without its private callback.


Final related verification:72 CPU cases pass (28 new Iris trainer/refusal/config
cases plus44 shared rewarmup and component-LR alignment cases). The typed API,
OpenAPI and central boolean default agree. Test compilation and real imports
complete with CUDA uninitialized. Census consistency passes; static frontend
review covers schema default, warmup visibility, boolean persistence and edit
roundtrip. Owner UI/build/type-check and hardware acceptance remain pending.


## Adaptive gradient controls and independent probe logging (2026-10-10)

| Surface | Implemented evidence | Remaining acceptance |
|---|---|---|
| `fused_grad_clip_factor`, `fused_grad_clip_warmup_steps` | Actual native full/LoRA ordinary AdamW gradients, GAS1/2, independent scalar clip/scale calculations and resume restart | All values, official-weight GPU, fused/mutable/offload combinations |
| `per_parameter_grad_probe` | Step10/20 pre-clip norm samples with adaptive clipping on/off and spike logging on/off | Iris probe-disabled integration, long-run500-record limit, cost measurement |
| `grad_spike_log_factor` | Independent enable/disable, adaptive-clipped-step records and batch caption context | Iris long-run median-triggered spikes and log record limit |

The shared logger previously sampled every10 steps only in monitor-only mode,
and disabling the spike log disabled the separately selected probe too. Probe
logging now stays active when requested, including with adaptive clipping and
with spike factor0. Spike detection itself still requires a positive factor.
Clipped-step counts are drained even when logging is off. No gradient algorithm
or default changes were needed.

Sixteen actual native full/LoRA trainer cases cover GAS1/2, clip factor0/.25 and
spike factor0/8, all with probe enabled. Independent FP64 raw-gradient norms
predict each parameter's adaptive clip multiplier and0.99 scale update, before
the separate global clipping stage. Warmup2 bypasses adaptive clipping for the
first two contributions. Real step12 checkpoints resume to20; scales restart
per process, rather than pretending they were restored. Probe rows at10/20
match the independent raw-norm ordering; enabled logs record each clipped step
and its caption, and disabled logs produce no spike file. Two public request,
YAML and edit cases retain all four controls and agree with central schema
values. Existing runtime/UI allow zero warmup, so OpenAPI's minimum now agrees.

Frontend static review covers optional numeric/boolean types, schema-derived
values, empty input handling, warmup visibility and the independent logging
help. The UI no longer repeats hardcoded defaults for these controls. No new
endpoint, operation state or cancellation path is introduced. Owner build,
type-check and UI operation acceptance remain pending. These four options move
from unassessed to bounded CPU evidence; this does not extend to GPU or fused
Iris acceptance.

Main advanced to `3c41c4b6`, a private head-aligned Anima working-width prototype
with optional learned bridges. Full-width transfer parity and narrower synthetic
gradients are demonstrated, but native-relative narrow initialization errors
are about0.70/0.73. It retains the outer2048 stream and has no accepted stage
graph, public lineage, image quality or optimizer restoration. Iris adoption
awaits those gates and architecture-specific GQA/RoPE mapping; no default changes
follow from these one-block experiments.


Final verification:112 CPU cases pass (18 actual Iris trainer/config cases and
94 related shared clipping/accumulation/global-norm/GradScaler cases), plus12
passing subtests. One CUDA ring-buffer case is skipped; it is not evidence for
Iris hardware acceptance. The existing scaler fixture initially lacked the
current non-fused state fields; initializing those two fields fixes its four
failures without changing the production scaler path. Changed backend/test files
compile, real route/trainer imports and tests leave CUDA uninitialized, and the
census consistency check passes. Current385-option counts:159 bounded CPU,
5 bounded GPU,6 refusal-only,44 foreign static,169 unassessed and2 notices.


## Stochastic rounding and trainable dtype (2026-10-10)

| Surface | Implemented evidence | Remaining acceptance |
|---|---|---|
| `optimizer_stochastic_rounding` tri-state | Native Iris full/LoRA, FP32/BF16, None/off/on through actual ordinary Adafactor and six API/YAML/edit cases | Official-weight GPU, fused/mutable/offload, MNT, other adapter families and long-run quality/cost |
| BF16 round/write and resume | Independent random-word carry oracle for every actual rounded update; scratch pool at most2×largest parameter elements; step2→4 exact weight/moment continuation | Old checkpoints without saved RNG and other combinations |
| FP32 LoRA/no-op | No rounding writes even when On; exact weight/moment continuation | GPU and other combinations |
| FP32 full continuation | Checkpoint weights/moments restore exactly before the next update; finite state/counters and measured drift | Continuous-run equivalence is not accepted |
| Mixed base/LoRA dtype | BF16 base/FP32 LoRA and FP32 base/BF16 LoRA, BF16 autocast; rounding follows optimizer-owned trainable dtype | Without compatible autocast these cases fail dtype matching; no acceptance for that setting |
| Ordinary AdamW | Two actual BF16 full/LoRA cases report rounding unapplied and make no stochastic write; restored On recipe is visible in UI | Stochastic rounding through ordinary AdamW remains unsupported |

Twelve trainer cases train to4, retain real step2 weight/optimizer/state files,
and resume to the same target. All optimizer-owned weights and moments restore
exactly at the first resumed update. BF16 full/LoRA and FP32 LoRA match the
uninterrupted final weights and moments bitwise. After main integration, None/on attach the rounding seam; only explicit Off disables it. FP32 On can attach the
Adafactor implementation but makes no stochastic BF16 write. These checks use
actual native gradients and a frozen deterministic CPU encoder fixture.

FP32 full does not match the continuous final result. The first resumed raw
backward has a maximum gradient difference2.980232e-8 despite exact restored
weights/moments. Final maximum weight difference is2.643466e-5 and moment/state
difference3.725290e-8, the same measured values for all three rounding choices.
This identifies a numerical continuation limitation independent of BF16
stochastic writes; it does not establish its ultimate cause or any image-quality
effect. Acceptance here covers exact restoration and finite continuation only,
not parity. The test records this drift instead of widening a parity tolerance.

Actual rounding writes compare with an independently drawn uniform16-bit carry
and integer truncation using a preserved CPU RNG state. At least one write
differs from nearest rounding; no persistent parameter-sized master collection
is created. Checkpoint continuation restores the stream for the BF16 cases.
Two mixed-dtype LoRA cases establish that the optimizer's BF16 parameter dtype,
not the frozen base or autocast dtype, decides whether rounding writes occur.
They require compatible BF16 autocast; the attempted autocast-off matrix fails
with dtype mismatch and is not counted as support.

Adafactor's implementation switch previously replaced a step already wrapped by
the LR scheduler, losing optimizer-call tracking and emitting an override
warning. The shared patch now preserves that tracking through a weak optimizer
reference. Three analytical scheduler tests compare actual native Adafactor
updates and LR progression with patching before/after scheduler creation,
including re-patching. An actual per-parameter fused update now also marks the
scheduler call as performed; a gradient-free return does not. This removes the
false ordering warning when hooks perform the updates outside optimizer.step().
Iris checks the tracked calls and final scheduler position.
No optimizer numerical algorithm or default is changed by this fix.

Static frontend review covers Iris-specific trainable dtype selection, tri-state
persistence, the AdamW restored-On warning/reset using the schema default and
mixed-dtype/autocast explanation. The API's existing nullable boolean default
remains central and unchanged; OpenAPI describes Iris's unspecified-off and
optimizer/dtype boundary. Owner build/type-check/UI and GPU acceptance remain
pending. Main advanced to862d9fa6: private stage teacher/student ownership and
strict experimental weight reload are verified; original source identity is
preserved. Its12 coarse Anima blocks2048→1024 plus learned bridges reach200
updates on329 tensors, but held CFG4 images show severe fragmentation and bands.
The recipe is rejected for default quality and still retains native-width outer
features. Private tensor reload is not public lineage or optimizer resume; there
is no accepted Iris GQA stage mapping or further Iris adoption from this result.


Final verification:200 CPU cases and22 subtests pass (55 rounding/restoration/
scheduler cases and145 Iris optimizer/memory/fused accumulation/scaler cases).
Twelve CUDA-only cases are skipped, including a ring-buffer construction test
that previously lacked its CUDA guard. The shared attachment fixture's two
missing non-fused state fields are initialized; production construction is not
bypassed. The sixteen false fused Adafactor ordering warnings disappear; only
pytest's already-imported-anyio assertion-rewrite notice remains. Changed
backend/test files compile, real route/optimizer imports and tests leave CUDA
uninitialized. Census consistency passes:160 bounded CPU,5 bounded GPU,
6 refusal-only,44 foreign static,168 unassessed and2 notices out of385.


### Gradient timestep cosine: ordinary/fused CPU subset (2026-10-10)

| Option | Implemented and verified subset | Remaining boundary |
|---|---|---|
| `grad_timestep_cosine_probe` | Ordinary pre-accumulation hooks and existing fused observers; native full/LoRA, batch1/MNT2; GradScaler correction, end-window emission and lifecycle cleanup | Only 2-D trainable parameters; MNT1/batch>1 disables with a log; GPU and owner UI acceptance pending |
| `grad_timestep_cosine_sketch_dim` | Central default unchanged; API/YAML/edit bounds1..64; numerical k4/8 and statistical square-gradient regression | Estimated cosine, not fixed-model negative-transfer proof; cost depends on parameter shapes and k |

The prior shared cache gave square gradients the same left and right Gaussian
projection. Orthogonal E00/E11 then have sketched dot (row0 dot row1)^2,
with positive expectation1/k. Roles now have independent, privately seeded
projections held fixed across buckets/windows. A512-seed k8 regression verifies
the orthogonal mean and unit norm expectation. The ratio used for cosine is
still an estimate. Conditioning/noise draws and sequential optimizer updates
can differ within an MNT window; this is an observed-stream diagnostic.

Each ordinary hook observes its pass before GAS accumulation without modifying
the gradient. The small FP32 sketch is divided by that pass's GradScaler scale;
full gradients are not retained or upcast. Two bucket sketches per parameter
plus cached projections consume memory; no universal overhead claim is made.
Non-finite sketches omit the angle, failures leave backward unchanged, and
rearming/cleanup remove hooks and only owned fused observers.

Sixteen actual native full/LoRA runs cover GAS1/2, CPU scaler on/off and k4/8.
Independent FP64 sketch calculations match reported all/unet metrics. Enabling
the diagnostic leaves losses and final tensors bitwise unchanged. Step2 to4
resume preserves the final window metric and LoRA weights exactly; full weights
use an explicit3e-8 absolute bound. Four actual CPU-conductor fused runs cover
full/LoRA with Adafactor or AdamW optimizer groups and verify finite metrics
and automatic cleanup. Six request/YAML/edit cases cover k1/8/64 and rejected
0/65. Shared adversarial/statistical cases cover hook faults, scaler changes,
non-finite values and rearming. The final window's metric is ready before the
same step's row drain (steps2/4), avoiding next-step-only delivery. This readiness
check is not an actual database/UI acceptance receipt.

Frontend static review covers schema defaults, restored enabled recipes with
MNT1 (the checkbox remains accessible), input bounds, API types and diagnostic
help. Owner build/type-check/UI and physical GPU performance remain pending.

Main a1a14f9c adds private full-rank boundary feature fusion. Its initial teacher
fit and strict tensor reload do not establish public optimizer resume or Iris
acceptance. Subsequent matched Anima full training loses held-out figures and
distorts faces/bodies; that recipe is rejected as a default. No further Iris
adoption is made from this private experiment.


Follow-up main6598a0f4 documents matched222-exposure stability controls:
frozen-native structural learning and tenfold lower Full FT rates. Lower-rate
full training preserves held coarse compositions and a fresh private reload
matches755 tensors, while detail defects remain. This is a candidate recipe;
private reload does not establish public artifacts or optimizer continuation,
and P5/P6/public performance acceptance remain open. Iris adoption is unchanged.

Final verification:55 diagnostic/config/adversarial CPU cases plus254 related
memory/fused/MNT/metric cases and12 subtests pass; one CUDA-only case is skipped.
Changed Python files compile and real route imports leave CUDA uninitialized.
Census consistency passes:162 bounded CPU,5 bounded GPU,6 refusal-only,
44 foreign static,166 unassessed and2 notices, total385.


### Checkpoint input CPU storage and relocated continuation (2026-10-10)

| Option | Implemented subset | Acceptance boundary |
|---|---|---|
| `cpu_offload_checkpointing` | PyTorch saved-tensor hooks store checkpoint inputs on CPU and restore to the original device; native/residual trunk and PiT | Physical CUDA transfers/VRAM cost pending; ordinary CPU checks do not measure offload |
| `async_cpu_offload_checkpointing` | Pinned storage/non-blocking H2D restoration; takes precedence when both flags are on | D2H packing remains blocking; no speedup/overlap claim; hybrid structural checkpoint regions are excluded |
| Explicit checkpoint resume to a new output | Read optimizer/state siblings beside the selected Iris checkpoint, preserving run-owned destination saves | New tests cover single-file native full/LoRA; all artifact/legacy/EMA combinations are not newly accepted |

The optional region dispatcher keeps native checkpoint RNG/recomputation policy.
Prefix limits still apply to trunk regions; PiT follows its global policy. Eval
or checkpointing-off does not enter CPU storage. No Tensor copy custom autograd
function or reentrant checkpoint is introduced. Non-checkpoint regions and
hybrid structural module checkpoints retain their existing policy. The vendor
change and normalized file hash are recorded in UPSTREAM.md/manifest.

Eighteen native/residual × prefix(all/0/2) × blocking/pinned/both cases compare
outputs, input gradients, every parameter gradient and RNG state exactly with
standard checkpointing. Real saved-tensor pack/unpack hooks are exercised on
CPU, which proves policy/gradient behavior but not GPU residency reduction.
Twelve actual full/LoRA MNT2/GAS2 cases cover IID and stratified timesteps plus
three offload choices. Offload leaves loss and final weights bitwise unchanged;
step2 to4 resume with a new output preserves LoRA final weights exactly and
full weights within3e-8. Eight API/YAML/edit/default cases cover all boolean
pairs, and two raw-config cases reject non-booleans before model load. Two
physical CUDA tests check saved CPU/pinned storage and restored GPU gradients;
they remain pending in this CPU-only run.

The first relocated-resume attempt exposed a separate bug: state loaders looked
in the new output directory, restored weights alone and continued with fresh
optimizer, scheduler and RNG state. Explicit Iris checkpoint reads now resolve
its adjacent sidecars; legacy fallback stays in that same directory. Saving
still targets the new run output. IID/stratified continuation checks pass after
this correction; no tolerance was increased to hide the fresh-state failure.

Frontend static review covers central schema defaults, editable restored flags,
priority, checkpointing-off behavior, method scope and transfer semantics.
API booleans/defaults remain unchanged. Owner build/type-check/UI, actual GPU
performance and combinations with mutable Block Swap/compile/hybrid structural
modules remain pending. Main remains6598a0f4 as previously reviewed.

Final verification:356 CPU cases pass; two physical CUDA offload cases skip.
Changed Python files compile and real route/training imports leave CUDA
uninitialized. All vendored normalized hashes and census consistency pass.
Current census:164 bounded CPU,5 bounded GPU,6 refusal-only,44 foreign static,
164 unassessed and2 notices, total385. Owner build/type-check remain pending.


### Compilation settings and RNG-preserving fallback (2026-10-10)

| Option | Implemented and verified subset | Remaining boundary |
|---|---|---|
| `torch_compile` | All5 published modes including max-autotune with/without CUDA graphs; API/YAML/edit, raw validation; real CPU FX/AOT graphs and failure fallback | Production Inductor and CUDA graph speed/VRAM, compiled trainer optimizer continuation and full dtype/topology combinations pending |
| `torch_compile_dynamic` | Central nullable boolean default; null/false/true settings roundtrip; native two-shape CPU AOT forward/backward | All bucketing/curriculum shapes, GPU and UI acceptance pending |

The old UI offered max-autotune while OpenAPI listed only its no-CUDA-graph
variant. Both supported Torch mode names are now explicit in API, UI and types.
Iris rejects invalid raw modes/dynamic types before model load. UI uses schema
defaults and preserves explicit null/false/true dynamic choices. Existing gates
keep LoRA, Block Swap and architectures without a transformer eager. Compiler
setup and forward failures fall back; AOT backward errors propagate without
retry. Docs no longer claim every compiler failure is recoverable or a speedup
is guaranteed. Defaults remain off/null.

The old forward retry could draw random values twice after a partially executed
compiled forward. Iris captures Torch CPU/selected-CUDA generator state before
compile setup and each guarded forward. On failure it restores that state before
eager retry. Successful forwards retain their advanced RNG state. This does not
roll back mutable input/buffer/callback side effects or guarantee arbitrary
stateful module replay. CPU paths do not read CUDA RNG or initialize CUDA.
Dynamo suppress_errors is applied around the guarded compiled call instead of
being left enabled globally afterward; it is restored on success and failure.

Thirty full/LoRA ×5mode ×3dynamic request/YAML/edit cases check the published
contract. Two actual full trainer cases inject setup/forward failure after
random draws; stochastic-depth MNT2/GAS2 loss, final weights and Torch RNG match
pure eager exactly. Four existing-gate cases avoid compiler invocation. A
backward-failure case establishes propagation without a second forward.
Six real AOT-eager compiler cases exercise native checkpointing on/off and
three dynamic settings at two image shapes. Captured FX/AOT graphs exist;
outputs match exactly and every input/parameter gradient uses explicit
rtol1e-5/atol1e-7. State keys and parameter identity remain native. This is actual
CPU AOT graph evidence, not a mocked numerical result, and not production
Inductor/GPU acceptance. PyTorch warns that tracing ignores its cached checkpoint
context wrapper; the checked shapes/gradients pass, but broader cases remain
unaccepted. Owner frontend build/type-check/UI remain pending.

Main advanced to25ce07eb/3a9d15e6. Full-rank boundary fusion is now declared in
schema v2, reconstructed by public shared factories, exported/restored for Anima
with bounded named optimizer continuation and verified API declaration/count
roundtrip. It is no longer solely a private experiment. Defaults stay none and
broad quality/performance gates remain open. Iris still needs this new shared
operator port, its trunk/PiT grid math and full/LoRA save/resume/generation tests.
Its official config is trunk width2560 and PiT pixel width16 at patch16; packed
PiT stream width4096 follows current Iris rewiring ownership. Full-rank fusion
therefore adds19,660,800 trunk or50,331,648 PiT weights per boundary by3*width²,
before optimizer/workspace costs. These are static counts, not GPU acceptance.

Final verification:234 distinct CPU cases pass (228 configuration/trainer/
checkpoint/component cases plus6 previously completed real AOT cases). Two
physical CUDA offload cases skip. Changed Python compiles; real route/training
imports and tests leave CUDA uninitialized. Census consistency passes:166
bounded CPU,5 bounded GPU,6 refusal-only,44 foreign static,162 unassessed
and2 notices, total385. Owner build/type-check and GPU compile acceptance pending.


### Public full-rank feature fusion port for Iris (2026-10-10)

| Surface | Implementation and verified CPU subset | Pending acceptance |
|---|---|---|
| Declaration/factory | Port main25ce07eb: optional boundary fusion none/full_rank, central default none, layout hash/strict weights, old omitted-field lineage retained | All malformed/legacy artifact combinations beyond current strict tests |
| Iris trunk/PiT | Fine saved grid plus bilinearly restored actual coarse input/output, independent zero-output1x1 residual correction; PiT packed pixel channel ownership retained | Official-weight GPU gradients/quality/performance |
| Full training | RGB teacher initialization; float/INT8/ConvRot explicit materialization, structural updates and strict save/reload; single/sharded optimizer continuation | Full native/quantized dtype/swap/partition/EMA combinations |
| LoRA training/generation | All6 dense families own structural fusion weights once; update/save/native-or-hybrid restore; request-local generation module restoration, strength/range refusal | Packed decomposed pairs remain unsupported; broader GPU combinations |
| Public API/UI | ASGI schema/inspect/build/validate, counts/workspace and422 invalid-fusion refusal; inherited/none/full-rank editor, graph/count labels | Owner build/type-check/live UI and initializer job acceptance |

This ports the public declaration/factory/operator and editor changes, not the
private research hook or codec experiment. The shared runtime exposes actual
coarse input/output to each boundary's owned fusion. Missing/none keeps old
module state and topology hashes. Full-rank adds3*width² parameters and starts
with zero output; existing native blocks/widths and default recipes are retained.
The graph also consults validated server workspace for inherited fusion, so its
marker reflects the effective operator. Temporary forward storage is a logical
BF16 estimate per image grid/batch item, excluding autograd and kernel workspace.

Four independent Iris oracle cases cover checkpoint off/on and blocking/pinned
checkpoint-input policy. Explicit native block wrappers implement trunk pooling,
text preservation, coarse PiT conditioning and F.conv2d over the three fields,
without shared rewiring/fusion code. Outputs use rtol1e-5/atol1e-7; all native and
fusion/input gradients use rtol1e-4/atol1e-7. Every fusion gradient is nonzero.
These policy cases do not claim structural-module offload or GPU transfer.
Four additional learned-fusion cases establish exact all-gradient/input/text/
feature-capture parity for nested rectangular batches, CPU compressed skips and
encoder replay under none/full/selective-layer checkpointing.

Twelve fitted adapter cases cover6 dense families × native/hybrid resume;
structural parameters have unique optimizer ownership and remain full module
payloads, not adapted conv targets. Two actual shared dataset LoRA runs verify
explicit/latest optimizer continuation. Three actual full trainer cases cover
float, INT8 and ConvRot source initialization/materialization, optimizer restore
and preserved source/initialization provenance. Two full artifact cases verify
single/sharded strict weights and exact optimizer continuation. A public Iris
mixin generation/cancellation case includes nonzero fusion weights and restores
module identity and forward/topology ownership. ASGI requests verify declared
trunk/PiT counts and workspace; fixture-added weights are3*(64²+128²)=61,440.
These are tiny FP32 numerical receipts, not official-weight quality acceptance.

Static frontend review covers optional types, central inherited default,
remove-field behavior, dirty/pending/validation errors, revision guards for late
responses, graph placement and count/workspace interpretation. No owner build
or server restart is performed. Existing validated apply/cancel workflow owns
the selection.

Main fda69816 additionally reports bounded Anima public hybrid/codec performance:
hybrid alone is faster atB1/2/4 while increasing peak allocated storage; combined
codec behavior depends on batch size. Matched generation still has gridlike
noise/distorted figures with the Qwen codec, including the swap-only control.
Codec alignment/quality remains open and those results are not Iris evidence;
Iris produces native RGB and has no VAE. This fusion port does not adopt a codec
or claim the same measured speed/VRAM behavior.

Final verification:169 distinct CPU cases pass, covering the new Iris/shared
fusion cases and related Iris/Anima/Ming/Qwen/hybrid regressions. The real route/
training imports and tests leave CUDA uninitialized. Anima CPU-autocast and Ming
rotary-constructor deprecation warnings remain; they are not numerical failures.
GPU fusion acceptance and owner build/type-check/UI remain pending.


## Hybrid structural checkpoint input CPU storage

This extends the earlier native/residual checkpoint CPU-storage receipt. Iris
now forwards its blocking/pinned policy to hybrid down/up, local refiner,
skip capture/restore and full-rank boundary-fusion checkpoints. Trunk prefix
limits continue to govern native trunk blocks; structural-module checkpoints
retain their existing global activation-checkpoint policy. Disabled/eval paths
do not acquire CPU-storage hooks. Pinned mode wins when both flags are enabled.

The shared helper accepts an optional pin choice. Omitted choice preserves the
existing device-derived behavior for Anima/Ming/Qwen; Iris supplies its explicit
choice. No checkpoint state keys or module/optimizer ownership change. PyTorch
non-reentrant checkpointing owns recomputation and RNG. Encoder-replay prefix
input transfers retain their existing blocking behavior; this change does not
promise asynchronous skip/replay transfers, D2H overlap or measured speedup.

`backend/tests/iris_3b_hybrid_checkpoint_offload_test.py` verifies actual saved-
tensor hooks inside structural calls rather than inferring them from trunk
hooks. Tiny learned fusion, B2 rectangular grids, trunk prefix0 and full /
selective-layer checkpoint policies match all outputs, input/native/structural
gradients and RNG exactly for blocking, pinned and both flags. Eval and disabled
checkpointing invoke no storage hooks. Real full/LoRA MNT2/GAS2 stratified runs
update fusion parameters and match the no-offload loss/weight sequence exactly;
step2-to4 continuation in a different output directory matches LoRA exactly and
full parameters within3e-8. Encoder replay retains its existing all-gradient /
RNG contract for none/full/selective-layer policies. Separate helper cases
check omitted/false/true pin choice on CPU. Physical pinned memory, GPU transfer,
VRAM effects and official-weight quality/performance remain pending.

OpenAPI and the Iris training-panel explanation now include structural modules.
Static review confirms unchanged optional boolean API types, centralized false
defaults, explicit-false preservation and the existing update/edit flow. These
checkboxes create no new asynchronous operation, cancellation or error path.
Owner build/type-check/UI acceptance has not been run by the agent.

Main6bfe70ce compares frozen-body Anima single512 vs alternating512/256 fitting
with matched initialization, updates and random seeds. Mixed grids recover some
held small-grid figure outlines, but a two-person scene still fails and combined
codec grid texture remains. This supports keeping multi-grid initialization as
an acceptance item; it is not an Iris numerical/quality receipt or a default
promotion. An official-weight Iris held multi-grid quality comparison remains
outstanding.

Final verification:21 new CPU cases and276 related cases pass (297 total).
Fourteen physical-CUDA cases are skipped in this deliberately CPU-only suite.
Real route/trainer imports and the assertions leave CUDA uninitialized;
py_compile covers both changed backend modules and the new test. Existing
Anima CPU-autocast and Ming rotary-constructor deprecation warnings persist.
The385-option census still has166 bounded CPU and162 unassessed entries;
this turn expands two existing receipts rather than claiming new global parity.


## Native RGB crop auxiliary loss

Iris now consumes the shared crop auxiliary loss using predicted RGB
`x0=noisy-sigma*velocity` and detached clean RGB directly. It retains no fake VAE
and performs no normalization/decode round trip. The main velocity/reconstruction
loss remains unchanged; the enabled crop loss is added with its explicit weight.
L1, MSE, YCbCr-DC and frozen VGG LPIPS use the existing VaeLossBank. Central
false/zero defaults keep ordinary training unchanged. The six previously
unassessed crop settings now have bounded receipts, bringing the385-option
census to172 bounded CPU entries and156 unassessed entries.

| Setting | Iris behavior | Bounded evidence / remaining gate |
|---|---|---|
| enable / weight | Opt-in additive loss; false or zero avoids metric construction and crop RNG | Disabled-path equality; official-weight quality remains pending |
| metric | l1, mse, ycbcr_dc, lpips; unknown choices rejected | Independent3-metric loss/all-gradient oracle; actual cached VGG LPIPS and native full/LoRA continuation; hybrid LPIPS trainer pending |
| out_cells | Native RGB pixels, cropped side clamped to image size | Rectangular crop/full-image cases; active LPIPS needs configured side and actual image sides >=32 |
| margin_cells | Not applicable without a decoder; retained config has no effect | margin0/100 equal; UI hides the control for Iris |
| snr_range | Inclusive `((1-sigma)/sigma)^2` from actual shifted model sigma; empty, min, min/max or none/open bounds | Partial-batch/empty bands and endpoint controls; invalid, nonfinite, negative or reversed bounds rejected |

Frozen LPIPS construction runs in a private CPU RNG scope so the first lazy
construction after resume does not shift future noise/crop draws. Entirely
excluded SNR batches avoid constructing the metric. Auxiliary gradient-norm
measurement targets the original prediction, which keeps selected-batch probes
connected to both the auxiliary and main graph. PyTorch owns ordinary backward
and checkpoint replay. Existing native RGB diagnostic capture remains on its
own path, preserving the previous full-batch capture behavior.

The new test uses actual tiny Iris trunk/PiT outputs, explicit shifted-flow
schedule math and independent loss/gradient calculations. L1/MSE/DC real native
and learned-fusion hybrid full/LoRA runs use MNT2/GAS2/stratified sampling. Their
loss and weights match CPU-storage off/on exactly; relocated step2-to4 resume
matches LoRA exactly and full parameters within3e-8. Actual cached VGG LPIPS
also runs through native full and LoRA continuation. CPU FP32 receipts do not
establish lower-precision, GPU memory/transfer/performance or image-quality
acceptance, and do not cover every auxiliary-loss/optimizer combination.

OpenAPI previously omitted all six existing request fields; the spec now lists
their defaults, constraints, descriptions and examples. Live Pydantic schema
explains Iris units and restrictions. API/YAML/edit round trips preserve the
values. Raw settings and train() arguments receive explicit validation before
updates, while native image-size checks occur before LPIPS construction.

Static frontend review covers optional API types, schema-default loading,
explicit false/zero retention, metric/out-size validation, inherited margin,
and existing run-creation error/edit paths. Controls stay disabled until schema
defaults load, use pixels for Iris and hide decoder padding. No new job,
polling or cancellation path is introduced. Owner build/type-check/UI acceptance
remains pending.

The wider selection exposed the already-recorded historical crop-gradient test
limitation: object095206c0 is absent and its Z-Image fixture lacks the current
transformer_original attribute. Running the unmodified HEAD crop helper
reproduces that fixture failure (the SD1.5/SDXL current-gradient controls pass).
Those historical controls are not included in the acceptance count. Related
executable VAE/crop, x0, consumption-declaration, Iris MNT/checkpoint and RGB
diagnostic cases are verified separately. The first run found a native RGB
capture regression from the VAE-only shared diagnostic path; restoring Iris's
existing capture path resolved both unit and sample/debug/resume failures.

Main1e85d2e7 now wires `additional_resolutions` through Anima/Ming/Qwen
initialization, request defaults/geometry preflight, trajectory capture and UI.
It preserves single-grid draw order and update counts. This worktree has not
yet ported that public request/recipe to Iris; it remains a concrete integration
item, separate from this native RGB crop-loss implementation.

Final verification:67 distinct new CPU cases and198 executable related cases
pass (265 total), with40 subtests and2 physical-CUDA skips. Independent crop /
gradient-ratio cases were repeated after the final test additions, without
counting repeats as new cases. Changed backend files pass py_compile and real
API/trainer imports; CUDA remains uninitialized. Cached LPIPS uses the installed
VGG weights; its constructor emits existing torchvision deprecation warnings.
The census regeneration/check and diff whitespace check pass. Historical
crop-gradient fixture limitations described above remain outside this count.


## Public multi-grid hybrid initialization (2026-10-10)

Ported main d78be0e7 / 1e85d2e7's deterministic resolution scheduling,
recipe validation and public API/UI wiring. Iris prepares native RGB independently
at every grid, encodes captions once and captures native teacher trajectories
into separate grid buckets. No VAE is introduced. All four initialization owners
validate every grid before fitting; Anima/Qwen/Ming retain their native latent
preparation. The earlier paragraph marking this Iris port pending is superseded.

| Surface | Implemented and verified | Remaining boundary |
|---|---|---|
| Request / UI | Central additional_resolutions default []; at most3 distinct extra64..1024 square grids, multiples64; strict request and topology geometry preflight; JSON editor help and frontend types | Owner build/type-check/browser acceptance |
| Data and trajectory fitting | Each phase starts at anchor and cycles ordered grids; unchanged total updates; per-grid native RGB and shifted-flow schedule; bucketed teacher targets | Official-weight GPU quality/time/VRAM comparison |
| Reproducibility | Separate mixed-grid timestep RNG from shape-dependent noise; optional paired recipe fields and calibration hash; exact historical single-grid weights/record | Broader dtype/shape combinations |
| Artifact / downstream | Float, BF16, INT8 ConvRot, full_rank fusion fixtures; two-size generation; actual full/LoRA MNT2/GAS2 updates and relocated optimizer continuation preserve lineage | Official-weight mixed-grid downstream acceptance |
| Transaction / other owners | Iris preparation/teacher/fitting/save cancellation; exclusive job publication and rollback; Ming Design/Layer mixed-grid completion, cancellation and failure restoration | Full Anima/Qwen preparation requires their GPU execution; CPU tests do not establish it |

A phase's per-grid visits differ by at most one. If updates are fewer than the
number of grids, later grids are not visited in that phase; preparation still
covers all declared grids. Extra grids increase host memory and preparation
work, without increasing the fitting update count. Single-grid records omit
both additional_resolutions and resolution_sampling; requests cannot set the
output-only round_robin_v1 policy. The optional skip learning-rate multiplier
from other main work was not imported into this branch's existing phase ABI.

Validation:36 Iris/schedule CPU cases plus185 distinct related regression cases
pass (221 total). Independent RGB resizing/noising/time and teacher-target oracles,
legacy initializer exact equality, strict metadata/geometry/defaults, exclusive
jobs, native generation and real full/LoRA continuation are included. Ming's16
cases are counted once within the185 related cases. Initial new fixtures omitted
a required sampler and violated the existing2x hybrid topology restriction;
corrected fixtures use an explicit sampler and three valid nested2x regions.
Changed backend files pass py_compile and real API/initializer imports with CUDA
uninitialized. Frontend static review covers central defaults, JSON payload,
optional recipe types, pending-action guards, stale responses, errors, polling,
cancellation and output selection. Owner build/type-check was not run.

Main advanced through1052b64e and8b9cec83 during this work. The latter's constrained
codec affine-flow prototype achieves numerical flow closure yet retains clipped
colors and grid fragmentation in combined generation. It remains experimental
and is not an Iris native-RGB quality receipt or a production default. Existing
Anima held-prompt multi-grid comparisons likewise do not establish Iris quality.
The training-option census remains172 bounded CPU,5 bounded GPU,6 refusal-only,
44 foreign-architecture static reviews,156 unassessed and2 notices (385 total).
This initialization feature does not eliminate those remaining individual reviews.


## Recorded compressed-skip initialization rates (2026-10-10)

Ported main bede3ecd's skip_learning_rate_multiplier into Iris and the shared
initializer owners. It is a per-phase initialization setting, not a subsequent
full/LoRA training LR setting. The previously deferred phase ABI item is now wired.

| Surface | Implemented / bounded evidence | Remaining gate |
|---|---|---|
| Phase setting | Central default1; strict request accepts (0,1], rejects booleans/nonfinite/underflow; values below1 require compressed skips | Owner UI/build/browser acceptance |
| Optimizer ownership | Only rewiring_modules.skips uses multiplied LR; down/up/local/fusion keep phase LR; each parameter has exactly one owner; fresh optimizer/rate overrides enforced | Official-weight AdamW8bit/SR/transfer acceptance for Iris |
| Native Iris updates | Float / INT8 ConvRot, data-noising / teacher-trajectory, multiplier1/.25; independent single-SGD-step delta comparison, unchanged native weights and unchanged non-skip updates | CPU SGD scaling does not establish quality gains or long-run stability |
| Persistence / continuation | Native save/load retains explicit rates; real full/LoRA mixed-grid initialization, MNT2/GAS2 and relocated optimizer resume; REST dataset→exclusive job→status→inspection retains settings | Official-weight GPU mixed-grid continuation |
| Compatibility / rollback | Historical missing field remains missing in old records/hash; default1 keeps update values and flat optimizer order; failed optimizer override restores weights/RNG/grad state | New public default-bearing records explicitly include1 and therefore have new lineage content |

Public phase defaults are served through the existing schema and appear in the
advanced JSON editor. Frontend API types accept optional phase multipliers;
request spreading carries them intact. Static review covers central default
loading, JSON parse/API errors, busy/stale response guards, cancellation, result
selection and the distinction between initialization and subsequent training.
Owner frontend build/type-check was not run. The legacy exact-weight/record test
now explicitly supplies historical phases without the new optional field, rather
than generating those historical inputs from today's expanded API defaults.

Validation:92 primary CPU cases pass, including12 Iris-specific cases,
main's shared numerical/ownership/metadata rejection cases and existing mixed-grid
contracts. Related owner/export/fusion regression results are recorded below.
Changed backend files pass py_compile and real API/initializer imports with CUDA
uninitialized. Main's real Anima BF16/AdamW8bit/SR rate receipt is reference evidence,
not an Iris GPU receipt. No new topology or reduced-rate default is promoted.
Training-default census counts remain172 bounded CPU,5 bounded GPU,6 refusal-only,
44 foreign-architecture static,156 unassessed and2 notices, total385. This phase
setting belongs to initialization defaults, so it does not change those385 items.

Final receipt for this phase:92 primary plus156 distinct owner/export/fusion/
resolution regression cases pass (248 total); repeated earlier runs are not
counted again. The tests include the actual REST calibration dataset and worker
publication/inspection path, not only request serialization. Census generation
and check, changed-backend compilation/real imports and diff whitespace checks
pass. CUDA remains uninitialized. Existing Transformers/CPU-autocast warnings
remain; no production server or owner frontend build was started.


## Dataset rescan defaults and Iris consumption (2026-10-10)

Missing raw training configuration now persists the central rescan_before_training
default instead of null. The UI submission and selector also consult fetched
schema defaults; the selector is disabled with a loading placeholder before the
schema arrives. Explicit legacy booleans keep their existing path/off meaning,
and explicit null remains distinguishable in YAML. No API field or mode changes.

| Mode | Physical data / snapshot evidence | Iris training evidence |
|---|---|---|
| off | Deleted images are skipped by the snapshot reader; newly added images remain unindexed; DB captions stay unchanged | Native full/LoRA consume the surviving snapshot |
| path | Added/deleted paths trigger real reconciliation; caption-only edits alone do not trigger it | Native full/LoRA consume reconciled images/captions |
| smart | Path and newer sidecar caption mtimes trigger reconciliation | Native full/LoRA consume updated caption-only snapshots |
| force | Reconciliation occurs independent of drift | Native full/LoRA consume the refreshed snapshot |

Seventeen new CPU cases cover four modes × path/caption-only changes × full/LoRA,
plus central-default/legacy YAML preservation. They use physical RGB images,
sidecars, SQLite, the real scanner and get_dataset_items_fast. Only thumbnail
output is stubbed. Each snapshot then executes native Iris MNT2's two optimizer
updates with finite changed weights. Eleven existing scan cancellation-dispatch,
snapshot and orphan-cache cleanup cases also pass (28 total); these are bounded
CPU contracts, not live HTTP start/WS skip lifecycle acceptance. Initial new
fixtures used the wrong keyword-only helper signature and counted MNT2 as one
optimizer update; corrected fixtures use the existing helper and two-update ABI.

Static frontend review covers request types, schema loading, controlled select
state, explicit off/legacy booleans, submission fallback and existing create/edit
error paths. OpenAPI already documents the same four modes/default and legacy
boolean contract; no endpoint/parameter shape changed. Owner build/type-check/
browser, large datasets, concurrent filesystem mutation and GPU acceptance remain
open. Changed backend files pass py_compile and real API/config/runner imports,
with CUDA uninitialized. The census moves this one item from unassessed to bounded
CPU:173 CPU,5 GPU,6 refusal-only,44 foreign static,155 unassessed and2 notices,
total385. This does not establish complete dataset_configs or live rescan coverage.


## Foreign-key feasibility assessment (2026-10-10)

[The source-scope audit](../audits/IRIS_3B_FOREIGN_OPTION_SCOPE_AUDIT.md) assesses33
previously unassessed architecture-specific settings against handler, loader,
objective, adapter and UI dispatch. They belong to Anima/Lens/Ideogram4/MiniT2I/
Krea2/Ming/SenseNova/Qwen/H3 components; serializing their keys does not connect
those components to Iris. They are recorded as foreign-architecture static
reviews, not CPU/GPU implemented features or runtime refusal acceptance.

The audit explicitly retains shared partition aliases and legacy CFG dropout
spelling as open work. Comparable Iris fine-grained scopes, scratch initialization,
fused ConvRot kernels and custom schedule behavior also remain implementation
questions rather than being declared complete through foreign-key classification.
No backend/UI/default behavior changed. The census is173 bounded CPU,5 bounded
GPU,6 refusal-only,77 foreign static,122 unassessed and2 notices, total385.


## Nondefault adapter options and UI editor (2026-10-10)

The existing architecture-neutral adapter_config path now has a JSON editor in
LoRA/ReLoRA settings. The editor reads reset values from the training schema;
legacy null stays unspecified until edited. Invalid JSON/non-object drafts block
run create/edit and preset save. External restored values and remounts clear stale
validation state; valid drafts preserve typing without canonical reformatting.
Controls are disabled while saving or before defaults arrive. Algorithm-specific
key validation remains in the shared backend contract; incompatible stale options
are refused there, not silently discarded. No REST/default shape changed.

Ten new CPU cases exercise LoKr and decomposed LoKr with factor=1 and
decompose_both=false, or factor=4 and decompose_both=true. Actual Iris dataset
training changes branch weights, preserves options metadata and selected tensor
geometry, restores saved branch factors and continues updates. Generation tests
also compare trained output against loaded adapters and verify stack/cancellation
cleanup. Two cases refuse factor options on LoRA/LoHa before model lookup.
Twenty-one existing adapter cases pass alongside them (31 total), with real API
import and py_compile and CUDA uninitialized. This proves the bounded FP32 tiny
subset; it does not establish exact optimizer continuation, all option values,
production GPU quality or packed decomposed support.

Frontend static review covered API/request types, schema defaults, restored null,
controlled draft/error state, LoRA method visibility, preset and run save guards,
request pending state and existing response errors. Owner build/type-check/browser
acceptance remains pending. The census is174 bounded CPU,5 bounded GPU,6
refusal-only,77 foreign static,121 unassessed and2 notices (385 total).


## Generation and training-preview noise schedules (2026-10-10)

The existing schedule_type/sample_schedule_type controls now reach the Iris
runtime instead of being inert or omitted. The shared training capability map
opens the existing frontend schedule select; its legacy sgm_uniform value has an
explicit Uniform label. Generation panels already carry schedule_type through
requests, queues, loop steps and parameter restoration. No new API/default field
was introduced. OpenAPI describes the Iris contract before consumer edits.

| Selection | Flow grid | Verification |
|---|---|---|
| uniform / legacy sgm_uniform | Unmodified pinned upstream shifted uniform arithmetic | Zero-tolerance native solver equivalence; independent grid checks |
| karras | rho7 interpolation between shifted maximum and first positive training sigma, then zero | Independent scalar formula; all3 native samplers and full/LoRA previews |
| exponential | Log-space interpolation of the same positive endpoints, then zero | Independent scalar formula; all3 native samplers and full/LoRA previews |

These are flow sigmas, not VP noise ratios. The two named schedules retain the
resolution-dependent shift in their endpoints; they are SushiUI extensions, not
official Iris quality recommendations. Partial denoising and fixed-step slicing
consume the selected grid. Unknown schedules fail before text encoding. Native
Uniform keeps the previous output exactly, including default/legacy previews.
Actual preview PNGs now record the consumed schedule; YAML/runner roundtrips keep
all supported spellings. Full/LoRA preview mode restoration and real3-step
progress callback arrival are verified.

Forty new CPU cases plus213 existing Iris native/generation/CFG/NAG/image-control
cases pass (253); the final40 with61 shared plumbing cases also pass (101), for314
distinct cases. Changed backend files pass py_compile and real API imports with
CUDA uninitialized; OpenAPI parses. An initial negative-test fixture omitted
required SampleContext fields; it was corrected. Shared plumbing's3 pre-existing
failures were stale Ideogram capability expectations and a callback AST checker
that only recognized keyword forwarding. It now resolves module-level/local ops
imports and consumed context forwarding; no other model's production behavior
changed. The actual Iris callback test complements this static contract check.

Frontend static review covered existing API types and multipart submissions,
generation queue/loop/restoration paths, capability-gated preview controls,
central/legacy defaults and existing error/cancellation restoration. Owner build,
type-check/browser and official-weight GPU/visual quality remain pending. The
census is175 bounded CPU,5 bounded GPU,6 refusal-only,77 foreign static,120
unassessed and2 notices (385 total); this is not complete option parity.

Main was reviewed through2ae9735f. Changes since8b9cec83 concern experimental
spatial codec flow/covariance calibration and quality-trend evaluation, not the
public production initializer. No experimental codec policy is exposed to Iris
here. The owner's updated quality policy applies: evaluate matched improvement
trends over training; a bounded short probe cannot rule out longer recovery, and
loss reduction alone does not prove visual improvement.


## Training attention registry and resume fidelity (2026-10-10)

Iris already executes the conduit on every training load. Previously, the shared
pre-migration resume fallback resolved an omitted attention_impl to diffusers and
persisted that value before Iris loaded. The actual kernel route was conduit, so
the stored registry was inaccurate. Iris now resolves omitted/null settings from
the central default and validates conduit only before native/TE weight loading;
explicit diffusers/unknown values are refused regardless of strict_validation.
Config-only invalid values cannot be masked by a valid constructor argument.
The constructor's original request remains distinguishable from the shared
compatibility resolution. Actual resolved state agrees in trainer, config and
saved YAML; persistence happens after successful model initialization/REPA setup,
so refused requests do not rewrite existing configs. Other architectures retain
their existing fresh/resume resolution.

| Setting source | Iris fresh / resume | Verified boundary |
|---|---|---|
| Omitted or null | conduit | Actual full/LoRA train/save/restore/update; YAML reflects execution |
| Explicit conduit, constructor or config | conduit | Same actual paths; config and constructor inputs covered |
| Explicit diffusers / unknown | Refused | API, direct constructor and config-only entry paths, before weights load |
| Other architectures' omitted legacy resume | Existing compatibility resolver | Shared constructor with stub loader, persistence after success; no other model's GPU claim |

The frontend exposes Iris's conduit-only selector, reads its fallback from the
training schema, preserves controlled loading state and visibly retains an
unsupported saved value until the user selects conduit. Old Iris YAML that
explicitly recorded diffusers must be corrected to conduit; the backend does not
silently accept a requested registry that has no execution path. Existing create,
edit and preset payloads retain this field; the request type and OpenAPI now
explicitly describe the already-supported nullable input. Owner build/type-check/
browser remain open; frontend validation/default/state/save/error paths were
statically reviewed.

The downstream generation route also uses the shared attention-vocabulary guard
before lifecycle start, followed by Iris's dense-backend restriction before model
loading. Actual ASGI cases confirm400 for unknown or non-dense backends. The test
app now registers the same error handlers as main; its initial failure on the
shared custom exception was missing fixture registration, not an unhandled error
in the production app.

Forty new registry cases cover raw refusal, strict/non-strict API contracts,
constructor/config refusal without YAML mutation, actual native full/LoRA
fresh/resume state and further updates, plus six stub-loader shared resolution
cases. Two additional downstream HTTP cases verify pre-load refusal. Final
related gates pass177 cases and71 subtests;24 existing Iris attention/full-resume
cases also passed separately (201 distinct cases, not a sum of overlapping runs).
Changed backend files pass py_compile and real imports with CUDA uninitialized;
OpenAPI parses. This is a bounded CPU contract, not external-kernel/GPU acceptance.
The census is176 bounded CPU,5 bounded GPU,6 refusal-only,77 foreign static,119
unassessed and2 notices (385 total).

Main was reviewed through8ed4fda9. Its new commits report prompt-dependent Anima
codec Full FT trends and separate current acceptance from historical probes;
there is no new production initializer code to port in those commits. Matched
improvement trends remain the quality criterion, and Anima's probe results do
not establish Iris GPU quality.


## Native RGB online image augmentation

Iris already resolves saved latent cache recipes to `onthefly_gpu` before
collector setup: there is no VAE. Online images therefore remain active with
an old `pre_encoded_cache` recipe. API documentation and the enabled section's
Iris notice now explain that effective mode. Raw direct-trainer enable values
must be real booleans before model loading. The 31 Danbooru option defaults in
the shared trainer now resolve from `TRAINING_DEFAULTS` rather than duplicate
literals (33 lookup sites).

An actual tiny native Iris full/LoRA CPU receipt covers four text modes, two
saved latent modes and injection interval/ratio1 and2. The real collector
parses queries, constructs deficiency queries, selects weighted paths, accepts
compressed PNGs, assigns buckets, caps its buffer at5, truncates caption tags
at3, appends Rating and positive/negative Quality, and drains a same-bucket
batch. The shared loop decodes those RGB bytes and encodes their captions;
the real Iris train step changes parameters and saves the target step. API and
YAML round trips preserve all31 configured nondefault values. Caption recipe
options are forwarded into the real processor; this does not establish every
shuffle/dropout probability independently. The transport and initial scheduling
are stubbed: no live network, background-worker, bandwidth, speed-monitor,
cooldown, real-weight GPU or owner UI acceptance is claimed. The speed settings
receipt covers forwarding only, and collector startup remains best effort.

The target-step exit previously called cleanup without stopping the collector.
Cleanup now stops it on that path too, and remains safe on a repeated cleanup.
Epoch/error/interrupt paths retain their existing stops. The tests assert the
actual collector stop event at the target-step return, before the test's final
cleanup. Final gates pass106 distinct CPU cases, including39 new online cases; py_compile,
real imports, OpenAPI parsing and the generated census check pass with CUDA
uninitialized.

Frontend static review confirms the existing API types, central schema default
hydration, PARAM_KEYS request/copy/preset preservation and shared submit error
handling. The optional notice has no request or cancellation state. Owner build,
type checking and browser acceptance remain pending.

The census now records207 bounded CPU,5 bounded GPU,6 refusal-only,77 foreign
static,88 unassessed and2 notices (385 total). These31 new bounded assessments
are not a declaration of full online augmentation parity. Main was reviewed
through `cabd0c03`: new matched codec quality and API lifecycle receipts change
no production initializer code to port. Anima quality receipts do not establish
Iris quality; applicable initializer code already ported remains in this branch.


## Folded BlockSkip for the native Iris trunk

| Surface | Implemented behavior | Remaining acceptance |
| --- | --- | --- |
| `blockskip_enable/front/back` | Two-stream detached span residuals; both dual and single middle blocks train | Official-weight GPU memory/time and quality |
| Parameter ownership | Skipped blocks receive no gradients; parameter/adapter ownership stays intact | No optimizer exclusion or retroactive moment removal is claimed |
| Pixel refinement and REPA | PiT remains trainable; REPA taps must be in the middle | Real teacher/GPU combination coverage |
| Save/resume | Actual full/LoRA with MNT2/GAS2, checkpoint on/off, skipped tensors unchanged | Broad dtype/optimizer combinations |
| API/frontend | Depth preflight, mutual-exclusion gates, central defaults, request/copy/preset keys and schema-backed controls | Owner build/type-check/browser review |
| Composition | Native topology; existing residual/hybrid, TREAD, stochastic depth and Block Swap incompatibilities retained | Implement composition where feasible in later work |

The previous Iris train step never forwarded the shared `blockskip_config`.
It now dispatches native training to a two-stream fold. A full no-grad trunk
pass captures span boundaries, then only the middle is replayed with gradients;
image and text residuals both re-enter. This preserves the complete network's
forward within floating-point tolerance and replaces skipped-block Jacobians
with identities. It is an approximate training gradient, not full-network
backprop. Embedders, shared modulation and PiT keep their applicable gradients;
skipped blocks remain owned and retain any previously allocated optimizer state.

The middle replays the CPU/current-device RNG state captured at its boundary.
A fork restores the full-pass state before PiT execution, including when the
middle raises. A zero/zero recipe uses one ordinary gradient pass. Eval and
sampling ignore the fold. Capture requests in skipped spans are refused; the
shared REPA gate enforces the same depth restriction before loading a teacher.
Raw configuration booleans and nonnegative integer spans are validated, and an
empty middle is refused from header inspection before weight loading in both
API and direct constructors. Existing rewiring gates remain in force.

Independent CPU receipts compare forward, RNG and all parameter gradients to a
one-pass oracle whose skipped block outputs use identity Jacobians. Both float
and actual ConvRot additive branches are tested. The test injects dropout into
LoRA down projections with nonzero up weights: the shared production LoRA does
not expose a dropout option, and assigning a `lora_dropout` attribute would not
exercise it. This controlled stochastic probe verifies replay rather than
claiming a new public adapter option. Actual full/LoRA save/resume tests use
ordinary production adapters, MNT2/GAS2 and checkpoint on/off. Middle REPA taps
receive model and projector gradients; skipped taps refuse. API-generated YAML
and edits preserve span values and an explicitly cleared enable flag.

The frontend reads the new capability feature instead of architecture-name
checks. It resolves all three values from the schema, disables edits until
schema hydration and during submission, and preserves them through request,
run copy, preset and edit paths. Unsupported methods/architectures are declared
centrally. OpenAPI describes the effective ownership and supplies capability
examples. Static review covers these paths and shared error/cancellation handling;
owner build/type-check and browser acceptance remain pending.

The option census is210 bounded CPU,5 bounded GPU,6 refusal-only,77 foreign
static,85 unassessed and2 notices (385 total). Main was reviewed through
`f9c44b60`; its latest bounded hybrid compute/trend assessment changes documents
only, with no new initializer code to port. Owner UI review and long-training
image quality remain separate, and those Anima receipts do not prove Iris quality.


Final Folded BlockSkip gates pass111 CPU cases and26 subtests, including78 new
Iris cases. The non-overlapping related generation/training/REPA/rewiring/
quantized/checkpoint gates pass202 further cases:313 distinct cases total.
Changed backend files pass py_compile and real API/capability imports with CUDA
uninitialized; OpenAPI parsing, census regeneration/check and diff checks pass.
No GPU memory/time/quality or owner frontend build/type-check receipt is added.


### Local real REPA teacher sources and strict projector restoration

The `siglip2` source's existing AutoModel route and the tagger file/directory
routes now have real local teacher receipts. The fixture is a randomly initialized,
fixed-resolution Transformers SigLIP with hidden width16 and input16; it is not an
official pretrained SigLIP2 acceptance test. Teacher construction, loading and
forward are real and offline; the frozen Qwen conditioning fixture remains tiny.
Native/hybrid Iris × Full/LoRA × three sources train with MNT2 and GAS2, keep
teacher weights and gradients frozen, update denoiser/projector, save projector
weights, restore optimizer/projector and continue from step2 to step4.

Iris rejects an existing unreadable, nonfinite, shape-incompatible or key-incomplete
projector instead of silently replacing it. The constructor closes its writer
on that failure. Missing sidecars still announce a fresh head, allowing REPA on
older bases. Other architectures retain their existing restore fallback.
The adapter foundation test now checks Iris's ReLoRA wrapper delegates to shared
checkpoint saving, both with and without base lineage, rather than assuming
function identity. Eleven REPA config fallbacks use central training defaults.

The raw contract refuses invalid source, latent-stem target and negative or
noninteger profile counts before Iris weight loading. Public request tests cover
source value retention and source/target refusals under both strictness settings.
CPU profiling warns once and allocates no CUDA events; CUDA timing and overhead
are still unverified. The SDXL VAE latent stem path is foreign to Iris and unused
for its pixel target, not independently forbidden as a path.

Frontend static review confirms existing request types and PARAM_KEYS preserve
teacher paths/source/profile through request, copy, preset and edit. Schema values
feed the controls; the SDXL-only latent-stem option is disabled for Iris. The new
Iris notice describes frozen RGB alignment and strict projector restoration.
Submission errors/cancellation continue through shared handlers. Owner build,
type-check and browser checks remain pending. No GPU quality receipt is added.

The updated census is214 bounded CPU,5 bounded GPU,6 refusal-only,78 foreign
static,80 unassessed and2 notices (385 total). Main remains reviewed through
`f9c44b60` with no newer production U-Net initializer to port.

License rechecked against the official [weight model card](https://huggingface.co/speridlabs/iris-3b)
and [code LICENSE](https://github.com/speridlabs/iris-3b/blob/main/LICENSE): both
state Apache-2.0. Existing preserved LICENSE/NOTICE and provenance remain intact.


Final REPA/source gates pass110 cases; public/component/objective/BlockSkip gates
pass219 cases, with26 shared cases:303 distinct CPU cases total. All changed
backend/test modules pass py_compile and real API imports with CUDA uninitialized.
OpenAPI parse, regenerated census/check and git diff checks pass. The existing
anyio assert-rewrite warning does not affect these assertions.


### Full-KV query chunks for native Iris attention

The existing `qwen_full_kv_query_chunk_tokens` training setting now applies to
Iris. Its legacy name is retained for API/YAML/preset compatibility. Every routed
joint, single-stream and pixel-head attention site splits only query rows;
K/V and their original masks remain complete for that site. A positive limit
uses the final partial chunk too; zero or a limit above the row count takes
one dispatch. NAG runs once on the concatenated output. This does not add a
windowed or partitioned K/V approximation.

Vendor 2D masks are SDPA query/key matrices, while the shared conduit interprets
2D as batch/key. Iris now expands these score matrices before dispatch and slices
query-dependent bool/additive masks along their query axis. Four-dimensional
key-only masks continue to broadcast. The raw training contract refuses bool,
negative, float and string limits before weight loading; the existing API's
nonnegative integer constraint and central default remain unchanged.

Independent FP64 attention/gradient oracles check FP32/FP16/BF16 inputs, GQA,
key-only/query-dependent/matrix masks, fully masked rows, limits1/4/30 and final
partial chunks. Native/INT8 ConvRot whole-model output, input and remaining
parameter gradients match unchunked execution with and without activation
checkpointing. Dispatch probes confirm full K/V objects are retained.
Native/hybrid Full/LoRA × checkpoint on/off train with MNT2/GAS2, execute queries
of at most3 rows, save at step2, restore optimizer and continue to step4.
Temporary sampling routing restores the exact training closures; this is a
context-restoration receipt, not a new sample-quality acceptance.

The setting is exposed for Iris in TrainingConfig. Existing API type, PARAM_KEYS
and config-generator vocabulary preserve request/copy/preset/edit values;
public YAML/edit tests retain3 and reset to0. Controls read schema defaults and
are disabled before hydration or during submission. UI static review corrected
the architecture gate to this control alone, with guidance objective ownership
unchanged. Errors/cancellation remain shared paths. Owner build/type-check and
browser verification are pending.

The final gates pass277 distinct CPU cases, including76 new query-chunk cases.
Four external backend/autocast cases use the registry's real dispatch with a
mocked Flash kernel implemented by native SDPA, so they prove routing/dtype
rather than actual CUDA kernel acceptance. The related native attention, NAG,
packed NAG, guidance and REPA gates pass. Changed backend modules pass py_compile
and real API/ops imports with CUDA uninitialized. No CUDA time, peak-memory,
Flash benefit or image-quality claim is added.

The census is215 bounded CPU,5 bounded GPU,6 refusal-only,78 foreign static,
79 unassessed and2 notices (385 total). Main remains at `f9c44b60`; no new
production U-Net/hybrid initializer needs porting in this turn.


### Native RGB component boundaries and dormant settings

Iris now refuses an explicit VAE bundle, nonempty VAE swap source, active legacy
codec alias or raw VAE path before native weights load. Null/false bundling,
empty source and the shared legacy neutral values (none/sdxl) remain compatible.
The contract is enforced for Full/LoRA and both API strictness settings. This
closes a path where explicit bundling or a raw swap could otherwise be ignored;
it does not implement pixel-to-codec migration. The shared VAE alignment registry
now explicitly excludes Iris, and its architecture coverage invariant passes.

Fourteen previously unassessed options have individual evidence. VAE dtype,
SDXL micro-conditioning and source-disabled calibration settings remain dormant.
The shared loop records image size/crop metadata for Iris too, but no SDXL
conditioning argument reaches its native forward. Three dtype spellings × two
micro-conditioning values × Full/LoRA execute MNT2 updates with VAE absent,
frozen Qwen parameters and gradients, DiT/adapter-only optimizer ownership,
step2 native saving, optimizer restoration and step4 continuation. Saved weights
and metadata have no VAE component. Positive text/image/vision encoder LRs are
retained in recipe/YAML but do not create optimizer groups for frozen or absent
components. Their present exclusion does not claim future encoder training is
impossible; DiT/conditioning-bridge LRs remain supported.

MiniT2I's deprecated label-drop spelling resolves to Iris's architecture default.
Its simultaneous explicit use with cfg_uncond_drop_rate still refuses under the
shared resolver; Iris's native CFG setting is cfg_uncond_drop_rate. Legacy
single-key compatibility is measured. MNT2 checkpoint receipts use complete step2/step4
windows, rather than assuming a one-update window.

The frontend explains native RGB ownership, dormant VAE/encoder settings and
provides a schema-backed action to clear restored bundle/swap/legacy aliases.
It preserves unrelated recipe values, disables the action before schema hydration
and during submission, and feeds the usual request/preset/edit handlers. VAE and
swap controls remain hidden by central capabilities; API errors and cancellation
use existing handlers. This is static review, with owner build/type-check and
browser checks still pending. OpenAPI documents the refusal and dormant fields.
Two config-generator fallbacks now read central defaults.

Final gates pass165 distinct CPU cases, including43 new boundary/ownership cases,
shared component refusals, codec registry coverage, CFG resolution, bridge
ownership and config-generator regression. Changed backend/test modules pass
py_compile and real API imports with CUDA uninitialized; OpenAPI parse, census
regeneration/check and diff checks pass. No new GPU or sample-quality acceptance
is claimed. Main is still reviewed at f9c44b60.

The census is215 bounded CPU,5 bounded GPU,9 refusal-only,89 foreign static,
65 unassessed and2 notices (385 total). The 14 classifications describe current
Iris execution and supported boundaries; they do not turn unused settings into
implemented capabilities.


### Legacy execution settings, GPU pinning and deprecated network field

An API request carrying only use_flash_attention=true previously acquired the
native backend default before compatibility resolution, losing the caller's
selection. Typed API normalization now resolves a missing/null string selector
from the legacy flag and derives its mirror from the authoritative string.
Explicit selectors retain precedence. Iris raw training config now uses the
same priority instead of losing a legacy flag to the constructor's default.
Resolved canonical backend and mirror are persisted beside attention_impl and
TQ policy, making subsequent saved-config restoration stable. The raw contract
refuses malformed flags/backends before native weights load. Shared API, config
and constructor defaults for the legacy flag read the central declaration.

Thirty-two API/YAML cases exercise old boolean and typed string-boolean inputs,
omitted/null/explicit selectors and Full/LoRA. Eight real tiny Full/LoRA runs
cover constructor/raw-config/explicit-native/config-alias selection with MNT2,
GAS2, canonical YAML persistence, updates, step2 saves and optimizer restoration
to step4. Flash registry functions are replaced with native SDPA for these CPU
receipts; they do not establish CUDA Flash execution or performance.

GPU pinning is architecture-neutral. Iris Full/LoRA × None/0/2 preserves the
choice through request and YAML, clears it on edit, and invokes the real
TrainingProcess start path with only subprocess spawning/log monitoring mocked.
The generated child environment selects the corresponding entry from the
parent's visible UUID list; the parent's environment stays intact. No GPU child
or server is started. Runtime REST start guards and actual device selection or
multi-GPU throughput are not claimed by this bounded receipt.

The legacy network_type API field is not consumed for dispatch. It is now
explicitly deprecated with no-effect documentation; training_method selects the
network kind and adapter_algorithm selects its algebra. Tests retain the old
field while proving its values cannot override Full/LoRA YAML network.type.
This is disclosure of an unused compatibility field, not another supported
adapter choice.

Frontend preset restoration treats null selectors like omitted selectors and
keeps the mirror consistent for native aliases and other explicit backends.
Eighteen Node cases execute the real pure trainingParams module through builtin
TypeScript type stripping, without a project build/type-check. Static review
covers PARAM_KEYS/pass-through, preset/copy/edit paths, the existing GPU selector's
visible-index and missing-value handling, and shared error/cancellation ownership.
Owner browser/build/type-check and CUDA kernel acceptance remain pending.

Final backend gates pass158 CPU cases and6 subtests, including60 new Iris
execution-option cases, related attention/registry/default/config/GPU-pinning
regressions. Changed backend/test modules pass py_compile and real API imports
with CUDA uninitialized. OpenAPI parsing and regenerated census/check pass.
Main remains reviewed at f9c44b60.

The census is217 bounded CPU,5 bounded GPU,9 refusal-only,89 foreign static,
62 unassessed and3 notices (385 total). Evaluation and implementation continue;
these counts are bounded evidence rather than complete capability acceptance.


### Physical multi-dataset selection and dormant latent swap interval

`iris_3b_dataset_options_test.py` adds six CPU cases. Full/LoRA public
structured dataset IDs go through YAML generation, the real DB-backed YAML
resolver, two physical PNG/sidecar scans, and real cached snapshot loading.
Both distinct dataset identities and image pixel values reach actual Iris
train_step, optimizer updates and step-2 checkpoints. The trainer-facing
wrapper is a fixture; this does not verify live REST creation, the nested
TrainRunnerDataset wrapper or a runner subprocess. This receipt uses empty
caption_types and filters. Shared filters have no training execution consumer
and are omitted by the dataset YAML extractor; non-empty filtering remains
unimplemented. Dataset method-specific task_views and VE objectives are not
proven by the generic selection receipt. Existing selection/caption resume
and physical rescan receipts remain separate evidence.

For native Iris, saved swap_onthefly and pre_encoded_cache modes resolve to
on-the-fly RGB. Full/LoRA with saved intervals 1, 7 and 256 round-trip through
API/YAML and produce bit-exact equal updated model states. A latent disk-cache
entry tripwire remains untouched. This interval has no Iris VAE buffer to
control. API/OpenAPI descriptions and the frontend RGB notice disclose the
boundary. API, YAML generator, runner fallback and BaseTrainer defaults now
read the central TRAINING_DEFAULTS definition; their value stays unchanged.

Frontend static review covers the multiple-dataset add/select/reset paths,
request filtering of unset IDs, restored preset selection, DatasetConfigItem
API types, PARAM_KEYS restoration and the existing VAE capability gate that
hides Iris latent controls. Error/cancellation paths stay shared. The RGB
notice now explicitly states that the latent swap interval is unused.
Owner browser/build/type-check remain pending; no frontend build is claimed.

Verification passes 88 CPU cases and 26 subtests: six new dataset-option
cases plus actual Iris full training, dataset continuation/rescan, common
config refactor/cache wiring and config edit preservation. Changed backend
modules pass py_compile and real API/runner imports with CUDA uninitialized.
API/BaseTrainer default assertions, OpenAPI parsing, diff whitespace and
regenerated census/check pass. Main is reviewed at f9c44b60, unchanged since
the previous receipt; there is no new production U-net initializer to port.

The census is 218 bounded CPU, 5 bounded GPU, 9 refusal-only, 89 foreign
static, 60 unassessed and 4 notices (385 total). Remaining option evaluation,
implementation and owner acceptance gates continue; this is not completion.


### Block-swap pin requests and optimizer host-residency wiring

`iris_3b_host_memory_options_test.py` adds sixteen CPU cases. Full/LoRA,
AdamW/Lion ring-buffer, false/true choices go through public API/YAML and the
real optimizer factory/constructor. The selected optimizer owns the trainer's
persistent HostOptimizerStateAllocator when enabled; it has no allocator when
disabled. CUDA extension loading and map initialization are mocked. State is
lazy: this receipt proves constructor/ownership wiring, not actual 8-bit state
allocation, ring-buffer updates, physical pinning or GPU memory savings.

Ordinary AdamW now reports optimizer_state_host_resident as an unsupported
option, alongside the other ring-buffer-only options. Full/LoRA tests execute
CPU updates, restore saved moments and continue step2 to step4 with no host
allocator. Malformed raw booleans are refused before Iris weights load.
The frontend shows a restored host flag on a non-ring optimizer and offers a
schema-default reset, disabled during loading/submission or before defaults
arrive. This flag does not turn another optimizer into a ring-buffer optimizer.

The separate use_pinned_memory option round-trips into actual Iris trainer
construction. Existing native trunk/Pixel-head conductor snapshot tests now
exercise both values with a fixture conductor, preserving wrapped block
ownership, hooks and setup-once behavior. The real shared conductor requests
pinning and may fall back to unpinned CPU buffers. No block swap means no active
block buffers. API/OpenAPI and the Iris checkbox disclose this boundary and
separate it from optimizer host state. API/generator/runner/BaseTrainer defaults
now read the central definition, with no default-value change. CUDA block swap,
physical pinned allocations and transfer throughput remain unaccepted here.

The wider shared host-state resume suite exposed stale fixtures: healthy CPU
buffers were unpinned despite the strict residency contract, and the file-load
probe lacked the current sidecar resolver. Healthy CPU fixtures now explicitly
simulate a pinned tensor for the census; CUDA tests retain real allocation.
An actual unpinned CPU tensor must still fail the real residency guard. The file
probe borrows the real sidecar resolver. Production residency checks are not
weakened. These simulated CPU receipts cannot support physical pinning claims.

Frontend static review covers API types and parameter restoration, ring-buffer
selection, block-swap visibility, the existing loading state, schema hydration,
reset actions and shared submit/error/cancellation paths. Owner browser/build/
type-check remain pending. Main remains at f9c44b60 with no new production
U-net initializer since the previous review.


Final verification passes192 CPU cases and8 subtests, including16 new Iris
memory-option cases, native block ownership/replay, optimizer-option refusals,
shared allocator wiring/resume and common config regressions. Eight explicit
CUDA tests are skipped, not accepted. Changed backend/test modules pass
py_compile and real API imports with CUDA uninitialized. OpenAPI parsing,
diff whitespace and regenerated census/check pass.

The census is220 bounded CPU,5 bounded GPU,9 refusal-only,89 foreign static,
58 unassessed and4 notices (385 total). Evaluation and implementation continue;
owner UI and hardware acceptance remain separate gates.


### Foundation ReLoRA moment pruning and continuation

`iris_3b_relora_pruning_test.py` adds18 CPU cases. Six actual Iris foundation
runs cover magnitude/random pruning and ratios0/.5/1 with ordinary FP32 AdamW,
merge every2 steps and restart warmup0. Public API/YAML carries the chosen
strategy and fraction. At every real reset, an independent sorted-percentile
or seeded-random reference verifies each selected moment exactly, while step
counters remain unchanged. Zero preserves the moments; one clears them.
Magnitude removes ties at its threshold, so the exact removed proportion is
not promised. Only floating standard AdamW moments are covered; quantized
8-bit moment pruning is not accepted by this receipt.

Step2 bundles restore their optimizer state and continue to step4. RNG, step
counters and optimizer param-group settings are compared strictly. FP32 model
and moment continuation uses absolute2*float32-epsilon (~2.384e-7), with no
relative tolerance. The random/.5 case exceeded the older foundation resume
bound1e-7 by reaching ~1.34e-7, so this receipt is explicitly not bit-exact
floating continuation. The reset-time independent oracle remains exact.
Existing general foundation continuation tests keep their previous1e-7 bound.

Pruning ratio validation now rejects malformed raw values and nonfinite or
out-of-range fractions before trainer model guards, and before generating the
base YAML. Public API bounds match the OpenAPI contract. API, config generator,
runner, trainer and shared reset helper use the central default definition.
Moment iteration is fixed to exp_avg then exp_avg_sq, so random draws do not
change assignment with process hash-seed ordering. Historical checkpoints made
with the former unordered implementation are not claimed to reproduce their
old random masks exactly across this implementation change.

The public Iris ReLoRA gate stays active and is checked through the real
constructor with a weight-loading tripwire. The six foundation runs bypass only
that architecture guard. They do not verify public UI acceptance, extended
EMA/fused/offload/MNT/REPA combinations or official-weight CUDA execution.
This receipt evaluates implementation feasibility without advertising ReLoRA
as a publicly accepted Iris method.

Frontend static review covers the pruning slider's numeric range, request and
preset restoration, API types, strategy selection and shared submit/error paths.
Labels now describe the fraction removed and magnitude ties, instead of an
ambiguous fraction kept. Owner browser/build/type-check remain pending.
fp8_base_dtype's training-time floating-base conversion remains unassessed;
existing packed FP8 artifact support is not evidence that this setting works.


Verification passes85 CPU cases across the new pruning suite, existing Iris
foundation continuation, shared ReLoRA LR schedule and config regressions.
The seven raw-ratio cases are rerun after adding a base-YAML-generation
tripwire; all pass. Changed backend/test modules pass py_compile and real API
imports with CUDA uninitialized. OpenAPI parsing, diff whitespace and
regenerated census/check pass. Main remains at f9c44b60.

The census is221 bounded CPU,5 bounded GPU,9 refusal-only,89 foreign static,
57 unassessed and4 notices (385 total). Remaining options, implementation and
owner acceptance continue; this receipt does not complete the integration.


### Runtime FP8 frozen-base conversion (2026-10-10)

`fp8_base_dtype` now converts a floating Iris base on CPU before additive
adapter injection, selecting E4M3 or E5M2. Aligned Linear slots are converted;
unaligned slots remain floating. Native, residual and hybrid modules preserve
shared core references. This uses dequantized autograd, not a CUDA FP8 kernel.
E5M2 row-scale multiplication occurs in FP32 before the compute cast because
small scales otherwise underflow in FP16. The same rule applies to explicit
packed-to-floating full-training initialization; existing E4 contracts remain
unchanged. E5 adapter metadata records its storage subtype and new execution
contract, so E4/E5 cannot silently exchange functions on resume or generation.

New conversions write `iris_fp8_e4m3fn_base.safetensors` or
`iris_fp8_e5m2_base.safetensors` in the run output directory. Select that base
with the adapter for generation. Matching prepacked inputs reuse their original
path without creating a copy. Existing conversion outputs are immutable:
metadata, tensor shapes/dtypes and raw tensor bits must match even when
serialization metadata ordering changes the whole-file digest. A changed
existing artifact refuses rather than overwriting. Wrong requested subtype on
resume refuses before loading weights or writing the opposite conversion.
The function contract does not fingerprint arbitrary source bases; selecting
the actual matching base remains necessary, as for prior packed adapters.

Full-parameter training, including bridge-only Full FT, keeps its floating
base and warns that this option is ignored. Explicit lossy packed-base
materialization remains a separate opt-in. Decomposed packed adapters retain
their refusal. This is a shipped boundary, not an assertion that frozen packed
components can never be used by a future full-training ownership design.

CPU fixtures exercise E4/E5 × LoRA/LoHa/LoKr × checkpointing off/on ×
native/residual/hybrid. Actual MNT2/GAS2 updates preserve frozen packed bits;
matching saved-base direct model output with the trained adapter agrees within
rtol1e-5/atol1e-6. Optimizer state restores at step2 and continues to step4.
Topology is passed to the actual trainer; this receipt does not independently
round-trip the hybrid recipe through REST. Frozen text encoding uses a local
fixture, not official Qwen weights. Small-scale FP16/BF16 execution, corrupt
existing output, incompatible packed choices and malformed options have
separate checks. No official-weight CUDA kernel, memory/speed gain, end-to-end
sampling, live REST or owner browser/quality acceptance is implied.

Frontend static review covers the schema-hydrated Iris selector, preserved
request/preset field, shared submit/error paths, loading disables, generation
base notice and stale Full FT reset. Existing decomposition availability
refuses the conflicting FP8 setting. API/OpenAPI explain the same boundary.
Owner build/type-check/browser remain pending. Main advanced to3a9e6063 with
model-selection restoration; that separate frontend change is reviewed for
porting after this receipt. No owner checkout is modified.

The census is222 bounded CPU,5 bounded GPU,9 refusal-only,89 foreign static,
56 unassessed and4 notices (385 total). This supersedes the preceding receipt's
unassessed FP8 entry; remaining option evaluation and integration continue.


Verification:116 CPU tests pass in the final runtime conversion, packed artifact
and packed training suites, including E5 full initialization/save/resume and
packed decomposed refusal. Before the final E5 materialization additions,
263 existing related CPU tests pass (overlapping suites; do not sum as unique
cases). Changed modules pass py_compile and real API import without CUDA
initialization; OpenAPI parse and census regeneration/check pass. Frontend
build/type-check are reserved for the owner.


### Main model-selection restoration port (2026-10-10)

Ported the two frontend source changes from main3a9e6063 into the Iris worktree.
Editing a run requests `GET /models?force_rescan=true`; initialization also
refreshes the index before selecting an exported checkpoint. Windows drive/UNC
paths compare case-insensitively after slash normalization; POSIX case remains
significant. The saved selected path stays visible through architecture filters,
and a missing indexed file retains a saved-path option with a warning. Iris
architecture lookup now uses the same comparison, so its FP8/bridge/training
capabilities survive Windows path spelling changes. An unindexed file does not
invent an architecture or bypass backend capability checks.

24 existing Node restore/preset/legacy-attention unit tests pass. Additional
execution of the real extracted form/API functions verifies Iris recognition,
Windows/UNC and POSIX cases, filtered selected-model retention, missing-index
and scratch paths, editing versus new-run selection, and the optional API refresh
argument. TS/TSX syntax parsing reports no diagnostics. TypeScript is borrowed
read-only from the owner's installed dependency; this is neither a project build
nor a type-check. Static review covers saved-path select values, asynchronous
model refresh, preserved edit selection, shared save errors and initialization
failure propagation. Browser rendering, owner build/type-check and live REST
refresh remain unverified. The refresh does not create a model or start servers.
The two source diffs match main exactly; owner checkout remains untouched.


### TQ backward policy evaluation (2026-10-10)

Iris already routes the shared TQ worker policy through its conduit attention.
The policy selects `auto`, `triton`, `fa2` or `fa2_deterministic`, orthogonal to
attention backend selection. Shared fallback for an absent/null raw setting
now uses TRAINING_DEFAULTS instead of a duplicate literal; the UI waits for its
schema default and disables changes during loading. The screen no longer
promises bit-exact full-model repeatability or Iris memory/speed acceptance.
This execution setting is persisted into the run config on fresh and resumed
construction; changing it on resume intentionally selects the new worker
execution policy rather than an optimizer algorithm.

Actual CPU Full/LoRA trainers exercise omitted/null and all four modes,
MNT2/GAS2 updates, checkpoint2, optimizer restoration and continuation to4.
Those FP32 tiny model forwards use native capability fallback: a tripwire
ensures the TQ kernel is never invoked. Separate Iris full-KV dispatcher checks
use BF16 head64/GQA4:1 tensors and the real shared TQ adapter with only its
external kernel replaced by differentiable CPU SDPA. All mode arguments reach
that boundary, with output and Q/K/V gradients checked against native. Masked,
head32 and FP32 requests do not call the kernel. These are CPU wiring and
fallback receipts, not real Triton/FA2 execution or official-weight acceptance.

Injected external kernel failure exercises the default TRAINING error policy.
It raises rather than silently selecting native; the initial test mistakenly
expected fallback and was corrected to preserve this production contract.
Masks/dimensions/dtypes that fail capability guards still use native before
kernel invocation. UI describes this distinction. Malformed raw policies
refuse before weights. Tests restore the process-local policy after every case;
production training owns a separate worker, not one policy per live model.

Frontend static review covers schema/default hydration, mode selector, shared
request/preset restoration and loading/error paths.24 existing Node unit tests
and direct four-mode preset/request transport checks pass; TSX syntax parsing
reports no diagnostics. Owner browser/build/type-check and actual Iris CUDA
TQ repeatability, memory, speed, full-model quality remain pending. No backend
or frontend server was started, and main remains3a9e6063.

The census is223 bounded CPU,5 bounded GPU,9 refusal-only,89 foreign static,
55 unassessed and4 notices (385 total). Full integration and remaining option
evaluation continue.


Final verification:85 CPU cases pass across new Iris policy tests, shared
TQ policy tests and existing Iris attention registry persistence tests. Changed
backend/test modules pass py_compile and real API import with CUDA uninitialized.
OpenAPI parsing, census regeneration/check and diff whitespace checks pass.


### Iris partition forward foundation and integration sequence (2026-10-10)

Partition implementation now starts with explicit, immutable patch-canvas
geometry passed to each native/residual/hybrid forward. Both the DiT trunk and
compacted PiT head slice their own full-canvas RoPE tables. At U-Net/hybrid
coarse levels, origin and extent are divided by cumulative factors only when
aligned; full-canvas aspect and centering are preserved at that level. The
geometry is captured by the forward's closures, not installed as mutable
model-wide state that could change before checkpoint recomputation. A full-box
input retains native behavior. The adapter declares prefix_attends_target=True:
Iris text tokens update from the image, so a future tile loop must recompute the
whole native text/image forward for each region rather than reuse one updated
prefix as independent conditioning. Frozen 4D encoder outputs are inputs to
that bridge, not completed DiT prefix states.

CPU forward tests compare native/residual/hybrid × checkpoint off/on ×
full-box/nonzero-origin crop with independently selected full/coarse rotary
tables. They compare outputs, input gradients and every participating parameter
gradient. Separate exact rotary-row checks cover both streams and coarse origin;
invalid geometry/coarse alignment refuses. Shared deterministic four-region
planning covers the patch canvas exactly once and preserves global row-major
positions. The shared plan's even halo rule is retained; an initial test used
halo1 and was corrected to the supported halo2. This is not a relaxation of the
planner contract.

Local-region attention differs from full-frame attention. The nonzero-origin
oracle verifies the region function with correct coordinates, not equality to
full-frame global context or image quality. New code does not yet enable public
partition training: handler support stays false, and API/runner refusal remains.
No training default is newly classified as supported on this foundation alone;
the223 CPU/5 GPU/9 refusal/89 foreign/55 unassessed/4 notice census is unchanged.

Remaining integration sequence:
1. Resolve canonical/legacy partition settings, threshold/fixed counts,
   reproducible epoch/occurrence plans, topology-aligned halos and partition
   checkpoint-depth overrides before loading/starting a run.
2. Generate Iris noise and shifted flow timesteps once for the whole canvas;
   execute each region with global geometry and supervise its core exactly
   once. Accumulate core-area-weighted backward under GAS/MNT/microbatch scaling,
   preserving bridge gradients, per-sample diagnostics and cancellation.
3. Connect real Full/LoRA training, optimizer restoration, API/schema/UI gates
   and profiling; verify native/residual/hybrid, packed bases and supported
   checkpoint/offload combinations. Evaluate global summaries separately rather
   than silently treating its option as ignored.
4. Audit incompatible auxiliary objectives/regularization and any required
   full-frame targets explicitly, then run official-weight CUDA/owner UI
   acceptance when the owner's execution resources are available.

This sequence implements the original feature-parity scope; the region forward
is an intermediate foundation and does not replace the remaining training,
global-adapter or owner acceptance work. Main remains3a9e6063 and is untouched.


Verification passes179 CPU cases across partition forward, native/rewired
models, existing compile, hybrid checkpoint offload and runtime FP8 suites.
Changed backend/test files pass py_compile and real API import with CUDA
uninitialized. Compile receipts use existing CPU FX/AOT backends, not CUDA
Inductor performance; three existing cache-wrapper tracing warnings are
reported without observed numerical failure. Census check and whitespace
checks pass. Public partition training remains pending as stated above.


### Public Iris complete-coverage region training (2026-10-10)

This supersedes the previous foundation receipt's public partition refusal.
Iris now declares its native text-updating partition adapter and supports
Full/LoRA region training through the shared trainer, API/YAML/runner contract
and Iris-specific frontend controls. Canonical settings and legacy
qwen_partition aliases are resolved together. Raw malformed flags, halo,
ratio/count/depth settings refuse; selected checkpoint depth is checked against
the artifact header before weights. The typed API validates explicitly provided
Iris fields before its later alias normalization, preventing schema defaults
from masking legacy-only options or manufacturing alias conflicts.

Noise and shifted Iris flow time are prepared once on the whole canvas. The
same preparation helper owns ordinary forward semantics, which retain their
existing oracle tests. Each region executes the native text/image/PiT function
with global coordinates and supervises only its core. Velocity and x0 MSE
blend using reconstruction_loss_weight; core area fractions sum to1. Backward
also receives the shared microbatch/MNT loss scale divided by GAS. Shared
conditioning/input graphs are retained only through the last region when
needed. Trainable caption-bridge parameters remain part of every region's
native forward and receive the weighted aggregate gradient.

Token-threshold mode selects full/2/4 at limit/above/4×, counting native patch
pixels rather than VAE latents. Fixed plans vary reproducibly with seed, epoch
and occurrence. Residual/hybrid inputs expand to cumulative-factor alignment;
hybrid halo is at least the required radius of both main and pixel streams.
Small canvases may therefore retain full-image region inputs. A partition-only
checkpoint prefix temporarily replaces the main prefix during each region
forward/backward and is restored after success or cancellation. Pixel checkpoint
policy is preserved. CPU wall/token profiling is opt-in; CUDA uses explicit
synchronization for that opt-in measurement but is not accepted by CPU tests.

An independent sum-of-region objective checks counts2/4 × halos0/2 ×
reconstruction weights0/.35/1, one global noise call, shifted full-canvas flow,
reported/per-item/concept losses, text-input and every participating parameter
gradient. Actual Full/LoRA × native/residual/hybrid ×counts2/4 use plain AdamW,
MNT2/GAS2 and checkpoint prefix1. Step2 optimizer state restores and continuation
to4 agrees with an uninterrupted reference within absolute3e-7 FP32 (not a
bit-exact floating promise). E4/E5 frozen packed native LoRA cases also resume;
packed bits are compared exactly. Other packed types/algorithms and all memory
combinations are not inferred from those two cases.

The first continuation test tried resuming a step2 model after running its
folder to4, at which point current optimizer-state ownership had advanced.
Its intentional mismatch refusal was correct. The receipt now stops and saves
at2, resumes its corresponding state and compares to a separate uninterrupted
folder. Tests also use a genuinely splittable pixel canvas; undersized grids
retain the shared planner's minimum-side refusal. Header/runner API cases use
real registry instances, not an unbound adapter factory.

Public canonical/legacy requests round-trip to YAML, runner header/depth
validation and editable request extraction. The frontend panel uses schema
values, states patch-token thresholds, local-attention/quality changes, loading
gates, pending global-summary reset and unsupported combinations. Static
review found old qwen_partition presets were dropped; preset conversion now
maps both snake/camel aliases, preserves canonical false/null priority, and
lets nullable checkpoint aliases clear. Nullable legacy required-field
placeholders do not enable or reset unrelated fields.30 Node restore/preset/
legacy-attention tests pass and modified TS/TSX syntax parses without errors.
Owner build/type-check/browser remain pending.

Global summaries are still unimplemented and refuse explicitly. Partition
with Block Swap, fused backward, REPA, TREAD, stochastic depth, folded BlockSkip,
crop decode loss or extra SNR/energy regularization is pending, not classified
as architecturally impossible. Runtime fused/regularizer guards execute before
region backward; raw enabled incompatibilities reject during preflight.
Cancellation between regions restores the checkpoint prefix; no optimizer
update is performed inside the region loop. Pixel debug snapshots and deferred
full-canvas diagnostics are wired, but end-to-end UI debug/cancel acceptance
and official-weight CUDA/VRAM/speed/quality remain outstanding.

250 related CPU cases are covered:246 passed in the broad final run; its four
API cases failed only at a test's unbound registry adapter call, corrected and
rerun4/4 successfully. Changed backend/test modules compile and real API imports
complete with CUDA uninitialized. The broader run includes existing bridge,
crop-loss, regularization, rewiring and native forward regressions. No backend
or frontend server is started; main remains3a9e6063 and is untouched.

The census is242 bounded CPU,5 bounded GPU,9 refusal-only,89 foreign static,
36 unassessed and4 notices (385 total).19 canonical/legacy partition options
move to bounded CPU evaluation. The six global-summary settings and remaining
objectives/control methods still require implementation evaluation. This
receipt does not complete the requested integration or owner acceptance.


Final static review also found the valid literal regularization_type='none'
needed to remain disabled rather than triggering a pending-regularizer refusal.
That boundary is corrected and checked through both raw and public requests.
The final40-case partition suite passes after this correction, including all
actual trainer/resume and API/alias cases. Backend compilation/real API import
and exact API/OpenAPI partition-description equality are verified again with
CUDA uninitialized.30 frontend unit tests and syntax parsing pass. Census and
diff checks remain clean; global summaries and the stated extended combinations
continue as unfinished implementation work.


### 2026-10-10: RGB global-summary forward and artifact foundation

Official licensing is checked again against the live [Hugging Face model
card](https://huggingface.co/speridlabs/iris-3b) and pinned upstream
[LICENSE](https://raw.githubusercontent.com/speridlabs/iris-3b/a8d15239dea469aba042cfa56ca3bb4e450d5ebc/LICENSE).
The card declares Apache-2.0 for released weights and separately identifies
Qwen3-VL-4B-Instruct's Apache-2.0 license. The code LICENSE is Apache License
2.0. Existing LICENSE, NOTICE and provenance remain preserved.

The private RGB global adapter summarizes channel-major native pixel patches
plus full-canvas normalized coordinates. Learned low-rank queries pool the
full noisy image into summary tokens; local patch queries retrieve a residual
for the main patch embeddings. The output projection initializes to zero,
so adding the module initially preserves the original forward. Joint DiT
attention still updates text per region; the module does not cache or reuse an
updated text prefix. PiT receives the resulting trunk conditioning rather than
an independently approximated pixel/text attention cache.

Native and residual/hybrid forwards use the same injection. Region input now
carries the full noisy RGB tensor explicitly alongside immutable canvas
geometry; checkpoint recomputation does not depend on mutable model context.
Sequential region backward supplies the full canvas only when a saved summary
module exists and converts its dtype once, avoiding an extra full-image copy
for ordinary region runs. Summary features and weights are recomputed per
region: shared-module gradients accumulate through conventional backward.

Single-file Full checkpoints include a versioned geometry/algorithm declaration
and all module parameters. The loader installs the module on meta before its
strict expected-state check. Missing or undeclared weights, incompatible
geometry/algorithm, nonfinite weights, boolean dimension/version fields and a
null declaration refuse. A rank limit of512 and summary-token limit of256
bound this implementation. No central training defaults are changed.

CPU evidence covers an independently written channel/patch/coordinate and
matrix-product oracle (including all parameter/input gradients), native,
residual and hybrid forward/gradient comparisons with checkpointing on/off,
nonzero-origin regions and full frames, outside-region pixel gradients,
zero-init equivalence and saved full-frame generation restoration. All saved
parameter bits match after restoration. Restored floating forward maximum
absolute differences measured7.8231e-8(native),5.2154e-8(residual/hybrid);
comparison uses an absolute two-FP32-epsilon bound, not a bit-exact-forward
claim. Two/four-region core loss and sequential gradients are also compared
with a summed full-noise oracle for an already installed summary module.

Public global-summary enablement still refuses before weights load. The next
step is to wire Full setup and optimizer/save/resume ownership, then assess
LoRA structural-payload ownership and extend API/UI controls. The six canonical
and legacy global options remain unassessed in the authoritative census:
242 bounded CPU,5 bounded GPU,9 refusal-only,89 foreign static,36 unassessed,
4 notices (385 total). Private forward/artifact evidence does not promote those
options to a public implementation claim. No GPU memory/throughput/quality or
owner build/browser acceptance is inferred. Owner main remains3a9e6063 and
is read-only; ongoing U-Net work remains subject to later integration checks.


The final global foundation suite passes39 cases, including both FP8 E4M3/E5M2
packed bases with floating summary weights and strict raw-bit checkpoint
restoration.114 existing native, quantization, residual/hybrid, region-forward
and real partition train/resume cases pass in the broader run (153 selected
cases covered across the final runs; the39-case rerun overlaps that selection).
All changed backend modules compile and real api.routes import completes with
CUDA uninitialized. The census check and whitespace diff check pass. Existing
API early refusal and UI pending-state contracts remain unchanged; no frontend
build, type-check or browser acceptance is claimed.


An additional44 existing compile-contract, RNG fallback and actual CPU
FX/AOT forward/backward cases pass after the native-forward change. Default
module absence retains native output/gradient behavior. This establishes CPU
compile regression evidence only, not CUDA/Inductor compilation acceptance.


### 2026-10-10: public Iris global-summary training and frontend controls

The six canonical/legacy global options now configure native RGB summaries in
Full or LoRA training. The schema defaults remain authoritative. Partition
training and train_unet are required; ranks1..512 and summary tokens1..256 are
strictly bounded. The current partition compatibility refusals still apply.
The module also runs on full-frame threshold fallback batches, so saved
inference does not omit a tile-only training feature.

Full checkpoints own the complete module and its declaration. Full resume
requires existing summary weights; it cannot silently add a fresh module to a
checkpoint that lacks them. Stored rank/tokens cannot change, and disabling
summaries on a saved-summary training base refuses. LoRA registers the complete
floating summary module as FullModulePayload in its unet optimizer component;
its internal Linear layers are excluded from low-rank target traversal. The
module is saved alongside ordinary adapter branches without alpha. Resume
validates module ownership, declaration, exact tensor scope, shapes, finite
values and target dtype before updating any tensor.

LoRA on a Full base already containing global summaries remains a disclosed
boundary: no additive-base contract is implemented. It refuses instead of
replacing or double-applying that base module. Fresh-base LoRA summary payloads
support the six adapter families on floating bases; packed decomposed adapters
retain their existing refusal. Runtime FP8 packs the frozen base before
summary installation, so the summary remains floating and is independently
saved. Generation must select that same packed base function and compute dtype.

Request-scoped generation prepares all summary payloads before adapter mutation,
then applies their weighted residuals alongside the low-rank branches. Native
strengths, duplicate-file stacking and step windows follow the request. Cleanup
restores the previous summary context and ordinary adapter tree on success,
cancellation and failure. Hybrid structural payloads still require strength1
and a complete step window; those established ownership restrictions are not
weakened by summary support.

The API and OpenAPI descriptions match. Canonical/legacy fields traverse
request validation, generated YAML, runner/header validation and edit
extraction. Iris's schema-backed panel includes the enable switch and bounded
rank/token inputs, plus prerequisite, resume and generation restriction notices.
Loading disables the controls. Disabling partitions retains restored summary
settings visibly and explains the required correction; the API refuses invalid
submission. Existing error/progress/cancellation paths are retained.

The new public suite passes31 cases:12 actual Full/LoRA × native/residual/hybrid
× count2/4 runs,2 native FP8 frozen-base runs,4 canonical/legacy API transport
cases,6 pre-weight invalid-setting cases,1 restored-base/resume boundary case,
and6 adapter-family lifecycle/strength/window/corruption cases. Actual runs use
MNT2/GAS2, save at2, load optimizer state successfully and continue to4; final
floating state is compared with independent uninterrupted training at absolute
3e-7 (not a bit-exact claim). Summary parameters occur exactly once in optimizer
groups, update, and appear in the complete checkpoint scope. Saved artifacts
reproduce direct trained forward within the measured CPU tolerance and survive
normal/cancelled cleanup without changing the selected base.

Tiny native training validation uses nonzero modulation gates rather than the
untrained zero-gate fixture, which initially disconnects image conditioning from
PiT output. This is a test fixture choice, not a production gate change. Frozen
Qwen outputs are a fixture; official weights, actual CUDA quality/throughput,
live REST/browser and owner build/type-check acceptance remain unverified here.
Six bounded CPU options are added: census248 CPU,5 GPU,9 refusal-only,89 foreign
static,30 unassessed and4 notices (385 total). Remaining objectives/control
methods and extended combinations keep the integration goal active.


Final acceptance extends the public suite to47 cases across the final runs:
2 actual Full/LoRA full-frame threshold fallback runs,2 normal/corrupt
summary-payload RNG-preservation checks,2 actual CPU AOT graph/gradient
comparisons with checkpointing on/off, and10 header/sharded checks supplement
the original31 cases. The final41-case suite passes, followed by all10 final
single/sharded checks (4 single-file cases overlap).175 related adapter,
hybrid, summary and partition cases also pass in the broader selection; these
counts overlap and must not be summed as independent coverage.

Generation reconstructs summary modules on meta and materializes their saved
weights on CPU without initialization draws. Success and rejected corrupt
payloads both preserve CPU RNG. Actual CPU AOT captures preserve forward,
input/parameter gradients, parameter identity and state-key ownership; this
is not GPU/Inductor acceptance.

Header-only preflight is shared by requests and the loader hook before weight
loading. Saved-summary bases require explicit enablement and matching dimensions,
and reject unsupported LoRA replacement before writing a request configuration.
Single files use safetensors key headers; sharded artifacts use their index
weight map, preserving existing Full checkpoint compatibility. Tests prevent
weight loading during preflight and verify exact parameter bits plus bounded
FP32 forward error after actual sharded restoration, with and without summaries.

All changed backend modules compile and a real API import completes with CUDA
uninitialized. The final30 frontend unit checks and TSX syntax parsing pass.
Static review covers schema defaults, typed pass-through fields, canonical and
legacy restoration, loading state, prerequisites, errors and request cleanup;
owner build/type-check/browser results remain pending. The census and diff
checks pass. Main remains3a9e6063 and is untouched. The30 remaining unassessed
options are guidance-loss/null-sigma settings and ControlNet/LLLite/conditioning/
outpaint settings; they still require architecture-specific evaluation and
implementation rather than a blanket foreign-architecture classification.


### Guidance-loss mathematical foundation (2026-10-10)

`training_guidance.py` now provides native shifted/discrete sigma lookup without
resampling, strict guidance option validation, high-noise-only stochastic/blend
selection, a joint sigma-null/guidance draw, and token-axis replacement for both
3D and official layerwise 4D frozen text features. Null teacher velocities are
detached. RGB velocity targets support constant/sigma extrapolation and a
clean-space RMS cap. A scale override permits partition callers to use one
full-image cap rather than independently changing the target in each region.
The existing time-index calculation is extracted without changing ordinary
training noise or loss behavior.

This is a private mathematical foundation. It does not yet connect the null
teacher forward, batch/MNT/OOM ownership, public training setup, API contract or
frontend guidance controls. Existing public guidance refusals remain in effect;
the ten guidance/null-sigma options remain unassessed in the implementation
census. No GPU or official-weight guidance acceptance is claimed.


Validation passes120 CPU cases:68 new independent guidance/null/sigma checks
and52 existing ordinary/partition training checks. Independent RGB formulas
verify per-item targets, prediction gradients, detached teacher ownership and
cap bounds. Unequal-width regions with one shared full-image scale reproduce
the full-image objective and gradient. This verifies the math, not a partition
teacher execution path. Native sigma matches all three shift laws, two shifts
and two shapes exactly without consuming RNG. Token replacement checks both
layerwise layouts, unequal sequence lengths, unchanged inputs and selected
blank/nonselected positive gradients. Invalid values, labels, draws, scale
overrides and missing already-sampled timesteps refuse. Changed backend files
compile and real API/helper imports leave CUDA uninitialized. The regenerated
census retains248 CPU and30 unassessed options; no public feature is promoted.
Main remains3a9e6063 and is untouched.


### Public RGB guidance loss and sigma-null training (2026-10-10)

All ten guidance/null-sigma fields now reach Iris training. The shared names
remain stable for API/YAML/edit compatibility; omitted Iris weight stays the
central default0. Full and LoRA use a frozen empty-caption encoding but execute
the current model's text prefix and RGB path afresh for selected items. The
null teacher has no gradients, shares current adapter/structural/global-summary
weights, and ends its autocast scope before positive training. Positive features
and auxiliary reconstruction/regularization paths remain differentiable.
Inactive ordinary training preserves its original MSE reduction order.

One batch draw is allocated before micro-batch slicing; MNT sigma-null uses
Iris's full-canvas shifted discrete sigma rather than sampler index density.
The same draw selects guided loss or an ordinary/null label. Layerwise blank
replacement honors the sequence axis. High-noise-only schedules initialize the
teacher even at low weight0. Pre-weight request and raw-loader validation reject
invalid guidance values/prerequisites. Sigma-null requires stochastic active
guidance and a positive resolved CFG-null rate; MNT>1 requires per-MNT null drop.

Partition execution performs one no-gradient null forward per selected region,
with global coordinates and selected full-noisy RGB summary input. Detached null
cores are stitched once; a positive cap measures clean RGB RMS over the complete
supervised image before any region backward. Every core uses that same per-image
scale. No region independently changes the extrapolated target. The additional
buffer is one full-canvas RGB velocity, not retained transformer activations.
Stop checks cover teacher and positive passes; checkpoint prefix scope restores
on cancellation. Concept and null/conditional loss monitoring receive actual
per-image guidance prediction losses. Six Iris metrics declare chart units for
loss, probability, effective target scale and clean RGB RMS.

The87-case new public CPU suite passes:36 actual model loss/input/all-parameter
oracle comparisons across native/residual/hybrid, full/2/4 regions and summary
on/off;24 Full/LoRA full-frame/partition MNT2/GAS2 save-resume comparisons across
those topologies and stochastic/blend modes;6 invalid public/raw pre-weight
contracts;8 actual four-mode frozen-TE runs;1 BF16 null/positive autocast ownership
check;2 request/YAML/edit/OpenAPI checks for all ten fields;4 two-stage micro-batch
checks with shared input graphs and unchanged draws/null labels;2 cancellation
checks;2 high-noise-only public continuations and2 FP8 frozen-base LoRA artifact,
optimizer and generation continuations. Actual continuation loads optimizer
state and compares resumed versus separate uninterrupted final floating state
at absolute3e-7; FP8 packed bits remain exact. The68 independent mathematical
foundation tests are part of the related regression selection, not extra public
lifecycle cases. Tiny weights and a frozen-encoder fixture are used.

UI adds Iris to the shared objective panel and preserves both guidance fields
in requests. All default values come from the loaded schema; loading presents
no active controls. Restored invalid sigma-null remains visible and is passed
for validation, while explicit objective/mix changes clear incompatible coupling.
A direct clear action corrects restored invalid sigma-null even when the selected
objective hides the mixture controls. The panel explains native model sigma, RGB cap, extra null-forward cost and MNT
prerequisites. Thirteen frontend tests pass with TSX syntax parsing. Static review
covers request/types/defaults, restoration and deliberate user transitions;
existing cancellation/error paths are retained. Owner build/type-check/browser
and live REST acceptance are pending, as are official-weight guidance CUDA
quality/performance and wider auxiliary/swap/fused combinations.

All changed backend files compile; real API/helper imports leave CUDA
uninitialized. The census promotes only this bounded CPU subset:258 CPU,5 GPU,
9 refusal-only,89 foreign static,20 unassessed and4 notices (385 total). Remaining
unassessed items are ControlNet/LLLite/conditioning/outpaint training settings.
The goal remains active. Main remains3a9e6063 and is untouched.


Related regression passes183 cases and exposes two stale Qwen fixtures in
`cfg_null_caption_stage_test.py`: its mock `encode_prompt` omits the current
`requires_grad` argument, and its inference mock assumes a removed diffusers
pipe instead of native Qwen components. Both failures reproduce with the entire
BaseTrainer module loaded from pre-change HEAD664108bc; the Qwen generation
module is unchanged. Neither fixture is weakened or altered in this change.
Logs: `iris-guidance-public-final87.txt`, `iris-guidance-public-regression.txt`
and `iris-guidance-regression-head-baseline.txt` in the verification host's TEMP.
The broad selection is not reported as wholly green. Actual CUDA OOM recovery
is unverified; the four micro-batch tests exercise its shared two-stage slicing
and gradient ownership on CPU rather than fabricating a GPU memory failure.


### Native control-conditioning foundation (2026-10-10)

`control_conditioning.py` adds explicit full-canvas RGB[/known-mask] encoding,
main patch and PiT pixel-slot fields, strict region/coarse-grid/batch selection,
and the shared LLLite linear algebra with protected text-prefix residuals.
The46 CPU cases verify independent outputs/gradients, official native pixel
ordering, actual residual U-Net patch-lattice pooling, input/mask normalization,
invalid-input refusals and six actual native/residual/hybrid frozen-model private
embedding-hook optimizer checks. BF16 comparisons allow measured affine rounding
rather than claiming bit parity. Main remains3a9e6063 and is untouched.

This is not a public ControlNet/LLLite method or artifact. Attention bindings,
shared trainer loss/caching/sampling/save-resume, standard native control branch,
generation/UI and outpaint objectives remain required. The census retains258 CPU
and20 unassessed options. The concrete design and remaining gates are in
[IRIS_3B_CONTROL_TRAINING_DESIGN.md](IRIS_3B_CONTROL_TRAINING_DESIGN.md).


### Native image-attention control bindings (2026-10-10)

`control_network.py` owns image-only low-rank QKV-input residuals independently
of the base model. Explicit full-canvas context and current native/coarse grid
are captured in each block callable; temporary projection hooks are recreated
on checkpoint replay and always removed. MM-DiT excludes text projections,
single-stream preserves its text prefix, and PiT conditions compact attention
with patch averages. Non-global context requires matching partition geometry;
TREAD/folded BlockSkip plus control are pending and refuse.

All352 selected CPU cases pass, including65 new independent output/input/text/
condition/control-gradient comparisons over native/residual/hybrid, fused QKV/
GQA, global/nonzero-origin regions and four checkpoint policies. Model-local
native attention routing also composes exactly with control/checkpoint replay.
Zero initialization/strength and post-cleanup base outputs are exact; base state
and parameter gradients remain untouched. Changed backend files compile, real
imports keep CUDA uninitialized, and the385-option census passes --check without
promoting the20 unassessed public control/conditioning/outpaint settings.
Verification log:`iris-control-network-regression.txt` (TEMP), terminal exit0.

Main is read-only and now9d3dbc4b. Its only commit since3a9e6063 records native
Anima/Qwen-VAE/eight-update hybrid generation comparisons; it changes no code.
Those initial hybrid outputs lose coarse subject structure and cannot establish
Iris quality, nor rule out long-training recovery. No receipt is treated as Iris
acceptance. Existing native/residual/hybrid bindings remain bounded CPU evidence.
Public control trainer/artifacts/resume, preprocessing/cache/outpaint losses,
generation/frontend and physical CUDA/compile/offload/concurrent lifecycle
acceptance remain open. See [IRIS_3B_CONTROL_TRAINING_DESIGN.md](IRIS_3B_CONTROL_TRAINING_DESIGN.md)
for the next gates.


### Native control artifact and adapter lifecycle (2026-10-10)

A strict single-file control artifact records model/topology/global geometry,
QKV targets, dimensions and step/epoch. Header/payload validation precedes live
mutation, declared resume dimensions precede materialization, meta construction
preserves CPU RNG, converted overflow refuses, and writes replace atomically.
Control parameters own storage after loading. Their FP32 restore output and actual
AdamW four-update continuation match exactly after step-2 artifact/optimizer load.
No base/TE weights are stored; matching float or packed geometry is composable.

`Iris3BControlAdapter` creates the separate control module, owns its optimizer
parameters exclusively and predicts native RGB velocity. Twelve tiny lifecycle
cases cross native/residual/hybrid and RGB/known-mask with fresh/pretrained creation;
three BF16 autocast cases also update/restore exactly. Four frozen packed formats
preserve base bits and propagate finite control gradients. Seventy-nine new CPU
cases cover these plus malformed payloads, source-file overwrite, partial write
failure, runtime thaw, invalid source values, dimension/counter contracts and
summary geometry. Related regression: 264 passed; final artifact selection:
79 passed. Changed backend files compile, real imports keep CUDA uninitialized.
Logs: `iris-control-artifacts-regression.txt` and
`iris-control-artifacts-final79.txt` (TEMP), terminal exit 0.

Official-config meta construction cross-checks default rank64/channels32 against
independent conv/affine parameter formulas: RGB has24,916,384 parameters, mask
input has24,916,672. FP32 weights are about95.05MiB; weights, gradients and two
FP32 moments about380.19MiB. This excludes base/TE and all activation/workspace/
allocator costs and is not a GPU resource acceptance. The geometry receipt is
iris_3b_control_static_geometry_2026-10.json（非公開証跡）.

The adapter remains private and is not registered in ControlNetTrainer; its UNet
residual interface refuses. Native loss/condition/cache/outpaint data lifecycle,
actual optimizer/RNG/dataset continuation, public capability/API/frontend,
ControlNetManager/generation and standard native control branch remain required.
The census changes only consumer links;258 CPU,5 GPU,9 refusal-only,89 foreign,
20 unassessed and4 notices remain (385). Main9d3dbc4b and its tracked working tree
are read-only/unchanged. See
[IRIS_3B_CONTROL_TRAINING_DESIGN.md](IRIS_3B_CONTROL_TRAINING_DESIGN.md) for next gates.

## Native control training dispatch progress (2026-10-10)

Explicit condition images and full-frame RGB weight maps now reach native Iris
ops through actual shared forward/backward dispatch. Conditioned positive/null
teacher prediction, weighted/normalized velocity loss, cross-seam loss,
reconstruction, RGB crop auxiliary loss and diagnostics have independent tiny CPU
loss/gradient coverage. New tests:81; final selection:118 passed. Broader earlier
selection:513 passed, three existing convergence failures reproduced from HEAD
798704ac test source (missing Git baseline object and Ming declaration). Changed
backend files compile and real imports keep CUDA uninitialized.

This is private integration, not public ControlNetTrainer/runner acceptance.
Partition control refuses explicitly. Constructor/freeze/resume/sample, paired
condition/cache/planner geometry, standard branch, generation and API/frontend
remain required. The census remains258 CPU,5 GPU,9 refusal-only,89 foreign,
20 unassessed and4 notices (385). See
[control training design](IRIS_3B_CONTROL_TRAINING_DESIGN.md) for evidence and gates.

Main advanced read-only from9d3dbc4b to7d24f293, changing only Anima reconstruction
metrics and related tests/docs. No additional Iris/U-Net structural change occurs
in that delta. Main has not been modified by this task.

## Native control trainer lifecycle progress (2026-10-10)

`Iris3BControlTrainer` now uses actual shared control training with native adapter
selection, complete base/TE freeze and separate optimizer ownership. Native RGB
outpaint maps use full image resolution. Native/residual/hybrid and ConvRot bases
construct/save/restore; saved global summaries train only as frozen base geometry.
Eight exact four-update continuation cases cross four text-residency modes and
MNT 1/2. Paired/outpaint non-square image geometry, optimizer restoration before
forward and explicit cross-output sidecar ownership are exercised.

New native trainer cases:34. Final related CPU selection:405 passed; compile and
real imports leave CUDA uninitialized. Separate common method-gate selection has
13 old fixture failures reproduced with the HEAD 9f8f24f9 resolver (Anima/LTX stub
fields and nonexistent SDXL file), and is excluded from the passing claim.
See [control training design](IRIS_3B_CONTROL_TRAINING_DESIGN.md) for logs and scope.

Public runner/API/frontend registration, native standard branch, controlled
sampling/generation, preprocessing/cache and memory/partition combinations remain
required. The public census remains258 CPU,5 GPU,9 refusal-only,89 foreign,
20 unassessed and4 notices (385). Main7d24f293 was inspected read-only: no tracked
working changes; untracked owner cache remains untouched. No additional Iris/U-Net
structural delta was available for incorporation.

## Native controlled preview progress (2026-10-10)

Both native manual sampling and the actual shared training sample dispatcher now
apply explicit control fields. CFG/NAG image-field repetition is validated by an
independent projection-hook oracle across native/residual/hybrid and all three
samplers. Paired and RGB/mask outpaint previews preserve hard known pixels exactly;
preview crop geometry remains fixed across updates. Native crop planning uses the
effective run seed. Failure/cancellation restores hooks, attention bindings,
module residency/modes, weights, existing gradients and training RNG.

New tiny CPU cases:216. Related final regression:358 passed; changed backend files
compile and real imports keep CUDA uninitialized. Actual training PNG previews
cover all four text-residency modes. Floating/INT8/ConvRot/FP8 control no-op and
active effects are verified. Evidence/scope:
[control training design](IRIS_3B_CONTROL_TRAINING_DESIGN.md).

Public control runner/API/frontend and generation-manager lifecycle, native
standard branch, preprocessing/cache, strict sidecar continuation, additional
memory/partition combinations and official GPU acceptance remain required. Public
census counts remain258 CPU,5 GPU,9 refusal-only,89 foreign,20 unassessed and4
notices (385). Main7d24f293 was read-only and not modified.

## Native control inventory progress (2026-10-10)

Native control artifacts now have header-only geometry validation and discovery,
plus an architecture-bound manager loader with separate frozen caches, source
invalidation and unload cleanup. Full loading also validates finite payloads.
Final related CPU regression:383 passed; compile and real imports keep CUDA
uninitialized. Meta inspection does not rewind shared CPU RNG. Existing inventory/info handler
contracts and frontend types remain unchanged. See the
[control training design](IRIS_3B_CONTROL_TRAINING_DESIGN.md) for receipt and scope.

Public Iris generation-session and training-runner wiring remain pending; this
change does not enable public control capabilities. Census stays258 CPU,5 GPU,
9 refusal-only,89 foreign,20 unassessed and4 notices (385). Code LICENSE and the
pinned official weights card were re-fetched: both declare Apache-2.0; the card
also identifies the external Qwen3-VL-4B-Instruct encoder as Apache-2.0.

## Multiple control generation progress (2026-10-10)

Actual Iris generation now consumes request-scoped native control bundles:
independent conditions, additive branches, per-projection weights and inclusive
0..1000 windows. CFG/NAG conditions follow each image row; repeated artifact paths
reuse one loaded module; failures release hooks and restore CPU placement.
Explicit RGBA alpha supplies mask-control known regions. New CPU cases:69;
final related regression:524 passed. Changed backend files compile and real
imports keep CUDA uninitialized. See
[control training design](IRIS_3B_CONTROL_TRAINING_DESIGN.md) for exact scope.

Public generation capability stays disabled until intake/defaults/OpenAPI,
preprocessing, layer-info/UI and official-weight acceptance are complete. Training
runner/standard-control acceptance and20 unassessed public control-training rows
remain pending. Main7d24f293 was inspected read-only and left untouched.

## Native control information and frontend editor progress (2026-10-10)

The existing control-info API now returns native projection names, architecture,
condition channels and layer-weight support with synchronized OpenAPI. Missing or
malformed native artifacts have explicit error metadata. Legacy SD control types
retain their behavior. The frontend native layer editor supports exact projection
weights, reset, RGB/RGBA guidance and asynchronous lookup cleanup; API types now
allow native weight maps. Related CPU regression:138 passed; Node component
cases:10 passed. API compile and real imports keep CUDA uninitialized.
Static review and synthetic component tests are recorded
in the [control design](IRIS_3B_CONTROL_TRAINING_DESIGN.md).

Public generation capability still awaits intake/defaults/preprocessing and
mask/GPU/owner acceptance. No owner build/type-check or real-browser receipt is
claimed. Public control-training census counts remain unchanged; main7d24f293
was inspected read-only and left untouched.

## Canonical control input progress (2026-10-10)

Base control-entry defaults are centralized and exposed through the generation
schema, with API/Pydantic/OpenAPI, shared decoder, Iris preparation and frontend
creation wired to the same values. Omitted bounds use0..1000. Native decoding
rejects malformed declarations/images explicitly. Shared preprocessing preserves
known alpha; native learned-detector failures propagate instead of producing a
placeholder. Minimal decoded/preprocessed controls reach the real generation
mixin. Native validation uses the existing API error boundary, preserving422
and failure cleanup. Related CPU regression:249 passed; Node cases:16 passed.
Seven backend files compile and real imports keep CUDA uninitialized.
Evidence and limits are in the
[control design](IRIS_3B_CONTROL_TRAINING_DESIGN.md).

Generation-job HTTP, input-image reuse, preprocessor-option/preview and mask/GPU
acceptance remain required before enabling the public control capability. Owner
frontend build/type-check and real-browser receipts are pending. Training runner
and public control-training census remain unchanged.


## Native control source and preprocessing transport (2026-10-11)

`use_input_image` now selects the prepared generation RGB source, bypassing stale
control payloads. Inpaint/outpaint reuse attaches the inverse of the resized,
blurred generation mask as known alpha. RGB img2img reuse does not invent alpha;
mask-control artifacts still refuse missing explicit known regions.
`preprocessor_params` owns the six shared processor arguments. Native generation
and HTTP preview use the same strict processor helper and preserve existing
alpha through preprocessing. Canny dispatch now filters unrelated endpoint
kwargs, fixing the legacy preview TypeError as well.

API processor defaults are centralized, including nullable percentage blur;
legacy omission keeps kernel-based blur. Separate schema UI choices preserve the
previous explicit percentage setting. New frontend entries copy those choices;
stored partial settings resolve against API defaults, and explicit null remains
kernel mode. The frontend saves knobs with the entry, submits snake-case values,
clears stale source payloads, displays preview errors and guards asynchronous
responses across source/model/settings/removal/unmount changes. External settings
restoration invalidates previews; own option persistence does not cancel itself.
OpenAPI now describes the actual JSON/data-URL preview response and arguments.

Validation:23 new bounded CPU/ASGI HTTP cases,124 related backend cases passed;
9 changed production backend files compiled and real imports left CUDA
uninitialized. Frontend actual-function/synthetic component cases:28 passed,
including source reuse, settings persistence, nullable blur, API multipart
transport and stale responses. Receipts: TEMP/iris-preprocessor-tests.txt and
TEMP/iris-preprocessor-ui.txt. Static review covered types/defaults, persistence,
preview error and cancellation guards, source selection and submission. These
are not owner build/type-check or browser/GPU receipts. Preview does not yet
receive the inpaint mask from the panel; full mask-preview parity remains pending.

Public generation capability remains gated on full generation-job HTTP and
mask/official-weight device acceptance. Public native training-runner wiring,
standard native control and the20 unassessed training options remain pending.
The385-option census remains258 bounded CPU,5 bounded GPU,9 refusal-only,
89 foreign static,20 unassessed and4 notices; no generation-only work promotes
training rows. Main7d24f293 was checked read-only and left untouched.


## Public native control runner progress (2026-10-11)

The actual ControlNet runner branch now selects `Iris3BControlTrainer` from the
base-package architecture. Pretrained paths use the generation inventory's
resolver, including additional directories; this is weight initialization,
separate from optimizer/cursor continuation. Generated Iris control YAML retains
bucketing, memory-group, priority and diagnostic settings rather than silently
dropping them. Native preflight rejects incompatible resize/crop/cache, compile,
swap, partition and grouped optimizer settings before loading the base.

Schema capabilities now advertise the bounded native LLLite method with required
settings; Standard remains explicitly refused. The frontend uses the same schema
contract and supports RGB/RGBA outpaint LLLite without the legacy automatic
Standard transition. It labels paired input, pending training preprocessing,
pixel seam rings and weight initialization distinctly. Owner build/type-check
and real browser acceptance remain pending.

Public outpaint exposed a real seam-boost defect: the weight map used native RGB
resolution while its rings retained the SD /8 grid. Both now use the chosen loss
grid; SD behavior is unchanged. An independent per-pixel neighborhood oracle
checks the two generate-side pixel rings, including fractional inward feather.

New18 bounded CPU cases cover public request/YAML/preflight and the actual
`main()` constructor expression, with a CPU device override in the harness,
followed by real native trainer updates/artifacts/optimizer continuation.
Paired, RGB-outpaint and RGBA-outpaint run with two TE residencies, MNT2/GAS2,
nondefault crop/anchor/feather/seam/normalization values, and unchanged frozen
base weights. Related regression:156 passed. Five production backend files
compile and real imports leave CUDA uninitialized. Frontend actual JSX/function
cases:34 passed (six new training-operation/default cases). Receipts:
TEMP/iris-control-runner-final.txt and TEMP/iris-control-training-ui.txt.

These receipts do not represent the full DB-backed worker subprocess or live
training HTTP lifecycle, official-weight control GPU execution, all optional
memory/auxiliary combinations, or owner UI acceptance. Training preprocessor
and cache generation have no current consumer and nonempty processor selection
is refused before load; implementing both remains required. Standard native
control and its copy/random initialization also remain required. Generation
job/HTTP acceptance and its capability promotion remain separate unfinished work.

The exhaustive385-option table now records275 bounded CPU,5 bounded GPU,
10 refusal-only,89 foreign static,2 unassessed and4 notices. The two unassessed
rows are controlnet_init_from_unet and condition_cache_mode. The CPU control-type
receipt covers LLLite and Standard refusal, not Standard implementation.
Main7d24f293 was inspected read-only; only owner's untracked cache remains.


## Native training conditions and cache progress (2026-10-11)

Iris LLLite training now consumes canonical processor selections obtained from
`/api/v1/controlnet/preprocessors`. A paired reference takes priority; otherwise
the full source image is processed before resizing to the target RGB geometry.
Selection depends on restored run seed, epoch and source identity without
consuming training RNG. `on_the_fly` computes per batch without disk cache;
`pre_generate` prepares every selected processor for the initial eligible
dataset with cancellation and `condition_cache` progress. Later new or changed
items are computed on demand. Missing sources and detector failures propagate.

Derived PNGs under the run's `cache/iris_conditions` identify source pixels,
processor code, canonical defaults and dependency versions. Payload hashes are
validated; changed inputs and corrupt entries regenerate. Atomic publication
leaves no partial entry on failure. Replacing external detector weights without
changing dependency versions is not tracked by this signature. Learned detector
execution and device residency still require separate acceptance.

Resize-only geometry remains required. Crop/pre-encoded alignment, online
augmentation with generated conditions, Standard native control and its
copy/random initialization remain pending. The frontend exposes fetched canonical
choices and cache modes, rejects stale lookup results after unmount, shows lookup
errors, and monitors condition-cache progress. Static review covers API types,
defaults, state transitions, error and cancellation paths; owner build/type-check
and actual browser acceptance remain pending.

Bounded CPU receipts cover independent none/invert/canny pixel oracles, paired
priority, both cache modes through the actual public runner constructor and real
optimizer updates, and random-seed checkpoint continuation. The modes produce
identical four-update weights for a fixed seed. These do not establish full
DB-backed worker/HTTP, official-weight control GPU or all processor combinations.
The exhaustive385-option census now records277 bounded CPU,5 bounded GPU,
9 refusal-only,89 foreign static,1 unassessed and4 notices.
`controlnet_init_from_unet` is the remaining unassessed row. Generation-job HTTP
and public generation capability acceptance remain unfinished.

Validation:176 related backend cases passed; five changed production modules
compile and import with CUDA untouched. Actual frontend JSX/function tests:38
passed. OpenAPI YAML parses and the385-row census check passes. Receipts:
TEMP/iris-condition-cache-resume-final.txt and TEMP/iris-condition-cache-ui-final.txt.
Condition seed is stored in the Iris control training-state sidecar; legacy
sidecars lacking it retain configured seed and cannot establish identical
generated-condition selection with a newly drawn random seed.


## Independent Standard DiT branch progress (2026-10-11)

`standard_control.py` now owns an independent native Iris DiT branch, including
its text bridge, timestep/patch/pixel embeddings and saved residual/hybrid
U-Net topology. Full-canvas RGB/known-mask encoder features enter patch and PiT
embeddings. Every image block exports a zero-initialized affine residual into
the matching base block output; text outputs remain owned by the base. This
is a full transformer branch, not a low-rank attention adapter. Copy and random
initialization both preserve the base velocity exactly at initialization; copy
currently requires floating native source state. No parameter storage is shared.
The branch's unused final RGB head is frozen.

The branch is computed independently for each noisy-image/time/text call. Base
activation-checkpoint replay consumes explicit residual tensors rather than
mutable hooks. Temporary branch embedding/output hooks are removed on success
and error. Native global region coordinates and residual/hybrid coarse grids
are retained in both branches. Branch activation checkpointing is currently
disabled; retained tensors and a full trainable DiT increase memory substantially.
Packed copied initialization, branch checkpointing/offload and physical device
acceptance remain required.

Standard artifacts use `iris_control_standard` and
`image_block_output_standard`; existing LLLite markers remain unchanged. The
strict declaration, topology/dimension/header checks, finite-payload validation
and atomic publication apply to both types. Standard/LLLite restoration refuses
before mutation. Inventory recognizes the native marker, refuses generic SD
loading, and lists native DiT block names. Real in-process HTTP info returns
`is_lllite=false`, native architecture/channels and block weight support. UI
badges and weight headings distinguish Standard DiT from LLLite projections.

Public Standard training runner and preview dispatch remain gated pending their
implementation and actual lifecycle receipts; generation-job HTTP and official
control GPU acceptance also remain unfinished. The exhaustive385-option census
now records278 bounded CPU,5 bounded GPU,9 refusal-only,89 foreign static and4
notices, with no unassessed row. An evaluated row is not a claim that all values
or combinations are implemented.

Validation:234 related CPU backend cases passed, including25 new Standard
branch/artifact cases and3 real in-process HTTP inventory/info cases. Seven
production modules compile and import with CUDA untouched. Actual frontend
function/JSX cases:43 passed; static review covers info types, native layer
weight paths, stale lookup guards and error handling. Owner build/type-check
and browser acceptance remain open. OpenAPI YAML parses. Receipts:
TEMP/iris-standard-control-final.txt, TEMP/iris-standard-control-import-final.txt
and TEMP/iris-standard-control-ui-final.txt. Main7d24f293 remains unchanged.


## Public Standard control training and previews (2026-10-11)

The public ControlNet runner now constructs native Standard or LLLite. Standard
copies a floating base or initializes randomly; pretrained native weights
override either choice. The branch's unused final RGB head stays frozen and
outside the optimizer. The base stays frozen throughout. Native single-file
artifacts, optimizer/state sidecars and batch-boundary resume use the same
lifecycle for both control types. Standard/LLLite artifacts cannot initialize
each other because their validated native dimensions and payloads differ.

Generated Iris Standard YAML now retains condition encoder width, which was
previously emitted only for LLLite. The UI offers both native control types,
labels DiT copy/random initialization, explains full-branch memory cost, exposes
encoder width for both types, and shows rank only for LLLite. Canonical defaults
remain unchanged. Public schema no longer forces Iris control_type=lllite;
resize/no-crop/on-the-fly/no-partition/no-swap requirements remain enforced.

Training previews accept both modules. Implicit generated conditions now use
the training condition provider rather than the raw source, with paired
reference priority, full-source preprocessing before resize and deterministic
preview epoch0. Explicit condition-image paths retain their supplied-condition
meaning. Sampling validates field geometry without executing Standard before
noisy pixels/time/text exist; each denoise call prepares its own native branch.

Bounded CPU public-runner cases cover copy/random Standard, paired RGB and
RGB/RGBA outpaint, two TE residencies and MNT2/GAS2 updates, saving and continuation.
Native relative-path pretrained initialization restores weights without claiming
optimizer resume. Both generated-condition cache modes produce identical updated
Standard weights for a fixed seed and resume with restored random run seed.
Actual previews cover all three native solvers, CFG/NAG, explicit/implicit
conditions, known-pixel preservation, frozen base/control and restored modes.

Full DB-backed worker subprocess and live training/generation job HTTP,
Standard packed copied initialization, branch checkpoint/offload, control
partition/swap combinations, learned detector success/device residency,
official-weight control GPU and owner build/browser acceptance remain open.
The385-row census remains278 bounded CPU,5 bounded GPU,9 refusal-only,89
foreign static and4 notices; these labels do not assert every combination.

Validation: public runner/capability/native branch group85 passed; generated
condition cache group21 passed (overlaps earlier condition cases); preview,
trainer, shared loss, Ming and native control regression group453 passed.
Eight additional Standard cases compare uninterrupted and resumed final weights
exactly across all four TE residencies and MNT1/2. Eight changed backend production
modules compile and import with CUDA untouched. Frontend actual function/JSX
cases45 passed; static review covers default/schema contract, type/copy/width/rank
operation paths, restored recipe state, cancellation, preview cleanup and errors.
Owner build/type-check/browser acceptance remain open. OpenAPI YAML parses and
the385-row census check passes. Receipts: TEMP/iris-standard-runner-final.txt,
TEMP/iris-standard-generated-conditions.txt, TEMP/iris-standard-preview-verified.txt,
TEMP/iris-standard-exact-resume.txt and TEMP/iris-standard-runner-ui-verified.txt.


## Standard branch checkpointing and copied initialization (2026-10-11)

Copied Standard initialization now builds a meta template, validates source
state before allocating copied storage, and materializes independent weights.
It no longer allocates a complete random FP32 branch merely to overwrite it.
Random initialization retains the normal native constructor. Packed copied
initialization is still explicitly refused; no packed base is mutated.

Native and saved residual/hybrid model forwards export image block outputs
through an explicit callback after block checkpoint regions. Standard output
projections use this path instead of temporary block hooks, so backward replay
executes the same operations after embedding hooks have been removed. Residual
contexts receive their own dictionary snapshot; hybrid prefix replay cannot
replace the base forward's residual tensor references.

The existing public gradient-checkpoint flag now enables the branch. It inherits
trunk block-count limits, blocking/pinned checkpoint-input offload and selective
interval from the base configuration. PiT follows the native checkpoint policy.
Training attention backend and full-KV query chunk settings are also installed
on the branch instead of silently falling back to constructor attention. UI
and OpenAPI describe the shared checkpoint/offload settings; no defaults change.

CPU receipts cover real branch backward recomputation, output/all-gradient
equality against checkpointing off across native/residual/hybrid topology and
all three checkpoint policies, with no/blocking/pinned input offload. Public
request/YAML/actual runner cases exercise prefix0/2, none/blocking/pinned/both
offload and query chunk3 through real updates/artifacts. Nonparameter saved
tensor byte volume decreases with full checkpointing in all three structures.
This metric counts saved-tensor volume and is not physical CPU/GPU peak memory.
Official-weight GPU peak/residency/pinned-transfer benefit, packed copied
initialization and complete block swap/optimizer-group control remain open.

The same flag also checkpoints the full-resolution condition CNN, sharing
checkpoint-input CPU offload. It returns an explicit feature tensor/field and
bypasses replay in no-grad previews. Three additional CPU cases compare encoder
fields and every encoder gradient exactly under no/blocking/pinned offload and
confirm actual backward replay plus disable behavior. Copied FP16/BF16 source
state now stays uniform across the branch and new modules; native save/load and
initial baseline output equality are verified without GPU execution.

Validation: final public branch/runner/trainer/cache group155 passed. Earlier
wide native control/checkpoint/preview regression552 passed and2 GPU-specific
cases skipped, with one obsolete Standard-refusal test; that test now checks
unknown types and the entire artifact group79 passed. Four changed production
modules compile and import with CUDA untouched. Frontend actual function/JSX
cases45 passed; static review confirms unchanged schema defaults, shared flag
operation paths and no-grad/cancellation cleanup. OpenAPI YAML parses and the
385-row census check passes; counts remain278 bounded CPU,5 bounded GPU,9
refusal-only,89 foreign static and4 notices. Owner build/type-check/browser,
full worker/job HTTP and official control GPU acceptance remain open. Receipts:
TEMP/iris-standard-checkpoint-encoder-final.txt, TEMP/iris-standard-checkpoint-final.txt,
TEMP/iris-standard-checkpoint-artifacts-verified.txt and TEMP/iris-standard-checkpoint-ui.txt.


## Standard copied initialization from packed bases

Standard control can initialize an independent floating DiT branch from INT8,
ConvRot INT8, FP8 E4M3 or FP8 E5M2. It shares per-linear materialization with
full-parameter training, including inverse ConvRot and FP32 E5M2 scale products.
Only native tensors enter the copied state; quantization buffers are checked
against the source module inventory. Unknown/missing tensors, malformed scales,
nonfinite native tensors and unsupported ConvRot markers are refused. Copying
leaves source storage, packed modules and base execution unchanged; it does not
restore information lost during quantization. Copied initialization still needs
a full floating branch in memory.

CPU tests cover FP32/BF16 native copies and artifact restoration, trainable branch
updates with a frozen packed base, and saved residual/hybrid topology/codecs.
The public request/YAML/actual runner path updates, saves and resumes Standard
training from each of the four formats. These runner tests use CPU fixtures and
a CPU device override; they do not establish full DB-backed worker/job HTTP or
official-weight control GPU acceptance. ConvRot zero-output comparisons use the
same input-gradient execution mode on both sides, because its inference and
training activation paths differ. Frontend copy help and OpenAPI describe packed
source materialization; defaults, parameter types and initialization choices are
unchanged. Owner build/type-check/browser and physical GPU memory remain open.


Validation (2026-10-11): Standard/runner and existing packed generation,
quantized training, runtime FP8 and packed NAG regression246 passed;8 additional
residual/hybrid topology cases passed. Changed production modules compiled and
imported with CUDA untouched. Frontend actual function/JSX tests45 passed;
static review confirms the unchanged boolean/default/choice paths and explains
floating branch memory cost. OpenAPI parses and the385-row census is current;
status counts are unchanged. Receipts: TEMP/iris-standard-packed-regression.txt,
TEMP/iris-standard-packed-topology.txt and TEMP/iris-standard-packed-ui.txt.


## Native ControlNet public generation acceptance (2026-10-11)

Native Standard and LLLite controls now pass through the actual txt2img,
img2img, inpaint and outpaint HTTP routes and PipelineManager dispatch. The last
three routes previously omitted the raw control config required by Iris; they
now forward it alongside decoded conditions. The txt2img upload path now uses
the shared condition decoder, preserving RGBA alpha and model/settings ownership
for both execution and gallery hashing. Multipart uploads require one image per
control entry in matching order and refuse mixed base64/input-reuse/style entries
or invalid images with422 before publishing output. Base64 and input reuse keep
their existing request contracts.

The generation capability table no longer claims native ControlNet is ignored.
At that control receipt, reference style was still unsupported; the public RGB
reference-style section below supersedes that boundary. Existing selector badges, native
RGB/RGBA help, layer weights and request serialization continue to apply; no
frontend default or parameter type changed. Static frontend review confirms all
image panels forward controls, reuse clears stale base64, disabled/cancellation
paths remain shared, and canonical schema support drives capability warnings.

The CPU ASGI tests use real HTTP handlers, native Iris/control modules, real
PipelineManager dispatch, PNG/thumbnail publication and an isolated SQLite gallery.
They compare controlled versus uncontrolled output for Standard/LLLite and3/4
channels across four image operations, including known-pixel preservation. They
also prove malformed uploads publish nothing, cancellation/model failure restores
CPU residency and frozen base weights, and the next request succeeds. Only the
external GPU coordinator slot, WebSocket delivery and text-encoder fixture are
substituted; no server is started and no CUDA context is initialized. These are
bounded public-route receipts, not live TCP-server, official-weight GPU, browser
or full training-worker acceptance.

Validation: public control HTTP, intake/preprocessors, native generation,
encoder override and control-info API regression162 passed. Frontend actual
function/JSX cases45 passed. Receipts: TEMP/iris-control-http-regression.txt and
TEMP/iris-control-http-ui.txt. Remaining training worker/subprocess, learned
processor GPU, control GPU and owner build/type-check/browser gates stay open.

Final public-route group31 passed after explicit thumbnail checks and cleanup of
local decoder naming. All three changed production modules compile and import
with CUDA untouched; OpenAPI parses and the385-row census check passes with
unchanged status counts. Final receipt: TEMP/iris-control-http-public-final.txt.


## Real training worker and epoch-preparation continuation

`iris_3b_control_worker_test.py` executes the complete `train_runner.main()`
in a separate repo-venv process against isolated dataset, gallery and training
SQLite databases. CPU device selection and the tiny text encoder are boundary
fixtures; trainer construction, YAML intake, datasets, condition generation,
optimizer updates, checkpoint publication, progress reporting and DB writes are
real. Standard and LLLite cover outpaint and canonical `condition_preprocessors`
with invert, MNT=2/GAS=2, initial step-0 PNG and latest-checkpoint continuation.
The fixture checks frozen in-memory base weights and source-file immutability.

The stop/resume cases found a shared loop bug: stopping while preparing the next
epoch reused the previous epoch's batch cursor. A target of six updates then
reported completion after four. Resetting the local batch cursor before epoch
preparation records zero consumed batches for the new epoch. Real Full/LoRA
regression cases also exercise this boundary. User-stop DB detail now says
`Stopped by user` in both initialization and training.

Worker exit codes distinguish success (0), failure (1) and user stop (2).
Public ASGI GET routes read the worker's run, status, metric history and sample
PNG. This does not certify POST create/start, TrainingProcess manager/monitor,
live TCP transport, official-weight control GPU behavior or owner frontend
build/type-check/browser acceptance; those remain separate gates.

Final validation: 18 passed across real Control worker (9), Full/LoRA
epoch-preparation continuation (2), and Full constructor resume contracts (7).
Both changed production modules compile and import with CUDA untouched.
Receipt: TEMP/iris-worker-cursor-regression.txt. Frontend static review confirms
TrainingMonitor consumes the same status/phase_detail and metrics/sample APIs;
API defaults, schema fields and frontend types are unchanged by this fix.


## Public training start/stop and metrics retention

`iris_3b_control_training_api_lifecycle_test.py` covers real ASGI POST create/start/
stop, PUT configuration update, GET state/history/samples, TrainingProcessManager
registration, actual asyncio child spawning and log-monitor completion for both
Standard and LLLite. Public creation uses the run-owned v2 detail database. A
second start cannot spawn another child; cooperative API stop saves step 4; latest
resume reaches step 6, releases the lifecycle activity and preserves steps 1-6
with no synthetic step-0 loss row. The child uses the tiny CPU Iris/text encoder;
the fixture replaces only its bootstrap/device selection and pre-training GPU
memory release. This closes the bounded CPU manager/start/stop gate, not live TCP,
production GPU coordination, official-weight control GPU or browser acceptance.

This test found two shared cleanup defects: interrupted runs skipped resource/
metrics cleanup, and cleanup's flush added a fabricated step-0 loss row. The
shared loop now cleans up on escaping exceptions while preserving the original
exception, and cleanup flushes only the existing metric buffer. Frontend static
review confirms api.ts start/stop/PUT and TrainingMonitor pending/error/finally
paths use these unchanged contracts. Owner build/type-check/browser remain open.

Validation: public lifecycle plus epoch-preparation/route regressions25 passed;
receipt TEMP/iris-control-training-api-lifecycle-final.txt. The production module
compiles and imports with CUDA untouched.

Final shared regression: interrupted checkpoints, Control trainer, Full/LoRA
dataset continuation, Full constructor resume and legacy/v2 history routing84
passed after the final buffer fix. Receipt: TEMP/iris-interrupt-cleanup-final.txt.
The public group25 and shared group84 are109 distinct passing cases. The385-row
census check passes with unchanged status counts.


## Frozen Control checkpoint replay and mutable ownership groundwork

Frozen native Iris Control bases remain in eval mode, but now enter checkpoint
regions during gradient-enabled Control training when gradient_checkpointing is
requested. Eval previously suppressed these regions and their checkpoint-input
CPU offload. The opt-in marker does not activate TREAD/BlockSkip/dropout training
branches; no-grad generation and checkpoint-OFF execution do not replay. Native
Full/LoRA checkpoint behavior retains its training-mode gate.

Iris optimizer ownership now considers every registered mutable conductor and
refuses overlapping trainable block ownership. A Standard copied branch owns its
streamed trainable blocks; the frozen base owns no optimizer parameters. LLLite
parameters remain resident. Real Control trainer fixtures exercise grouped AdamW
updates, artifacts and exact optimizer-state continuation with explicitly attached
CPU transfer conductors. Public Control blocks_to_swap/num_optimizer_groups are now connected through
the constructor and sampling residency path (see the acceptance update below).
Physical CUDA transfer and official-weight Control acceptance remain pending.

Direct CPU transfer oracles compare all Control gradients, input/condition/text
gradients, two applied updates, stable leaf identities and immutable base tensors
against resident execution for Standard/LLLite, native/residual/hybrid, floating/
ConvRot bases and ring sizes1/2. The actual trainer replay test also proves that
frozen eval bases replay only under the requested gradient checkpoint setting and
that no-grad forwarding executes once. Checkpoint input offload modes are tested
on CPU separately; physical pinned-transfer/VRAM savings still require GPU checks.

Final validation: Control transfer ownership, actual grouped Control continuation,
frozen replay, native memory, Control trainer, checkpoint offload and public image
route regression251 passed;2 physical CUDA cases skipped. Separate frozen eval
ON/OFF x no/blocking/pinned cases6 passed (2 overlap):255 distinct CPU passes.
Receipts: TEMP/iris-control-checkpoint-ownership-final.txt and
TEMP/iris-control-frozen-offload-final.txt. All4 changed production modules compile
and import with CUDA untouched; the385-row census passes. Frontend static review
finds unchanged gradient/checkpoint/offload contracts; owner build remains pending.


## Public native Control Block Swap and optimizer groups

Native Standard/LLLite Control now connects positive blocks_to_swap and
num_optimizer_groups through actual trainer construction. The frozen base has
its own conductor; Standard additionally streams its independent branch, while
LLLite trainables remain resident. Standard requires optimizer groups or a
supported fused-backward optimizer; LLLite with zero groups supports a regular
optimizer. Existing CUDA, checkpointing, group-count, H2D-only and hybrid
composition validation remains enforced. Control group optimizers preserve
unet_lr rather than inheriting the global learning_rate.

Initial branch staging happens on CPU before resident placement. Sampling moves
only resident tensors and preserves mutable CPU masters. Constructor failure
closes already-created base hooks without masking the original exception.

Validation: final six-file backend regression271 passed (TEMP/
iris-control-public-swap-regression-final.txt). Eight actual-constructor fixtures
cover floating/ConvRot bases, Standard/LLLite and groups ON/OFF, with per-step
samples, updates, saves, latest continuation and unchanged frozen bases. The CPU
resource fixture replaces the CUDA device validation and transfer engine; it
proves wiring and ownership, not physical CUDA transfer or VRAM savings. All five
production modules compile/import with CUDA untouched. Three frontend suites40
passed, including actual JSX help for each Control type and ordinary Iris runs;
frontend types, shared defaults, state/API serialization and option paths were
statically reviewed. Owner build/type-check/browser acceptance remains pending.
Official-weight Control GPU acceptance also remains pending. The385-row census
retains its bounded status definitions; this closes public constructor/sampling
wiring, not every option combination or full model parity.


Native Standard/LLLite Control now supports region training with full-canvas
condition fields and full-image normalized outpaint maps. The independent
stitched-output gradient oracle and public request-YAML-runner acceptance live in
iris_3b_control_partition_test.py. Outpaint seam-gradient loss across regions is now connected.
Physical CUDA memory/quality and incompatible partition combinations remain open;
see the Native Control region training section in IRIS_3B_CONTROL_TRAINING_DESIGN.md.

Final Control region acceptance:233 backend passes and40 related frontend passes;
all five production modules compile/import without CUDA initialization. Pydantic/
OpenAPI descriptions and central defaults match;385-row census audit passes.
Receipts and limits are in the latest Control training design section.


Cross-region Control seam loss now uses full-canvas RGB derivatives with RNG-
preserved regional replay. Floating/ConvRot gradient oracles, CPU scaled/RNG
failure oracles and native public continuation are recorded in the latest Control
training design. Positive weights add one regional forward; official-weight GPU
memory/quality/timing and owner frontend build remain pending.

Seam acceptance receipts:252 related backend cases plus final Control60 (56
overlap;256 distinct bounded CPU cases), frontend40, five production compile/
imports with CUDA untouched, matching Pydantic/OpenAPI descriptions/defaults and
passing385-row census. See the latest Control design for receipt paths and gates.


Native Control online injection now retains each source through target and
condition decoding. Standard/LLLite generated processors and outpaint are
connected; paired-only online preprocessing requires a selected processor.
CPU real-collector/mock-network update, sample, save/resume and public recipe
receipts are in iris_3b_control_online_images_test.py and the latest Control
training design. Live collection/learned-detector/GPU acceptance remains open.

Online Control receipt:130 backend passes,40 related frontend passes, four
production compile/import checks with CUDA untouched and matching public schema/
central defaults. The385-row census audit passes; the latest Control design
records exact scope and remaining live-network/GPU/owner-build gates.


Native Control accepts restored latent image cache modes as live RGB recipe
aliases, preserving its aligned resize requirement. This adds no VAE/RGB disk
cache. SD VAE outpaint cache refusals remain. Receipt:133 distinct related
backend cases,40 frontend cases, three CUDA-free compile/import checks and
matching public defaults/descriptions. Detailed scope and pending GPU/live
network/owner UI acceptance are in the latest Control design and385-row census.


Public Control capabilities now expose implemented memory/groups and canonical
plus legacy region settings without resetting them to zero/false. The actual
REST schema and OpenAPI example agree; frontend contract adjustment preserves
separate supported profiles and admits all three saved RGB recipes. Receipt:
196 related backend and47 distinct frontend cases, CUDA-free capability compile/
import and census check. Runtime combination validation remains; physical GPU
and owner browser/build/type-check gates are still open.


Native Control now supports center/random and epoch-dynamic dataset crops using
the exact target PIL transform sequence for conditions, with outpaint built
from transformed target RGB. Public API/schema/UI crop controls are connected.
Receipt:260 distinct related backend cases,49 frontend cases, seven CUDA-free
compile/import checks and matching defaults/descriptions/capability example.
Injected center/random crops are covered; epoch-local CropSpec planning of
later queue injections remains separate. Physical Control GPU and owner UI
acceptance remain pending. See the latest Control design and385-row census.


Epoch crop planning now reaches newly injected Iris sources before text prefetch,
with per-item seeded CropSpec, shape-homogeneous grouping and unfit-bucket
exclusion. Native Full/LoRA and Standard/LLLite Control update paths are CPU
verified, including actual multi-item drain splitting and Control sample/save/
resume. This closes the earlier epoch-local planning gap; exact asynchronous
collector queue replay, physical GPU and owner UI acceptance remain pending.


Injected epoch crop receipt:110 related backend and49 frontend cases pass,
including actual multi-item Control source drains split by target dimensions.
Three production compile/import checks leave CUDA untouched; public crop
description/default and385-row census match. Main7d24f293 has no tracked changes
to incorporate. Physical GPU/live network/owner UI gates remain pending.

Native Standard/LLLite Control now accepts TREAD: base and Control branches
share one sorted image-token route, retain all text and restore the full patch
grid before PiT/sampling. Independent float/ConvRot output/gradient, checkpoint
and actual train/sample/save/RNG-resume fixtures pass. Public capability/UI
retain this option. Residual/hybrid, Block Swap and regional combinations remain
refused; official Control GPU and owner UI acceptance remain open. See the
latest Control training design and385-row option census for bounded evidence.

Native Control TREAD receipt:595 distinct related backend and56 frontend cases
pass. Six changed production modules compile/import with CUDA untouched; four
TREAD defaults/descriptions, the DiT provenance hash, served capability example
and385-row census match. Static frontend review is complete; owner browser/
build/type-check and official Control GPU/quality/memory remain open. Main
7d24f293 has no tracked new edits to incorporate.

Native Standard/LLLite Control stochastic depth now shares one drop mask with
the frozen base and independent Standard branch, applies matching residual
scaling, protects TREAD spans and retains complete PiT/sampling execution.
Independent FP32/ConvRot output/gradient/checkpoint oracles and paired/outpaint
updates/save/RNG continuation pass, including MNT2/GAS2 optimizer counters.
Related backend327 and frontend62 cases pass; five production compile/imports
leave CUDA untouched. Defaults/descriptions/provenance and385-row census match.
Public API/UI keep the recipe. Native topology remains required; official
Control GPU, quality/memory and owner browser/build/type-check remain open.
Main7d24f293 has no tracked new edits to incorporate. See the latest Control
design for the receipt details and corrected MNT scheduled-sample expectation.

Native Standard/LLLite Control folded BlockSkip now preserves the complete
controlled forward, replays matching middle spans with identity gradient
bridges, and keeps full PiT/sampling. Independent FP32/ConvRot output/gradient/
checkpoint/RNG oracles plus paired/outpaint and MNT2/GAS2/packed save-resume
lifecycles pass. Public API/UI expose the recipe; generic Control and Iris
ReLoRA stay refused. Related backend294 and frontend68 cases pass; eight
production compile/imports leave CUDA untouched. Defaults/description/capability,
provenance and385-row census match. Main7d24f293 has no tracked new edits. GPU was
busy and was not allocated; official Control GPU, speed/memory/quality and owner
UI/build/type-check remain open. See the latest Control design for receipts.


### Native Control compilation (2026-10-11)

Standard and LLLite Control now use the shared opt-in, in-place forward compiler.
Their optimizers continue to own only Control parameters; checkpoint keys and
parameter identities remain stable. Control validates the published compile mode
and nullable dynamic setting before loading. The API capability recipe no longer
pins compilation off; OpenAPI and UI describe the same boundary. LoRA, Block Swap
and foreign Control retain their existing eager gates. Defaults remain off/null.

Instance-local attention routing now gives each isolated kernel namespace a
separate code object. Sharing the vendor code object caused Dynamo to reuse a
compiled function name from another attention instance's globals during the
initial training sample. A separate code object preserves attention selection
without changing vendor or process-wide globals.

CPU AOT-eager verifies native checkpoint on/off and dynamic null/false/true at
two resolutions, plus checkpointed inherited residual/hybrid and INT8 ConvRot
Control, comparing outputs and every Control/input gradient. Real failed
setup/forward injections preserve eager updates, Torch RNG and hook cleanup;
backward failures propagate. All four enabled modes roundtrip through public
request, YAML, edit extraction and the actual runner constructor; CPU AOT uses
an explicit backend, so these mode roundtrips do not accept production Inductor
or CUDA graph behavior. Physical GPU, performance, all dtype/offload/region/
TREAD/stochastic/folded combinations and owner UI/build remain pending.


Actual tiny FP32 outpaint Standard/LLLite runs complete three compiled updates,
initial and scheduled samples, native Control/optimizer saves and latest step2→3
continuation. Both runs must retain the compiled flag and produce AOT graphs;
resume must add graphs. Eager and compiled final weights agree at rtol1e-5 /
atol3e-7, Torch RNG matches exactly, optimizer steps reach3 and every frozen base
tensor remains unchanged. Temporary Control hooks are absent afterward.

Receipts: 138 backend compile/Control cases plus57 attention regressions (195
unique cases across bounded runs), 98 frontend behavior/static fixtures plus7
served-schema adjustment cases. Eight changed backend files pass py_compile;
six real production imports leave CUDA uninitialized. The initial failed runs
were resolved by divisible topology fixture shapes, the CPU CUDA probe stub,
attention code isolation and matching trainer initialization order. Final logs:
TEMP/iris-control-compile-lifecycle-final.txt, iris-control-compile-lifecycle-cpu.txt
(topology subset), iris-control-full-compile-regression-cpu.txt,
iris-control-compile-regression.txt (112 passing non-AOT cases),
iris-control-compile-attention.txt and iris-control-compile-ui-final.txt.
Frontend review covers compile enums/defaults, nullable dynamic settings,
required-value adjustments and restored recipes. Owner build/type-check and
physical official-weight Control acceptance remain pending. Main remains
7d24f293 with only its existing untracked cache directory; its active GPU run
was observed without allocating CUDA from these tests.


### TREAD with native mutable Block Swap (2026-10-11)

Native Full, LoRA, Standard and LLLite Control may now route image tokens while
streaming blocks. TREAD still executes every block, with the same kept indices
and RoPE rows captured by the checkpoint closure. Text stays complete and the
full patch grid returns before pixel refinement. Standard's separate branch
uses the base's indices; its CPU masters and optimizer ownership stay separate.
The old explicit TREAD/swap refusal is removed. Mutable memory preflight now
validates requested rewiring through the rewiring contract; inherited topology
is still checked by the loaded-topology resolver before staging. Rewired TREAD,
region training, stochastic-depth/swap and folded/swap remain unavailable.

| Method | Verified transfer subset | Actual CPU trainer receipt |
|---|---|---|
| Full | Floating base, two routed spans, ring1/2 | Floating and explicitly materialized ConvRot, Adafactor or grouped AdamW, save and exact optimizer restoration before continuation |
| LoRA | Floating/ConvRot base, two spans, ring1/2 | Floating/ConvRot, Adafactor or grouped AdamW, native adapter save and exact optimizer restoration |
| Standard Control | Separate frozen base and trainable branch, floating/ConvRot, both spans and rings | Fused-backward Adafactor or grouped AdamW, full-grid samples, save/latest continuation, frozen base unchanged |
| LLLite Control | Frozen floating/ConvRot base and resident Control parameters, both spans and rings | Zero-group regular AdamW or grouped AdamW, full-grid samples and save/latest continuation |

Resident versus transferred output/input-gradient/update oracles cover28 cases;
Control compares every parameter gradient and ownership. Sixteen actual trainer
cases cover public constructors and continuation. Control additionally compares
resident three-step runs against streamed two-step plus latest one-step runs:
final weights agree at rtol2e-5/atol3e-7 and Torch RNG matches exactly. Four public
request→YAML→runner preflight→edit cases preserve routing, swap/group count and
checkpoint settings. Three invalid CPU-device cases reject before component
load. The served schema/frontend adjustment retains supported routed-swap
recipes without resetting either flag.

These use tiny FP32 models, ratio.5, two explicit routed spans, fixed32px trainer
images and CPU transfer conductors substituted for physical CUDA. They do not
accept all ratios/spans/swapped counts/rings/checkpoint-prefix settings, MNT/GAS,
compile combinations, GPU memory/speed or image quality. API, OpenAPI and UI help
state the CUDA/checkpoint/fused-update requirements; defaults are unchanged.
Owner build/type-check and official-weight GPU acceptance remain pending.


Memory preflight also uses the effective constructor swap count when validating
requested topology, without mutating the saved config. Two configure/inherit
hybrid cases prove that a count supplied only on the constructor channel still
refuses before tensor movement. Native TREAD admission does not bypass this gate.

Final bounded receipt:53 routed-swap cases plus217 existing memory/TREAD/schema
regressions (270 unique backend cases), 61 frontend behavior/static cases and7
served-schema recipe-adjustment cases. Eight changed backend files compile;
six production modules import with CUDA untouched. Source enum/default/type and
restore-effect review found no added field or default. Frontend build/type-check
is still owner-run. Logs: TEMP/iris-routed-swap-final.txt,
iris-routed-swap-regression.txt (175 passes),
iris-routed-swap-regression-fixed.txt (the42 corrected residual/hybrid fixture
cases), and iris-routed-swap-ui.txt. The fixture correction omits routing kwargs
entirely on non-routed wrappers rather than passing unsupported null kwargs.
Main remains7d24f293, with only its pre-existing untracked cache directory.
The owner GPU run was observed; these checks allocate no CUDA.


### Stochastic depth with native mutable Block Swap (2026-10-11)

Full, LoRA, Standard and LLLite Control may now skip native trunk blocks while
streaming them. Sampling still executes every block; pixel refinement is never
dropped. Base and Standard branch share one validated drop mask, with TREAD spans
protected. The old explicit stochastic-depth/swap refusal is removed. Native
CUDA/checkpoint/fused-update requirements remain; region, rewired topology and
folded combinations retain their gates. API/OpenAPI descriptions and frontend
help/served-recipe retention now agree. Defaults remain unchanged.

A real LLLite CPU trainer exposed a frozen-input boundary: Torch's output
backward hook could run before checkpoint replay. A frozen managed layer has no
leaf-update callback to mark its fence complete, leaving that layer pending
after backward. The shared conductor now releases pending frozen tails only in
finish_backward, after autograd has finished. Mutable layers still need their
parameter-update fence. Two independent frozen-input/external-Control checkpoint
oracles repeat three backwards with ring1/2, compare every external gradient,
and require empty active/backward/recompute ownership and reset fences afterward.
Frozen tail release uses dirty=false and does not write back frozen weights.

The103-case CPU corpus includes56 resident-versus-transfer oracles with none,
alternating and all-drop masks; fourteen protected-TREAD oracles; twenty-four
actual trainer lifecycles; four public request/YAML/edit cases; three invalid CPU
preload cases and the two boundary oracles. Full/LoRA cover floating and ConvRot
bases (Full explicitly materializes the packed base) with fused-backward Adafactor
or grouped AdamW. Control includes Standard's separate branch and LLLite's
resident parameters, floating/ConvRot frozen bases and group/no-group routes.
The eight pure-depth and eight combined-Control runs compare resident three-step
results against streamed two-step plus latest one-step continuation, including
full-token samples: weights agree at rtol2e-5 with atol3e-7 (Adafactor1e-6), Torch RNG matches exactly
and frozen base tensors remain unchanged. All used gradients match the resident
oracle and skipped block parameters remain unchanged.

These are tiny FP32 CPU transfer receipts, not physical CUDA acceptance. Forced
mask oracles use rate.35, ring1/2 and the native four-block fixture; combined
oracles route span1:3 at ratio.5, while actual combined-Control runs route0:1.
All rate/bound/swap-count/checkpoint-prefix/format/MNT/GAS/compile combinations,
GPU memory/speed, quality and owner UI/build remain unaccepted. The shared
conductor change also needs physical cross-architecture GPU validation.


An existing pure-TREAD Standard/fused-Adafactor reference comparison varied at
9/24576 shared-core entries, with greatest absolute difference7.71e-7. It passed
with the previous tail implementation and with an instrumented current one;
all six current finish calls had zero frozen pending tails, so the new release
branch did not run in that case. The actual CPU trainer comparison now records
atol1e-6 for Adafactor only; other optimizers retain atol3e-7 and rtol2e-5.
RNG/frozen/skipped-weight checks remain exact, and independent output/gradient
oracles retain their existing tolerances. This does not claim bitwise Adafactor
parity or explain a physical GPU kernel's numerical behavior.


Final receipt:156 combined stochastic/routed-swap cases pass. The additional
125 existing stochastic-depth/shared-transfer/fence/schema CPU cases pass;
six physical CUDA-only shared-transfer cases are skipped. This is281 unique
passing backend cases, not287 GPU/CPU passes. Frontend61 behavior/static cases
and7 served-schema recipe-adjustment cases pass. Nine changed backend files
compile and seven production modules import with CUDA untouched. The final
Adafactor comparison retains its documented1e-6 absolute tolerance.
Logs: TEMP/iris-stochastic-swap-final.txt,
iris-stochastic-swap-regression.txt (125 other CPU passes,6 CUDA skips),
iris-stochastic-swap-import.txt and iris-stochastic-swap-ui.txt.
The failed original LLLite cases are replaced by the fixed final corpus;
the single strict-tolerance routed regression is covered by the final routed
corpus and the explicit tolerance note above. Main remains7d24f293 with only
its existing untracked cache directory. The owner GPU run was observed active;
no server restart or physical CUDA allocation was made for these tests.


## Text decoder training and artifact groundwork (2026-10-11)

`IrisTextEncoder.encode_training()` uses the native `_run` template, caption
budget, selected hidden layers and padding mask while retaining autograd.
Inference `encode()` and `null()` remain detached. The vendored source is not
modified. Native zero AdaLN gates block initial text gradients; the test fixture
randomizes those zero weights to represent a trained checkpoint.

Native saves can carry `text_encoder.*` language-decoder weights, declared by
`has_text_encoder=true` and `iris_text_decoder_config`. Loading first obtains the
local Qwen package, then strictly restores the bundled decoder before exposing
components. Decoder configuration is compared after normalizing JSON label-map
keys and dropping source-path/version/precision fields. Tokenizer/config assets
are still required locally; this is not a self-contained Qwen package. Unknown
components, undeclared or missing decoder payloads, key/shape/configuration
mismatches, non-floating/nonfinite tensors and requested-dtype overflow refuse.
Subsequent decoder reads verify declarations and exact index/shard key mapping
and read only decoder tensor payloads; paths must remain in the index directory.

ConvRot full-checkpoint export retains the dense decoder component. A restored
weight-content digest joins the existing local-package identity for frozen
training prompt caches, so two bundled decoder revisions cannot share that
identity. Generation caches already belong to the live encoder instance.

The actual local tiny Qwen3-VL decoder has a native RGB loss gradient and an
AdamW update. Single-file and sharded saves restore DiT and decoder tensors
exactly; prompt/null states match exactly, native two-step Euler generation
uses atol2e-7 (measured FP32 reload maximum1.19e-7 with identical weights), and
next-step losses/weights use rtol1e-6/atol1e-7. These are bounded CPU tolerances,
not a bitwise generation/optimizer or official-weight GPU claim. The source of
the tiny DiT floating reduction difference is not established.

`iris_3b_text_artifacts_test.py` covers these lifecycles, FP16/BF16 export,
ConvRot preservation, malformed/overflow/shard refusal, content identity, and
real Full trainer consumption of a bundled frozen decoder. Public
`train_text_encoder=true` remains rejected by API/direct trainer and hidden by
the existing frontend unsupported-capability adjustment. Optimizer/component
ownership, updated null/dropout/teacher conditioning, shared MNT/GAS replay,
public trainer sample/save/latest continuation and method-specific UI capability
wiring remain required before enabling Full TE training. TE LoRA also needs
separate training/generation adapter targets and artifact support.

Final CPU receipt:29 decoder-artifact cases and118 existing generation/export/
cache/shard/component-contract cases pass (147 unique cases). The final
export-validation run includes the29 decoder cases and7 existing export cases;
the remaining111 existing cases passed in the preceding full regression.
Export validates dense decoder key/shape geometry against a meta Qwen decoder
before publication, so malformed decoder payloads cannot be relayed into a
ConvRot artifact. Six changed backend files compile; seven production modules
import with CUDA untouched. Static frontend review confirms the existing
unsupported-feature checkbox/submission adjustment remains consistent; no
frontend build/type-check or owner UI acceptance is claimed. The385-row option
census passes its generator/check; the public TE refusal status is unchanged.
Logs: TEMP/iris-text-artifacts-final-regression.txt (145 passes) and
iris-text-artifacts-export-validation.txt (36 passes, including29 new cases). This
work does not complete the wider Iris parity objective. Main remains7d24f293;
the current owner GPU workload was observed active and was not touched.


## Full language-decoder training (2026-10-11)

Full now supports `train_text_encoder=true`, including decoder-only selection
with denoiser/bridge training disabled. The dense Qwen3-VL language decoder owns
`text_encoder_1` optimizer parameters and resolves `text_encoder_lr` through
the shared resolver, preserving explicit zero and falling back to the run LR.
The decoder enables its native gradient checkpointing when requested. Caption
encoding retains the native layerwise graph; shared MNT logic builds a fresh
graph per iteration. Frozen encoding remains detached and cache-compatible.

All four saved text-residency modes retain their public recipe value; the shared
trainer resolves trainable TE execution to `onthefly_gpu` each step. Ordinary
CFG dropout encodes the empty caption with gradients. Guidance teachers recompute
the empty caption without gradients from the current decoder, including after
that decoder is frozen. Sigma-null replacement obtains current differentiable
empty-caption states per MNT iteration; fixed startup states are not substituted
into the trainable branch. Qwen/Ming's frozen-teacher restriction is unchanged.

Preview temporarily selects decoder eval mode and restores mode/device on normal
completion and cancellation. Full saves carry decoder weights whenever TE is
selected or the base already contained a bundled decoder. This also preserves
learned conditioning across a later denoiser-only Full run. The previous artifact
section owns precision, strict restoration, companion-package and ConvRot rules.

API/OpenAPI accept Full TE and retain an explicit pre-load refusal for
LoRA/ReLoRA/native Control TE adapters. Public method capabilities expose Full's
checkbox and high-memory advisory; the actual outgoing property and method-switch
adjustment preserve restored Full choices and clear unsupported adapter choices.
The UI explains decoder-only selection, live encoding and local companion assets.
No frontend build/type-check or owner UI acceptance is claimed.

`iris_3b_full_text_training_test.py` drives actual tiny local Qwen weights through
Full constructors/datasets: DiT+TE batch2/MNT1/GAS1 and TE-only batch2/MNT2/GAS2
across all four saved text modes, sample/save/latest continuation, exact restored
weights and RNG, configured/fallback/zero LR, guidance/sigma-null updates, current
teacher states after freeze, frozen-bundle retention and cancellation cleanup.
Continued weight comparisons use rtol2e-5/atol1e-6; this is bounded FP32 CPU
acceptance, not bitwise optimizer arithmetic or official 4B GPU acceptance.

A pre-existing SenseNova static MNT test searched for the old bare architecture
guard and crossed unrelated assembly code. The same failure was confirmed on
committed HEAD; its assertion now anchors the actual non-collated guard. No
SenseNova production branch changed. Final verification receipts follow below.
The wider Iris integration goal remains active: TE adapters, vision/reference
feasibility, official native Control/Full-TE GPU, broader performance/quality and
owner UI/build acceptance remain outstanding. Main was observed unchanged at
7d24f293 and its active GPU workload was not touched.


Final receipt:250 unique CPU backend cases pass after correcting the stale
SenseNova static guard (249 passes in the broad run plus the fixed guard; the
39-case final MNT/Full-TE run rechecks the affected subset). The additional
served Control contract case also passes, for251 backend cases total. Served
Full TE6 and existing Control7 frontend behavior/static cases pass (13 total).
The shared component-checkbox fallbacks now read the schema defaults, removing
the former implicit TE=true fallback; explicit recipe choices are retained.
Static review also preserves the required boolean prop on Ming's conditioner
panel with a display-only Boolean conversion. Ten edited backend files compile
and seven production modules import with CUDA untouched. OpenAPI/request
schema descriptions and capability examples agree; the385-row census passes
with279 CPU subsets,5 GPU subsets,8 refusal-only rows,89 foreign-option static
rows and4 notices. The whole table is reviewed, not fully GPU accepted.
Logs: TEMP/iris-full-text-final-regression.txt,
iris-full-text-mnt-fixed.txt, iris-full-text-final-ui.txt.

The DiT+TE onthefly lifecycle additionally forces native writer sharding,
verifies the missing `.safetensors` -> sibling-index read fallback, and resumes
through `latest` with exact restored tensors/RNG and bounded continued-weight
parity. That final case passes in TEMP/iris-full-text-sharded-lifecycle.txt.
The typed-prop UI recheck passes in iris-full-text-final-ui-typed.txt, including
Full TE6 and Control7 frontend cases and frozen-bundle retention. This replaces
its earlier UI receipt; no frontend type-check/build was run.


## TE adapter generation groundwork: scheduled conditioning

The sampler now accepts an internal conditioning provider after per-step adapter
activation. It refreshes positive, CFG-negative and NAG-negative tensors and
masks together; Heun's correction uses the same step's encoding. The provider
receives the actual denoising step count for truncated img2img schedules and
never runs after observed cancellation. Existing callers retain fixed encoding.
The live encoder cache accepts an adapter-state identity or a read/write bypass,
so transient adapter embeddings need not pollute the frozen-base cache.

| TE adapter surface | Current evidence | Remaining work |
| --- | --- | --- |
| Scheduled sampler conditioning | Native Euler/Heun/DPM++2M parity; decoder sessions now feed refreshed positive/negative/NAG encoding after activation changes | Official-weight GPU acceptance |
| Adapter conditioning cache | TE adapter requests bypass the shared cache and retain only the last active-state encoding within the request; frozen-base entries remain independent | Optional cross-request adapter cache optimization |
| TE adapter training/public exposure | Full and LoRA are public; actual shared-trainer lifecycle/latest continuation, six adapter families, generation and API/UI capability paths are CPU verified | ReLoRA/Control TE shared-trainer/API/UI exposure, official-weight GPU and owner UI/build acceptance |

CPU verification:195 cases pass across scheduled conditioning, prompt cache,
native model, generation pipeline, NAG and guidance suites. Changed backend
files compile and production modules import with CUDA uninitialized. No GPU
or frontend build acceptance is claimed. Receipt:
TEMP/iris-scheduled-conditioning-final.txt. This is preparatory implementation,
not a claim that public TE LoRA is enabled or the integration goal is complete.


## Dense TE adapters: artifact and generation connection

Iris owns its reversible adapter key codec: existing `lora_unet_` keys remain
unchanged; `lora_te1_` identifies dense Qwen3-VL decoder attention/MLP targets.
Decoder adapter artifacts record normalized decoder configuration. Generation
and resume reject an incompatible configuration before installing/restoring
weights, and resume also requires matching decoder-component selection.
Decoder branches use the shared LoRA/LoHa/LoKr algebra and decomposition builders
and the `text_encoder_1` optimizer component. TE-only adapter preparation freezes
the denoiser; mixed preparation retains its installed DiT branches.

Generation installs decoder branches before encoding. Its per-request encoding
is refreshed only when decoder branch activation changes, after `set_step`.
GPU text encoding stages the DiT on CPU until the decoder finishes; encoding
results are CPU-owned. The global frozen-encoder cache is bypassed for decoder
adapter requests. Normal completion, cancellation and encoder failure release
both components and restore their original slots. The existing generation
LoRASelector's Text Encoder boolean is already wired to `apply_to_text_encoder`;
no new UI/API parameter or default is introduced in this backend phase.

CPU verification:283 unique cases pass (280 broad cases plus three new NAG/cleanup cases, with17 TE cases rechecked) across the TE adapter, DiT LoRA, generation,
prompt cache, scheduled sampler, ReLoRA resume and native Control suites. Six
adapter families perform real tiny-Qwen gradient updates, save, exact shared
LoRATrainer checkpoint restore and bounded generation parity (rtol2e-5/atol2e-6).
Tests also cover decoder configuration/scope refusals, activation ranges,
component toggles, encoding refresh counts and cache isolation. Six edited
backend files compile; normal API-root imports and four changed production
modules import with CUDA uninitialized. The pre-existing Control fixture's
missing `blocks_to_swap` field was corrected from central defaults; the Control
production adapter was checked identical to committed HEAD.
Receipts: TEMP/iris-text-adapter-final.txt and iris-text-adapter-cleanup.txt.
Main remains7d24f293. Official-weight GPU and owner UI/build acceptance remain
outstanding. Public TE LoRA training remains guarded pending full shared-trainer
lifecycle/latest-resume and method-contract/UI work; Full TE remains available.


## Public TE LoRA training and frontend contract

The public training contract now accepts `train_text_encoder` for Full and
LoRA. Constructor and config-only TE requests normalize to the same selected
component before loading. The dense decoder's attention/MLP adapters use the
shared six adapter pairs; decoder-only and DiT+decoder training are supported.
Full and LoRA both resolve `text_encoder_1_lr`, then `text_encoder_lr`, then the
run learning rate, including an explicit0. Trainable decoder encoding uses
live `onthefly_gpu` execution for every stored text-mode choice.

OpenAPI request descriptions, capability examples and served method contracts
agree. The frontend preserves TE selections when restoring or switching between
Full and LoRA; switching to a currently unsupported TE method clears the choice.
Checkbox/default/outgoing API paths and the decoder artifact guidance are
statically reviewed and exercised against the served schema. Full's help explains
bundled weights; LoRA's help explains decoder attention/MLP factors. Local
Qwen tokenizer/config assets remain required. No frontend build/type-check was
run, and owner UI/build acceptance remains pending.

`iris_3b_lora_text_training_test.py` drives real tiny local Qwen weights through
8 LoRA lifecycles (four stored modes, DiT+TE MNT1/GAS1 and TE-only MNT2/GAS2),
plus five additional adapter-family lifecycles, config-only live selection and
8 Full/LoRA LR precedence cases. It checks actual gradients/updates, preview
PNG, generated conditioning from training artifacts, exact checkpoint restore,
latest optimizer-step/RNG continuation and bounded continued-factor parity
(rtol2e-5/atol1e-6). This remains FP32 CPU acceptance, not official 4B GPU or
all-configuration acceptance. ReLoRA/Control TE merges/ownership and vision/
reference integration still require their own implementation and acceptance.

Current receipt:149 backend CPU cases pass across public LoRA TE, Full TE,
component contracts, decoder adapter sessions and frozen-component regression;
served-schema frontend6 cases pass within that run. Eight edited backend files
compile and the five changed production modules import with CUDA untouched.
The385-option census passes with281 CPU subsets,5 GPU subsets,8 refusal-only
rows,87 foreign-option static rows and4 notices; no row is unassessed. Its
TE/LR rows now describe actual consumption rather than the prior frozen-only
scope. Main remains7d24f293. Receipt:
TEMP/iris-lora-text-public-final.txt.


Final public TE LoRA receipt: the current-state101-case recheck passes after
central-default normalization, adding two actual LoRA guidance/sigma-null
lifecycles and ten shared capability/Control cases to the149-case broad run
(161 unique backend cases). Served frontend Full/LoRA TE6 and Control7 behavior/
static cases pass,13 total. Both ordinary stochastic guidance and per-MNT
sigma-null encoding retain differentiable current decoder adapters and update
their factors. No GPU context was created. Receipt:
TEMP/iris-lora-text-final-contract.txt. The385-row census was regenerated and
`--check` passed; eight refusal-only rows cover vision/reference and native-codec boundaries.
TE ReLoRA/Control remain method restrictions on the CPU-subset TE row. The broader integration goal
remains active.


## ReLoRA decoder companion groundwork

ReLoRA base export now temporarily unwraps both DiT and decoder adapters through
one ExitStack and writes the merged dense decoder into the native companion.
The decoder is also retained when a later denoiser-only run starts from a learned
bundled decoder. The existing sibling filename/digest/counter record and bundle
schema remain applicable; the file digest now covers any bundled decoder too.
Loading that companion attaches the same base digest to both model components.
A decoder adapter's generation and resume gates require both its normalized
configuration and the recorded merged decoder identity. A fresh external decoder
with matching shapes/configuration cannot substitute for the merged decoder.
Writer failures restore the original module slots in both components.

This is artifact/generation groundwork, not public ReLoRA TE acceptance. The
new tests use actual public LoRA trainer weights plus the shared merge/reinit
primitives, then update nonzero residual factors. They verify exact merged-decoder
restore, combined base+residual text conditioning and DiT prediction within
rtol2e-5/atol2e-6, identity refusals, writer rollback and later frozen-decoder
retention. The full ReLoRATrainer merge/reset/warmup/save/latest TE lifecycle,
optimizer/RNG continuation, API/OpenAPI method capability and frontend exposure
remain required before removing the public TE ReLoRA guard.

Verification:126 unique CPU cases pass (61 artifact/session cases and69 existing
ReLoRA resume/bundle/recovery/retention cases with four overlapping cases). The
four strengthened text+DiT prediction cases pass again in the final focused
run. Four changed backend files compile; normal API-root and three changed
production modules import with CUDA uninitialized. Receipts:
TEMP/iris-relora-text-artifacts.txt, iris-relora-text-artifacts-final.txt and
iris-relora-text-prediction.txt. Main remains7d24f293; observed GPU usage was
19875MiB/73%, so no GPU acceptance run was attempted. The integration goal
remains active.


## ReLoRA live decoder lifecycle CPU evidence

`backend/tests/iris_3b_relora_text_training_test.py` now exercises the actual
ReLoRATrainer with the public method/component gates bypassed only by a scoped
pytest fixture. Six combinations cover TE-only and DiT+TE, step/epoch merges,
full reset and magnitude/random pruning, warmup restart, MNT/GAS1 or2 and all
four requested text encoding modes (live TE forces onthefly). Actual PNG dataset
training produces previews and changes the merged decoder base; TE-only runs
leave the DiT unchanged. A complete validated step6 bundle is copied into an
isolated output directory and selected through `resume_from_checkpoint=latest`.
Continued noise-step inputs, losses and model state match uninterrupted step8
training within rtol2e-5/atol1e-6. RNG and learning rates match exactly; final
optimizer groups/state, merge count and scheduler epoch also match.

This CPU subset does not remove the architecture-wide ReLoRA refusal. Extended
EMA/fused/offload/MNT/REPA combinations and official-weight GPU acceptance remain
pending; public API/OpenAPI/UI TE ReLoRA restrictions therefore stay in place.
The prior companion-only note above is superseded for this six-case lifecycle
subset, not for public acceptance. CPU receipt: TEMP/iris-relora-text-latest.txt,
6 passed. The broader integration goal remains active.

Final related regression:75 CPU cases pass, covering the six live TE lifecycle
cases, decoder companion artifacts, denoiser continuation, bundles, recovery
and retention. The new backend test compiles and imports through the normal API
root with CUDA uninitialized. Receipt: TEMP/iris-relora-text-lifecycle-final.txt.
The385-option table generator/check remain synchronized. Main is7d24f293;
GPU13769MiB/68% was in use by the owner, so no GPU test was attempted.


## ReLoRA method identity, MNT/offload and REPA CPU evidence

The shared method resolver now recognizes the actual ReLoRATrainer and its
subclasses through the MRO, including runs whose generated train section carries
no method name. It no longer silently classifies those trainers as LoRA. Iris
hybrid topology accepts the internal ReLoRA method for the verified foundation;
the architecture-wide public ReLoRA and TE component acceptance gates remain.
The frontend method selector still consumes the served training_unsupported
reason; no public API/default or UI availability changes accompany this fix.

`iris_3b_relora_mnt_offload_test.py` covers four noise modes, MNT3/GAS2, four
merge/reinit cycles, restart warmup and blocking/pinned/both input-checkpoint
policies. Offload-on and offload-off produce identical noise, timestep, loss,
RNG and LR traces on CPU. Step6 continuation restores the final weights and
optimizer within rtol2e-5/atol1e-6, with exact RNG, LR and merge/scheduler counts.
Physical CUDA storage/transfer tests are not represented by this CPU evidence.

`iris_3b_relora_repa_test.py` covers residual and hybrid U-Net with REPA depths1/3,
shared MNT2 and blocking input offload. Projector weights and optimizer moments
stay exactly unchanged across each merge/reset itself, while dataset updates
change projector weights. The frozen tiny teacher remains without gradients.
Validated bundles include the projector sidecar; checkpoint construction restores
it exactly, and step6-to8 continuation matches uninterrupted final DiT/projector
weights and optimizer within rtol2e-5/atol1e-6 and exact RNG/counters. This does
not cover official teacher weights, GPU behavior, EMA or fused updates.

The existing shared method gate fixtures now include current Anima block,
LTX attention and SDXL checkpoint identity/metadata loader boundaries. Their
method assertions remain intact. The REPA topology test now follows the shipped
Iris partition allowance while retaining TREAD/BlockSkip refusal assertions.
The broader integration goal remains active; ReLoRA public acceptance still
requires the remaining extended options and official-weight GPU evidence.

Verification:235 unique related CPU cases pass across the final127-case joint
method/component/REPA/TE/MNT/rewiring run, the72-case shared-gate/resume/pruning
run (33 overlap) and79-case checkpoint-input/MNT run (10 overlap). Two physical
CUDA transfer cases are skipped. The six changed backend files compile and
normal API-root plus both changed production modules/new tests import with CUDA
uninitialized. Receipts: TEMP/iris-relora-extended-final.txt,
iris-relora-shared-gates-final.txt and iris-relora-mnt-offload-final.txt. The385
option generator/check agree. Frontend static review confirms method refusal
still comes from served capabilities; owner build/type-check remains pending.
Main remains7d24f293; observed GPU usage was20074MiB/100%, so no GPU acceptance
was attempted. No server lifecycle command was issued.


## ReLoRA effective-weight EMA

The previous factor-only EMA changed its prediction during a merge/reinit with
no intervening optimizer update: the tiny CPU reproducer differed by0.10538.
Iris ReLoRA now maintains an FP32 shadow of every adapted effective linear weight
`W_base + scale * B @ A`. At each applied EMA cadence the shadow follows
`S = decay**k * S + (1-decay**k) * W_effective`, where k is ema_update_every.
Merge/reinit leaves S unchanged. Other trainable structural/REPA parameters retain
ordinary parameter EMA. Native LoRA/Full and non-Iris ReLoRA behavior is unchanged.

EMA export temporarily installs the dense shadow into the original weights and
zeros the adapter up factors. The native companion therefore carries the EMA
model itself, with an ordinary zero-delta adapter artifact for the established
loader/session contract. Disk-backed stashes restore DiT and decoder live weights
on write failure. Shadow resume requires complete names, shapes, FP32 finite
values and a valid update counter; old factor-only states are refused explicitly.
The decoder-bundling decision is shared by export and initial capacity estimation,
so a TE companion is counted for both live and EMA base copies.

This costs four bytes per adapted dense weight plus auxiliary trainable parameters
in the selected EMA shadow storage. EMA state files also contain those dense
weights; exports need rollback disk space and CPU EMA requires dense transfers.
Startup reports exact shadow GiB. Official-weight memory, transfer latency,
CUDA/offload/fused combinations and public ReLoRA acceptance remain pending.
The trainer retains its state after the shared train-end cleanup so callers can
inspect outputs or continue training, as the existing trainer contract requires.

`iris_3b_relora_ema_test.py` verifies the independent EMA recurrence, cadence1/2,
merge prediction invariance, native/hybrid, DiT+TE and TE-only, hybrid REPA,
loadable EMA companion conditioning/DiT prediction, full optimizer/live/EMA/RNG
continuation, seven malformed/old state refusals, export failure restoration
for both components and TE-aware first-save capacity. All9 new CPU cases and
33 related bundle/retention/text artifact/ordinary EMA cases pass. Receipt:
TEMP/iris-relora-ema-complete.txt. Four changed backend files compile and the
normal API-root plus three production modules import with CUDA uninitialized.
The integration goal remains active.

Final verification:113 unique CPU cases pass (42 EMA/bundle/retention/artifact
cases,70 shared-LR/no-EMA ReLoRA continuation cases and1 served frontend contract
case). The9 EMA cases pass again after the transfer policy is finalized, with
CPU shadow reads using completed transfers; the hybrid EMA REPA sidecar is also
verified against exact projector shadow values. All6 served frontend method/
restore cases pass. Receipts: TEMP/iris-relora-ema-resume-regression.txt,
iris-relora-ema-transfer-final.txt, iris-relora-ema-repa-export.txt and
iris-relora-ema-frontend.txt. UI static review confirms the new dense EMA memory
notice is limited to Iris+ReLoRA+EMA; schema defaults, method refusal and outgoing
parameters remain unchanged. Owner build/type-check are pending. The385-option
generator/check agree. Main remains7d24f293; latest observed GPU usage3558MiB/13%
was active, so no GPU acceptance was attempted.


### ReLoRA fused mutable offload and EMA foundation

The CPU mutable-transfer-engine oracle now exercises real shared-trainer fused
Adafactor and grouped AdamW updates against resident regular optimizers. Cases
cover native/residual U-Net, EMA on/off, all three reset strategies, checkpoint
input offload off/blocking/pinned/both, eight updates/four merges and step6
continuation. The public whole-method ReLoRA gate remains in place; these tests
bypass it locally and do not establish physical CUDA or official-weight parity.

Merge/reinitialization edited CPU masters but retained cached device-slot values.
Iris now flushes masters before merging and invalidates idle slot mappings after
reinitialization, preserving slot allocations. The engine rejects invalidation
while a layer owns an active slot. Regression tests verify dirty writeback,
external master edits, pointer ownership and storage reuse.

Fused updates previously skipped EMA entirely. Only Iris ReLoRA opts into the
new fused EMA capability; ordinary trainers keep their existing refusal. Its
EMA reads wait for mutable master transfers before averaging effective dense
weights. A delayed-transfer test independently checks the resulting shadow.
Dense FP32 shadows retain the previously documented memory/disk cost.

Iris pruning now traverses adapter parameters in a stable global order across
optimizer partitions, retaining random-mask assignment. Selective resets also
prune factored Adafactor row/column second moments, preserving steps/RMS and
unselected auxiliary state. Independent mask tests cover both pruning methods
and ratios0/0.5/1; the existing real AdamW merge/resume assertions are retained.

The shared constant-feature fake encoder produced identical layer vectors and
near-zero Q/K gradients. Floating-point noise in those gradients was amplified
by Adafactor normalization. This fused lifecycle fixture uses deterministic
varying layer/token/dimension features, keeping the original comparison bounds
(rtol2e-5, atol1e-6); no production optimizer numerics were relaxed.

Official code and weight pages reconfirm Apache-2.0:
https://github.com/speridlabs/iris-3b#license and
https://huggingface.co/speridlabs/iris-3b#license.
Vendored LICENSE/NOTICE and artifact provenance remain retained.
Main is still7d24f293; no main checkout was edited.


Final receipt: TEMP/iris-relora-fused-master-final.txt,78 passed/6 physical-CUDA
skips. This includes the5 fused/offload/transfer cases,24 pruning cases,5 CPU
mutable-transfer cases,9 dense EMA cases and35 shared ReLoRA scheduler cases.
Eight changed backend/test files compile; the API root and all5 changed
production modules import with CUDA uninitialized. The385-option generator and
check agree (281 CPU subsets,5 GPU subsets,8 refusal-only,87 foreign static,
3 shared notices,1 nonapplicable). GPU usage15041MiB/92% was active, so physical
GPU tests were not attempted. No frontend/API/default surface changed in this
phase; owner build/type-check and remaining integration acceptance are pending.


### Native Control trained-decoder artifact and generation foundation

Native Standard/LLLite controls can carry an optional dense Qwen decoder using
`text_encoder.*`, `has_text_encoder` and `iris_text_decoder_config` metadata.
The existing control declaration stays at schema1 and no-decoder artifacts
remain compatible. This is artifact/generation groundwork for Control TE
training; the public `train_text_encoder` Control gate is deliberately still
closed. No shared-trainer Control TE lifecycle is claimed here.

Standalone discovery validates the exact declared decoder keys, floating dtypes,
shapes and Qwen configuration through meta tensors without loading weight values.
Actual load/export additionally rejects nonfinite tensors. Complete payloads
are checked before live control weights change; invalid exports leave existing
files untouched. Loading keeps decoder tensors on CPU as an ordinary artifact
attribute, separate from the Control module's trainable parameters/device moves.
Restoring a legacy artifact removes stale attached decoder state.

The public generation mixin installs the Control decoder before neutral TE
adapters attach, so text LoRA/LoHA operate on the learned dense decoder. At
request exit or exception, disk-backed rollback restores decoder tensors and
checkpoint/merged-base identity. The stash costs temporary disk equal to the
currently loaded decoder's state (roughly8GiB for4B BF16 or16GiB FP32) plus the
shared stash capacity margin; artifact tensors also consume CPU RAM. No physical
CUDA cost/performance acceptance is implied by tiny CPU tests.

An included decoder is applied at full weight for the entire enabled Control
request; Control strength/windows/layer weights govern Control residuals.
Different included decoder states/configurations cannot be combined. Identical
included states are compatible; controls without a decoder share the selected
conditioning encoder. A decoder-bearing control without an encoder refuses
before sampling. Decoder replacement clears stale merged-base TE identity for
the scope, and restores it afterward.

`GET /api/v1/controlnets/{path}/info` now reports `has_text_encoder` from validated
headers (false for legacy/failed inspection). OpenAPI schema/example and frontend
`ControlNetInfo` are synchronized. The native Control detail panel explains full
weight application and incompatible decoder combinations. UI static review
covers reset on path/reload, stale-response cancellation, loading/error states,
legacy-server optional-field compatibility and unchanged outgoing Control
parameters. Owner frontend build/type-check remain pending.

Actual local Qwen joint Control/decoder updates, save/reload, native sampling and
next optimizer update are verified for Standard and LLLite. Additional tests
cover three decoder export dtypes, legacy restoration, malformed declarations/
keys/shapes/dtypes/nonfinite values, failed-export preservation, public generation
success/cancellation/body failure, identity restoration, TE LoRA/LoHA composition
and REST/OpenAPI presence. Public Control TE training still needs optimizer
ownership/LR, component/conditioning-policy identity, initial capacity accounting,
shared-loop preview/EMA and complete-bundle latest continuation before its gate
can be lifted. Official4B decoder and Control GPU acceptance remain pending.


Final CPU receipt: TEMP/iris-control-te-complete-regression.txt,368 cases passed,
including31 new combined decoder cases and existing Control artifacts, Standard,
generation, manager, text artifacts/adapters, public pipeline and shared Control
trainer cases. Five changed production files plus the new test compile; API-root
and all changed modules import with CUDA uninitialized. The final OpenAPI response
example validates against `ControlNetInfo`. The385-option generator/check agree;
classification counts are unchanged. Main remains7d24f293. Latest GPU observation
4625MiB/7% was active; no GPU acceptance or server lifecycle action occurred.
Frontend static review passed for the new model-detail information; owner
build/type-check remain pending. The full integration goal remains active.


### Native Control shared-trainer decoder foundation

The Iris Control freeze hook now preserves the TE selection resolved by its
loader. It freezes the base DiT/vision components and enables only the selected
floating Qwen decoder (including decoder gradient checkpointing). The native
Control optimizer has disjoint Control and `text_encoder_1` groups; decoder LR
uses the existing TE1 > common TE > run LR resolver. This path remains behind
public Control TE component/capability refusals, bypassed only inside the CPU
integration fixture until the remaining run contract is complete.

Control saves bundle the decoder when trained or when a learned frozen decoder
was retained. Pretrained combined controls restore their decoder before a new
run; freezing it keeps the learned conditioning intact and writes it back in
subsequent saves. Resume requires a bundled decoder when TE is selected.
`prepare_component` stages decoder validation and dtype/device conversion so
configuration disagreement and FP16 overflow fail before either live Control
or live decoder tensors change. The Control conversion is also validated first.
This establishes validation-before-mutation, not a claim of rollback after a
fatal runtime/device-copy failure.

The first-save capacity estimate uses actual native Control/bundled decoder
state sizes, optimizer-owned auxiliary weights, optimizer state estimate and
metadata margin. It counts learned frozen decoders too, and additionally budgets
EMA companion weights and FP32 shadow state. Measured prior weight/state maxima
remain authoritative once available. The estimate is a conservative first-save
fallback rather than a serialized-size oracle for every optimizer.

Ordinary shared EMA previously read only the new output directory when an Iris
checkpoint was explicitly resumed elsewhere. It now uses the existing Iris
sidecar resolver, matching model/training-state/optimizer source ownership.
Non-Iris path behavior remains unchanged. Standalone EMA test stubs bind the
actual resolver while preserving their cadence/invalid-counter assertions.

`iris_3b_control_text_training_test.py` drives the real shared trainer with local
Qwen weights: Standard/LLLite, all4 requested text modes forced live when TE is
trainable, TE1 LR precedence, MNT1/2 and GAS1/2, frozen DiT, real Control/TE
updates, previews, complete step2 weights/state/optimizer companions, continuation
to step4 in another output directory, EMA shadow/counter/companion decoder and
optimizer/model/RNG/scheduler comparison. It verifies initial capacity against
actual saved step2 files. Two further cases start from a combined pretrained
Control with frozen TE and retain that decoder through cached text training and
subsequent exports. Four rejection cases verify both components remain unchanged
for decoder configuration disagreement, conversion overflow, absent component
and absent matching encoder.

Public Control TE still needs conditioning-policy/tokenizer identity binding,
complete-bundle `latest` selection and per-run ownership/refusal contracts before
its gate is lifted. Fused/offload/extended-option and official4B decoder GPU
acceptance remain pending. No API/default/frontend training availability changed
in this phase; the previous info UI remains available for combined artifacts.


Final receipt: TEMP/iris-control-te-verified.txt,254 CPU cases passed/1 CUDA-only
stash case skipped. This includes14 new shared Control TE lifecycle/retention/
staging cases,79 existing control-artifact cases,31 combined-artifact/generation
cases and ordinary/ReLoRA EMA, capacity, decoder artifact and existing Control
trainer regressions. Five changed production modules and two test files compile;
API-root and all changed production modules import with CUDA uninitialized.
The385-option generator/check agree and classification counts are unchanged.
Main remains7d24f293; observed GPU usage4642MiB/48% was active, so no GPU acceptance
was attempted. Public training/API/default/UI method availability is unchanged;
Control TE still requires the remaining contracts above before release. The
full integration goal remains active.


### Native Control prompt-conditioning identity

New shared-trainer Control exports (ordinary and EMA, with or without a dense decoder) include `sushi.iris.text_conditioning`. Schema 1 records the actual encoder dimension, output length, ordered 1-based hidden-layer selectors, prefix/suffix token IDs, padding ID, caption budget, special-token splitting policy, overflow behavior (error versus truncation), and SHA-256 of the serialized native tokenizer processing graph/vocabulary/added tokens. The recipe identifies the native caption/suffix assembly and masked output slice. Serialization excludes tokenizer backend padding/truncation because Iris calls caption tokenization without either and assembles its own batch; local paths, runtime dtype, attention backend, compile/cache settings, warning cadence and counters do not enter semantic identity.

Header inspection validates the declaration before materializing weights, including base-model text dimension/length/LAP layer count and bundled decoder dimension/layer bounds. Export rejects inconsistent declarations before replacing an existing file. Generation checks every selected Control contract against the loaded encoder before applying any bundled decoder or entering the sampling body. Pretrained Control creation and checkpoint restoration perform the same comparison before decoder/control weight mutation. Selected-TE shared-trainer resume additionally requires the declaration; generation and intentional pretrained weights-only loading retain legacy artifacts without a declaration. Legacy artifacts therefore cannot prove tokenizer/selector equivalence and are not evidence for the new strict resume contract.

`backend/tests/iris_3b_conditioning_contract_test.py` uses the actual local tiny Qwen encoder for Standard/LLLite round trips, request rollback, semantic mismatch refusals with and without bundled decoders, malformed/duplicate/oversized metadata, base/decoder consistency and preservation of an existing export on refusal. The older frozen synthetic encoder fixture now exposes explicit tokenizer/conditioning fields to support existing trainer regressions; it is not evidence for real Qwen tokenization. Public Control TE training remains gated: durable complete-bundle latest selection and per-run ownership/refusal still need acceptance, followed by extended/fused/offload and official-weight GPU verification. API/default/frontend training availability is unchanged by this foundation.

Frontend static review: the native trained-decoder note in `frontend/src/components/common/ControlNetSelector.tsx` now states the matching tokenizer/conditioning requirement. Presence detection remains driven by the existing validated `has_text_encoder` API field, with path changes clearing stale state and asynchronous responses guarded. No API parameter/default/response schema was added. Owner-run frontend build/type-check and physical GPU acceptance remain pending.

Verification receipt: 252 CPU regression cases passed (native real-Qwen conditioning, Control TE shared lifecycle/EMA/explicit resume, combined artifacts/generation, existing Control trainer/artifact/generation/info API, and Full trainer). A final export/header 64-KiB symmetry check and existing-file preservation case were added afterward; all 41 conditioning-contract cases passed on the final source. Seven changed backend/test files compiled, and API-root plus all four production modules imported with CUDA triggers stubbed and CUDA uninitialized. The option-table generator/check agrees on all 385 classifications, unchanged. Main remains `7d24f293`; the owner GPU was observed occupied, so no official-weight GPU run was started. Complete-bundle latest/run contracts, broader option acceptance and owner frontend build/type-check remain pending; the full Iris goal is active.


### Native Control decoder-training completion receipts

Selected-TE Control training now publishes `<checkpoint stem>_control_bundle.json` only at the shared final save boundary, after ordinary weights, training-state/RNG, optimizer, and optional EMA shadow/loadable EMA export exist and validate. The receipt binds sibling filenames by SHA-256, update/epoch counters and TE/EMA selection. The live-weight file separately declares `sushi.iris.control.train_text_encoder`; removing a receipt and disabling TE cannot turn a selected-TE checkpoint into a permissive legacy resume. New shared-trainer frozen-decoder exports declare false, while standalone legacy artifacts may omit this ownership declaration.

Before loading live components, selected-TE explicit resume and latest validate the receipt, hashes, native Control/decoder/conditioning headers, source counters and condition seed, both Python RNG snapshots and CPU/CUDA byte declarations, named Control/decoder optimizer ownership and finite moments, and optional exact FP32 EMA shadow names/shapes/finite values/counter. RNG validation uses private generators and does not advance global RNG or create a CUDA context. Source TE/EMA selection must match; a deliberate weights-only restart remains available through `controlnet_pretrained_path`. Latest skips an incomplete/incompatible candidate in favor of an earlier complete compatible set; if candidate files exist but no selected-TE set is complete, it refuses rather than silently starting fresh. A genuinely empty new run still starts fresh.

An ordinary-weight rewrite removes its old receipt before saving; receipt publication is an fsynced temporary-file replacement. A failed rewrite/publication retains individually valid weights for pretrained initialization but does not claim exact continuation. This is a completion marker, not an all-member rollback transaction: an overwritten same-step set can lose resumability on failure, and earlier complete steps are the fallback. Checkpoint rotation removes the receipt with its weight entry; independent optimizer retention can make an older receipt incomplete, which validation detects. Hashing and semantic validation add disk reads and temporary CPU optimizer/shadow deserialization cost, especially for the official dense 4B decoder; physical GPU and full-size acceptance remain pending.

`backend/tests/iris_3b_control_resume_bundle_test.py` drives actual tiny-Qwen Standard/LLLite training with EMA on/off and verifies every member's missing/tampered fallback, explicit refusal before component/global-RNG mutation, missing-receipt/disabled-TE refusal, no-complete-candidate refusal, intentional frozen pretrained initialization, schema/path/digest/duplicate-JSON refusals, semantic revalidation after recomputed matching hashes (RNG, counters, ownership, optimizer NaN, EMA dtype/counter/NaN), selection mismatch, receipt publication failure cleanup and retention membership. The original `iris_3b_control_bundle_test.py` remains the separate Control composition test suite. Existing `iris_3b_control_text_training_test.py` supplies bounded explicit continuation parity; public Control TE still requires its full per-run/extended-option acceptance review, and official-weight GPU and owner frontend build/type-check are pending. Auxiliary optimizer parameters beyond Control and decoder are deliberately not accepted by this strict receipt foundation; their restorable artifacts must be wired before accepting such selected-TE combinations.

Receipt schema 1 initially refused non-null `occurrence_gradients` references. Schema 2 below owns that optional gradient/scaler member; auxiliary optimizer artifacts beyond Control/decoder remain a separate acceptance boundary.

Verification receipt: 308 CPU cases passed and one CUDA-only EMA stash case skipped (new actual Control TE bundle refusals/fallback, shared decoder training/EMA/explicit continuation, Control artifacts/trainer/composition/combined decoder generation, checkpoint capacity/retention, and semantic conditioning). After adding the pending-occurrence-gradient refusal, all nine real bundle boundary cases passed again on the final source. Six changed backend/test files compiled and API-root plus all five production modules imported without CUDA initialization. The 385-option table regenerated and checked with unchanged status counts. Main remains `7d24f293`; the owner GPU was observed using 12,481 MiB at 59%, so no CUDA test or official-weight run was started. Public Control TE and frontend availability are unchanged; full per-run/extended-state/option acceptance, official GPU and owner frontend build/type-check remain pending. The full Iris goal remains active.


### Control TE pending-gradient/scaler continuation

Receipt schema 2 adds a boolean `gradients` declaration and, when training state has an occurrence-gradient reference, requires the corresponding sibling `<stem>_gradients.pt` with its SHA-256. Schema 1 remains readable for ordinary checkpoints with no pending gradients. Publication and resume validate reference version/name/step/size/GAS/count, complete optimizer-owned shape inventory, each stored gradient's name/shape/exact parameter dtype/finite values, and GradScaler presence plus valid scale/growth/backoff/interval/counter. Pending-gradient resume also requires exposure-multiplier selection and checks an explicitly configured GAS before loading components; the shared runtime still enforces actual train-call GAS and plan compatibility. No unknown gradient/scaler state is silently omitted from the receipt.

`core.training.occurrence_checkpoint.validate_pending` is shared with restoration, so validation completes before any live gradient/scaler mutation. Explicit Iris restoration prioritizes the selected checkpoint's directory even if the destination contains a same-named gradient sidecar. Current pending gradient bytes are reserved in both initial and measured Control save-capacity estimates. A measured set may already include a prior gradient file, so that reserve is conservative; it avoids under-budgeting when a prior save fell on a GAS boundary with no pending gradients.

Real exposure training revealed a separate RNG issue: saving within `occurrence_batches` captured its locally seeded stream, which the scope later discards. Iris now lets the scope expose its outer CPU/CUDA/Python states to the trainer. Checkpoints save those outer states, while resumed exposures reconstruct their own deterministic local stream. Scope success, generator close and exception all restore previous owner metadata and global states. Non-Iris callers retain the previous scope behavior.

`backend/tests/iris_3b_control_pending_gradients_test.py` runs actual local Qwen decoder + Standard/LLLite Control, exposure multiplier2, GAS3, MNT2, EMA on/off, and step2-to8 explicit continuation in a different directory. It compares per-loss Torch RNG, final Control/decoder weights, optimizer, EMA shadow/counter, scheduler and final RNG; tests same-named destination shadowing, gradient-member digest refusal, multiplier selection, and initial save budgeting. `backend/tests/occurrence_checkpoint_validation_test.py` verifies actual CPU GradScaler partial-gradient restoration and exact next AdamW update/scaler parity, twelve malformed-payload pre-mutation refusals, and outer-scope cleanup paths. CPU GradScaler evidence is not physical CUDA acceptance. The original bundle corruption suite also checks v1 compatibility.

This supersedes the earlier pending-gradient refusal subset. Public Control TE stays gated while auxiliary optimizer artifacts and the full per-run/extended-option review remain pending; official 4B/GPU and owner frontend build/type-check are still pending.

Verification receipt: 100 CPU cases passed on the final source, including four actual Control TE exposure/GAS3/MNT2 continuations, all bundle refusals/v1 compatibility, sixteen pending-gradient/scaler/outer-scope checks, shared concept exposure tests, both actual Ming exposure continuations, ordinary Control TE lifecycles, Iris preparation-interrupt resume and checkpoint capacity/retention. Nine changed backend/test files compiled, and API-root plus all five production modules imported without CUDA initialization. The shared exposure OOM test stub was updated with its missing non-Iris architecture flag; its loss-order assertions are unchanged. The option table regenerated and checked at 385 unchanged classifications. Main remains `7d24f293`; owner GPU use was observed at 12,683 MiB/16%, so no GPU run was started. Physical CUDA scaler/transfer, official-weight cost and public extended-option acceptance remain pending. API/default/frontend training availability is unchanged and the full Iris goal remains active.


### Native Control REPA projector lifecycle

Iris Control now appends the shared REPA projector optimizer group (Control LR times `repa_proj_lr_factor`). The previous Control-specific adapter omitted this group and never saved the projector despite computing alignment loss. Native Control saves its projector atomically to `<stem>.repa.safetensors` with exact model/component and step/epoch metadata. Loading validates every projector tensor's name, shape, FP32 dtype, finite values and target conversion before restoring either Control or decoder weights, then applies the prepared projector. Counter-bound sidecar restoration is deferred until Control's own resume path selects its checkpoint, rather than treating the frozen base package as the projector's resume source. Projector warm start from an explicitly selected base remains the existing shared behavior.

Selected-TE completion receipt schema 3 adds `repa` and hashes both ordinary and loadable EMA projector sidecars when enabled. Optimizer/EMA/pending-gradient inventories include the projector, and resume refuses a REPA selection mismatch. Schema 1 ordinary and schema 2 pending-gradient receipts remain accepted for runs without REPA. Latest weight validation checks required projector state; missing/incompatible required heads do not silently resume as fresh projectors. Pretrained Control weights-only initialization remains separate from continuation.

Shared checkpoint member enumeration now counts and removes `.repa.safetensors` for single-file and sharded entries. Checkpoint DB registration excludes projector and Control receipt files from primary candidates, so the Training Monitor refers to the actual model entry. No API field/default/frontend option was added; UI-facing correction is in the existing checkpoint listing path, with owner build/type-check still pending.

`backend/tests/iris_3b_control_repa_training_test.py` verifies actual local Qwen + Standard/LLLite Control, TE disabled/enabled, live projector updates and disjoint owned group/LR, frozen transformer/teacher, MNT2/GAS2, step2-to4 external-directory projector/model/optimizer/RNG continuation and TE EMA shadow/counter. Six corrupt/missing projector cases refuse before all three live components change; atomic publication failure retains the previous sidecar and cleans temporary files; rotation deletes old projector state while keeping the latest. Existing bundle/pending-gradient tests check v1/v2 compatibility. The teacher is the tiny frozen REPA fixture; official teacher/GPU, teacher/tap configuration changes, rewired Control + REPA combinations and other extended-option acceptance are not claimed by this subset. Public Control TE stays gated pending its full per-run acceptance review.

Final Control REPA verification: 263 CPU regression cases passed before the late shared member-enumeration/DB filtering corrections. After those corrections, 72 CPU cases passed covering actual Control REPA, checkpoint capacity/retention/DB registration, completion receipts and pending gradients. A final four-case actual Control REPA rerun passed with explicit ordinary and EMA projector rotation assertions. Nine changed backend/test files compiled and API-root plus all five production modules imported without CUDA initialization; the last test edit compiled and imported through that same CPU wrapper. The option census regenerated and checked at 385 unchanged classifications. No server lifecycle, frontend build/type-check or GPU allocation was performed.

### Public native Control decoder training

The public component validator and method-scoped capability table now allow optional dense Qwen decoder training with Standard and LLLite Control. OpenAPI is synchronized with runtime descriptions and capability examples. The YAML generator previously overwrote the accepted TE selection with `false` and omitted TE1 LR. It now preserves both for Iris, and the Iris-specific trainer resolves generated TE LR values before creating owned groups. Other Control architectures retain their existing frozen-TE generation behavior. The global TE default remains supplied by `TRAINING_DEFAULTS`.

The frontend keeps the checked TE choice when switching between Full/LoRA/Control, clears it for still-refused ReLoRA, transmits and restores it through existing fields, and displays the dense-decoder memory/disk and local tokenizer/config requirement. Existing effective-TE gating exposes the LR controls. Cancellation and progress use the shared run lifecycle. Static TSX/API review and served-capability frontend tests cover the method switch and outgoing state; owner build/type-check is pending.

Control TE foundation tests no longer monkeypatch public capability/component validators. `iris_3b_control_public_text_training_test.py` adds public request → generated YAML → actual runner constructor → real local Qwen training for Standard/LLLite, TE1/common/base LR precedence, MNT2/GAS2, preview, required completion receipt and external-directory step2-to4 optimizer/EMA/RNG continuation. `iris_3b_control_training_api_lifecycle_test.py` extends isolated SQL-backed public create/start/stop/latest-resume tests with real local Qwen workers; production servers are untouched. Native Control stays trainable and the RGB transformer stays frozen. Existing conditioner identity, completion receipt, pending-gradient and projector validations apply. This public CPU acceptance does not establish official 4B GPU memory/cost, physical CUDA transfer or quality; those remain pending while the owner uses the GPU.

Public Control TE final verification: the broad regression run passed 188 CPU cases and exposed three test defects (two missing `include_components=True` inspection options after successful worker lifecycles, and one stale refusal of the already-supported default compile mode). After correcting them, 15 selected CPU cases passed, including all four Standard/LLLite × TE off/on SQL-backed create/start/stop/latest-resume lifecycles, invalid compile preflight, an added supported compile preflight case, and the final served-capability frontend test (six Node assertions, including frozen transformer display and Control LR availability). The broad passing cases include public YAML/actual runner LR precedence/update/preview/external resume, Full/LoRA TE contracts, Control TE completion receipts/pending gradients/REPA, conditioning identity and existing Control runner paths. Changed Python files compiled and all five changed production modules imported with CUDA uninitialized; child workers also assert that state. The census regenerated and checked at 385 unchanged classifications. Main remains `7d24f293`; owner GPU use was observed at 4,601 MiB/20%, so no GPU test was started. Owner frontend build/type-check and official-weight GPU acceptance remain pending.

### Public ReLoRA wiring and recipe restoration

ReLoRA is public on floating Iris bases, including optional decoder attention/MLP adapters. The CPU foundations for merge/reinit, optimizer pruning, dense effective-weight EMA, complete-bundle publication/rollback, generation preflight, MNT, REPA and mutable fused/offload ownership already existed. Their tests now run without the public-method/component bypass. Existing per-option topology/region/folded restrictions remain enforced; CPU transfer-engine tests do not establish physical CUDA behavior.

Public request → generated YAML → actual runner construction exposed a shared edit-restoration defect: ReLoRA's rank/alpha/dtype were treated as non-LoRA fields, and merge/reset values were looked up under `train` instead of `network.relora`, so nondefault values reverted. The API now retains LoRA fields for both methods, resolves all five ReLoRA fields from their network section and accepts legacy flat training values as fallback. OpenAPI documents the corrected `/params` behavior. The generator uses `TRAINING_DEFAULTS` for touched ReLoRA defaults. No field or default was added.

Native ReLoRA companion publication requires a floating transformer even when only the decoder has active adapters. The Iris constructor now refuses frozen packed transformer bases before any optimizer/training step instead of failing at the first save; ordinary packed merge targets also remain refused. The frontend preserves TE choices for all four public Iris methods and explains merged companion retention, generation base selection and dense EMA cost. Owner build/type-check and official-weight GPU memory/quality remain pending.

`iris_3b_relora_public_training_test.py` verifies public YAML/edit values, actual runner constructor settings, full/magnitude/random reset × TE disabled/enabled, MNT2/GAS2, preview, dense EMA and step6-to8 external-directory model/decoder/optimizer/shadow/RNG/LR/merge continuation. Two packed decoder-only constructor cases verify the early floating-companion refusal. API-root imports and all backend checks run with CUDA uninitialized while the owner is using the GPU.

The direct ReLoRA constructor now enforces the same ordinary-LoRA-only method constraint as YAML preflight before model loading. Five algebra/decomposition cases verify this backstop; per-architecture LoRA-family capabilities stay in the existing architecture-neutral tables.

Public ReLoRA verification: the public request/YAML/actual-runner and shared restoration suite passed 61 CPU cases plus six subtests after fixing ReLoRA network-field and LoRA-rank restoration. The wide suite then passed 199 CPU cases plus six subtests without public gate bypasses, covering artifacts, complete-bundle rollback/recovery/retention, merged-base native/residual continuation, effective-weight EMA, mutable fused/offload ownership, MNT, REPA, pruning, schedule contracts, served frontend capabilities and public Control TE. After the late direct-constructor algebra backstop and SSOT-default edits, 79 targeted CPU cases plus six subtests passed with public runner continuation, packed decoder-only refusal, all five unsupported direct algebra cases, Full/LoRA/Control/TE API contracts, frontend state checks and shared recipe/pruning regressions. Changed Python files compiled and all five production modules imported with CUDA uninitialized. The census regenerated and checked at 385 unchanged classifications. Read-only live API status confirmed an owner training process running (run 176); GPU use was observed at 10,929 MiB/48%, and no GPU allocation was started. Main remains `7d24f293`. Owner frontend build/type-check, physical CUDA and official-weight cost/quality acceptance remain pending.


## Generation quantized GEMM registration — 2026-10-11

Iris now belongs to the shared packed-Linear capability tuple. The existing
image routes accept `quantized_gemm_mode`; the served capability and common
selector now expose it for Iris, and generation records the active operator
before adapter teardown restores its execution flags. Native float weights do
not acquire quantization from this control. Plain INT8 and E4M3 use the shared
switches; E5M2 stays dequantized and ConvRot uses its fixed operator. Both
explicit modes warn when a fixed operator ignores the selection. Packed-base
adapter generation retains its saved dequantized execution contract.

The native component inspection slot does not register Iris for the generic
exporter: its native writer still owns topology and decoder metadata. CPU and
frontend contract results, pre-existing shared-test failures and CUDA limits
are recorded in `../audits/IRIS_3B_GEMM_CPU_AUDIT_2026_10.md`.


## Native generation runtime quantization — 2026-10-11

`unet_quantization` accepts `int8`, `fp8_e4m3fn` and `fp8_e5m2` for Iris.
The CPU native converter packs eligible Transformer Linears in the selected
single format before request adapters and device staging. It uses the same
native conversion as offline Iris artifacts, including shared-core rebinding.
Packed replacements are staged alongside original weights; cancellation,
nonfinite native weights/bias/norm or failed publication retains original
parameter identities, hidden aliases, timestep forward and RNG state.

A successful conversion belongs to the model until original weights are
reloaded. The same format reuses it; None keeps it and reports
`runtime_quantization_persistent`; choosing another runtime format requires
reloading first. ModelSelector sends `force=true` when reloading the current
source. Prepared packed files keep their stored operator and report
`quantization_superseded`, without changing storage or adapter semantics.

The served supported-values table exposes all three values. All four image
panels retain their shared serialization/normalization and show the native
lifetime notice; shared mixed-INT8 and FP8-speed claims are suppressed for Iris.
The common GEMM selector remains a separate execution choice. See
`../audits/IRIS_3B_RUNTIME_QUANTIZATION_CPU_AUDIT_2026_10.md` for image-operation,
U-net/hybrid, artifact, failure, frontend and remaining GPU acceptance scope.


## Qwen3-VL generation runtime FP8 — 2026-10-11

`text_encoder_quantization` accepts `fp8_e4m3fn` and `fp8_e5m2` for
eligible Qwen3-VL decoder Linears. The same staged native converter preserves
floating embeddings and norms. Decoder conversion does not install Iris
DiT timestep handling. Its FP8 operations are pinned to weight-only
dequantization independently of the transformer GEMM selector.

The decoder retains its format until reload. None retains it with a warning;
a different format requires original-weight reload. Prompt-cache identity
includes decoder format; live text adapters bypass the cache as before.
Conversion occurs before adapter installation. All four image panels expose a
capability-driven decoder selector and persistent-format advice.

See `../audits/IRIS_3B_TEXT_RUNTIME_QUANTIZATION_CPU_AUDIT_2026_10.md`
for actual local Qwen conditioning, image operations, LoRA teardown, failure
rollback and remaining official-weight CUDA acceptance. Conversion is atomic
per component; simultaneous DiT and decoder conversion is not a two-component
transaction. A successfully packed decoder remains packed if later DiT
conversion or sampling fails.


## Spectrum generation forecasting — 2026-10-11

Iris exposes the shared output-mode Spectrum parameters through all four image
panels. The native sampler forecasts raw model outputs before CFG. It keeps
separate histories for CFG batch geometry, NAG activation and Heun predictor
versus corrector evaluations. Effective img2img steps determine the schedule;
known inpaint/outpaint pixels are still reconciled at every solver step.

Request-local histories are cleared when an ordinary, text or global LoRA
activation changes. A new history starts real warmup passes; returning to an
older activation never reuses the previous history. Cancellation is checked
on forecast steps and still runs the existing component cleanup.

ControlNet and untracked dynamic conditioning use actual model passes with
`spectrum_guard`. Short effective trajectories report
`spectrum_short_trajectory`; block mode resolves to output with
`spectrum_output_mode`. Spectrum does not implement deep-block forecasting
inside Iris residual or hybrid U-Net structures. FBCache is connected as described below.

See `../audits/IRIS_3B_SPECTRUM_CPU_AUDIT_2026_10.md` for bounded CPU
acceptance and remaining actual-weight quality/performance and owner UI gates.


## First Block Cache generation — 2026-10-11

Iris exposes existing FBCache controls through served capabilities and all four
image panels. Each actual model evaluation computes the first main block's
visual residual. Small relative-L1 changes allow reuse of the full trunk
residual, including text-stream changes. Per-group guards prevent one CFG/NAG
row's change being hidden by other rows. The pixel head runs on every evaluation.

Native trunks use temporary forward hooks and passthroughs for later blocks.
Residual/hybrid trunks short-circuit the rewired main stream after its real
first block, reusing the full-resolution trunk residual including resolution
operators. Pixel-stream rewiring stays live. Hooks, forwards and active frame
attributes are restored on success, cancellation and exceptions.

Request-local histories separate CFG geometry, NAG activity and Heun phases,
and are discarded when adapter activation changes. Warmup restarts for new
histories. The final predictor and final Heun corrector trunk are recomputed.
Zero threshold is an exact no-op. Iris always probes the first main block;
nondefault classic U-Net branch selection reports `fbcache_branch_unused`.

Active Spectrum, ControlNet, mutable block offload, training mode and untracked
dynamic conditioning guard caching with `fbcache_guard`. These cases retain
actual passes. See `../audits/IRIS_3B_FBCACHE_CPU_AUDIT_2026_10.md` for
bounded CPU evidence and pending official-weight GPU quality/performance gates.

## Generation Block Swap (2026-10-11)

Iris generation now uses the shared immutable frozen-module conductor for the
ordered main and pixel blocks. Shared modulation cores and auxiliary rewiring
modules remain resident. The official 24-main/4-pixel graph accepts 0–27 swapped
units; zero is a no-op. Invalid booleans/counts/ring settings and active conductor
replacement are refused before staging. Positive counts require CUDA.

The request owns placement and hook lifetime. Scheduled GPU text encoding
suspends placement, restores CPU masters, then rebuilds it after the encoder
returns to CPU. Exception/cancellation teardown restores masters and removes
hooks before adapter teardown. Frozen generation always uses H2D-only immutable
masters, regardless of the mutable-training `block_swap_h2d_only` preference.
Pinned memory and ring size use the existing shared transport options.

| Surface | Implementation | Acceptance boundary |
|---|---|---|
| Native generation main + pixel swap | Shared frozen conductor | Real conductor CPU transport oracle; physical CUDA pending |
| Residual/hybrid generation | Same execution-unit ownership | CPU output/raw-byte parity across floating, INT8, ConvRot, E4M3, E5M2 |
| Encoder phase suspension | Request-owned release/rebuild | CPU lifecycle verified; scheduled GPU encoder acceptance pending |
| Cancellation/forward/registration failure | Restore masters/remove hooks | CPU next-request parity verified |
| Txt2Img/Img2Img/Inpaint/Outpaint | Capability visibility, loaded maximum, persisted-value clamp | Node helper/TSX static contract; owner build/browser pending |
| Spectrum/FBCache | Spectrum remains available; FBCache guards active conductor | Existing cache regression passes; CUDA combination pending |
| Control branch | Main model is streamed; Control branch placement is unchanged | Combined CUDA peak-memory acceptance pending |

Loaded model info publishes `generation_block_swap_max`; OpenAPI and frontend
ModelInfo agree. Other architectures retain their existing slider bounds.
This does not change mutable training swap restrictions or grant CUDA acceptance
from a CPU oracle. See `docs/audits/IRIS_3B_GENERATION_SWAP_CPU_AUDIT_2026_10.md`.

## Reference style attention foundation (2026-10-11)

`style_attention.py` connects main-stream post-norm/post-RoPE Q/K/V capture and
injection through the existing Iris attention conduit. Iris alternates complete
x/y complex pairs at each frequency; its frequency curve therefore repeats each
scale four times, rather than concatenating separate axis chunks. GQA retains
native Q and KV head counts. Capture excludes text and the pixel head.

Conditional batch ownership is explicit. Styled and unstyled batch slices use
separate attention calls, preserving unstyled attention without adding masked
reference columns. Shared style operators provide Q/K AdaIN, value conditioning,
ordered references and stack/common-concept combination. Zero strength bypasses
capture/injection and uses one unchanged dispatch. Scoped hooks and attributes
restore after exceptions; inference-only ownership prevents training capture.

| Requirement | Current implementation | Evidence / remaining work |
|---|---|---|
| Interwoven x/y frequency scaling | Architecture-specific config method | CPU analytic curve oracle |
| Main Q/K/V capture, GQA | Native main attention scope | Actual native capture, image-only stored geometry |
| Conditional-only injection | Separate batch dispatch | Actual native/residual/hybrid output effect and exact unstyled batch output |
| Multi-reference style operators | Shared stack/common-concept operators | CPU GQA kernel cases, mask and value checks |
| Public image preparation and step executor | Pending | No public style support claim |
| Style generation API and frontend visibility | Pending | Existing Iris style-transfer refusal remains |
| LoRA/Control/NAG/caching/swap combinations, GPU quality/cost | Pending | Ordinary attention/NAG/swap regressions do not accept active style combinations |

Nonzero reference RoPE offsets, separate style guidance and reserved frame RoPE
pairs are explicitly refused by this foundation. Step gating and late release
still require the executor; validating their config does not implement them.
See `docs/audits/IRIS_3B_STYLE_ATTENTION_CPU_AUDIT_2026_10.md`.

## Public RGB reference style generation (2026-10-11)

The public style executor supersedes the foundation's pending sampler/API/UI
boundary. Decoded `style_transfers` take precedence over the legacy single
reference, preserving input order and the first-entry combine mode. References
are resized to the native RGB canvas, with independent deterministic CPU noise
that does not consume the target generator. Every real model evaluation uses
its actual sigma; Heun correctors capture again. The current positive encoding
and active adapters apply to reference and target. Scene Control/NAG apply only
to the target, while style injection selects the positive CFG batch slice.

Per-reference 0–1000 gates use effective denoising-step progress. For
0 < late_release < 1, strengths fade linearly after that fraction to zero at
progress 1; zero disables fade and one stays active through the last step.
The style/character label is retained as metadata; explicit knobs select the
recipe. No automatic character preset is claimed. Main-only post-RoPE capture
uses the architecture's interwoven frequency curve and native GQA.

| Surface | Implementation | Evidence / remaining acceptance |
|---|---|---|
| Native RGB style references | Private deterministic noise, per-evaluation sigma | CPU repeatability and RNG ownership |
| CFG, Euler/Heun/DPM++ | Conditional-only injection; corrector recapture | Actual generated pixel effects and sigma/branch observers |
| Ordered multi-reference | stack/common_concept, Q/K and Value conditioning | CPU generation and attention kernels |
| Step gates / late release / zero style | Gated capture, strength fade, exact zero no-op | CPU independent-strength observer and baseline image equality |
| Txt2Img/Img2Img/Inpaint/Outpaint API | Base64 style extraction, PNG/gallery/hash publication | Actual ASGI routes; hard-mask preservation |
| Native Control composition | Separate style/control entries, target-only scene control | Actual Standard/LLLite RGB/RGBA public requests |
| Packed and rewired models | Native main hooks | CPU raw-byte/repeat-output cases for floating, INT8, ConvRot, E4M3, E5M2 × native/residual/hybrid |
| NAG / LoRA / immutable swap | Shared target NAG, current adapters on both passes, frozen conductor | Bounded CPU actual-composition cases; physical CUDA still pending |
| Spectrum / FBCache | Warn and disable for requests with active-strength style | Warning codes and actual-pass image equivalence |
| Cancellation / exceptions | Per-evaluation stores and scope, request executor cleanup | Mid-capture cancellation and subsequent request parity |
| Frontend | Shared selector, loaded style block bounds, unsupported-value clear actions, temporary image transport in all four panels | Actual Node contract + static TSX review; owner build/browser pending |

`generation_style_block_max` reports the final main block index (official 23).
Native API intake validates style syntax, finite/range values and mixed-mode
refusals, then validates against the loaded model before launching generation.
Invalid images and loaded-model style violations return HTTP422 with
iris_style_invalid; native setting validation uses iris_control_invalid.
No actual ControlNet artifact is loaded for a style-only entry.

Independent style guidance, nonzero reference RoPE offsets, reserved frame RoPE
remain unavailable. Reference Guide is implemented in the update below. API and selector make that boundary
explicit. Extra reference forwards and transient Q/K/V stores add compute and
memory; physical GPU cost/quality, scheduled text-adapter/Control-decoder
combinations and owner UI/build remain open. The CPU audit is
`docs/audits/IRIS_3B_STYLE_GENERATION_CPU_AUDIT_2026_10.md`.


## Public RGB Reference Guide update (2026-10-11)

Reference Guide now blends an ordered native RGB trajectory after each solver
step: `(1-strength)*x + strength*((1-next_sigma)*reference + next_sigma*noise)`.
Noise is private and fixed per reference/seed; references resize with bilinear
RGB conversion. Alpha does not gate Guide injection. Inpaint/outpaint known
pixels are restored after blending. Positive strengths interpolate/extrapolate;
negative strengths extrapolate away from the reference. Accepted strength is
[-2,2], with ordered integer 0–1000 bounds on effective denoising-step progress.
Zero strength creates no reference tensors and preserves baseline execution.
Multiple references compose in input order; this feature has no style-combine
setting and performs no extra transformer forwards.

The preview clean estimate receives the same active references at sigma zero;
masked previews restore known source pixels. DPM++ retains its ordinary solver
history; the guide is a post-step projection, not an alternate flow ODE.
Nonzero configured Guide disables Spectrum/FBCache with warnings, including
requests whose step gates never activate. Cancellation closes request-owned
reference tensors. Style and scene Control remain separate execution paths.

| Surface | Implementation | Evidence / remaining acceptance |
|---|---|---|
| Ordered RGB Guide | Post-solver next-sigma blend, private noise, signed strength | Independent arithmetic oracle, order/window/RNG/strict-value CPU checks |
| Native solvers / CFG / previews | Euler, Heun, DPM++; no extra model passes | CPU actual output, terminal strength-one reference, exact zero no-op |
| Image operations / masks | Guide then restore source; prepared-input reuse | CPU public Txt2Img/Img2Img/Inpaint/Outpaint, hard-mask preservation |
| API transport / gallery | Base64 or direct upload; input reuse for image operations | Actual ASGI publication; missing image and Txt2Img reuse HTTP422 |
| Direct condition uploads | Shared decode on all four image routes; central default | Public RGB/RGBA Standard/LLLite and Guide uploads, OpenAPI/signature contract |
| Saved reused input | Preserve unresolved null image rather than hashing null | Actual reuse requests publish PNG/gallery successfully |
| Packed / U-net generation | Uses ordinary target solver with post-step projection | Floating/INT8/ConvRot/E4M3/E5M2 × native/residual/hybrid CPU storage parity |
| Style / Control / NAG / swap | Separate capture and control entries, target state blend | Actual mixed public requests, NAG forecast guards, CPU frozen conductor |
| Frontend | Common Guide selector, signed slider, source reuse preview | Node/static TSX + all four operation transport review; owner build/browser pending |

A Guide-only entry loads no ControlNet artifact. Modules, layer weights,
preprocessors, separate prompts and style options are refused on native Guide
entries. Input reuse uses the prepared image canvas; its metadata retains
`use_input_image` and a null decoded image placeholder. The shared metadata
sanitizer now handles this placeholder for actual controls as well.
Guide acceptance does not implement reference/vision training flags. Official
GPU memory/quality/performance, scheduled text/Control decoder combinations and
owner frontend build/browser remain pending. See
`docs/audits/IRIS_3B_REFERENCE_GUIDE_CPU_AUDIT_2026_10.md`.


## Native float RGB loop update (2026-10-11)

Txt2Img/Img2Img now accept `loop_decode=none` and return the ordinary opaque
`latent_id` response with a typed clean float RGB cache entry. Iris has no VAE
latent: the ID is only transport compatibility. Img2Img `input_latent_id` reads
Iris RGB directly; same-size hand-offs preserve exact float values. Resizing
uses per-channel PIL float resampling and clamps to [-1,1], without 8-bit image
conversion. Full/cheap both publish RGB images. Inpaint keeps its existing
none/input-ID refusal, and Outpaint keeps image publication.

The shared cache remains process-local and entry-LRU bounded (32 entries), now
also limited to 256 MiB tensor bytes. A single oversized Iris none request is
refused before encoding/model execution; byte pressure evicts oldest entries.
Iris store/load own detached CPU FP32 copies. Missing/foreign/malformed Iris IDs
return HTTP422 `iris_loop_invalid`; legacy VAE paths reject Iris RGB before
creating/staging their img2img pipeline. RGB is a model-independent image-space
input and is not tied to a particular Iris weight or adapter selection. Cache
identity is not authorization and entries are not durable across restart/eviction.

| Surface | Implementation | Evidence / remaining acceptance |
|---|---|---|
| Float RGB hand-off | Typed entry, exact same-size copy, no PNG round-trip | CPU precision/alias/RNG-free transport and strength-zero equality |
| Resize / denoising | Float nearest/bilinear/bicubic/lanczos then native solver | Independent float resize oracle and actual Euler/Heun/DPM++ chains |
| Public loop lifecycle | None → None → full PNG/gallery | Actual ASGI opaque IDs, no intermediate files/rows, final-only publication |
| Invalid inputs / capacity | Foreign/missing/damaged IDs and oversize refused | CPU pre-model mutation checks and byte/count LRU ownership |
| Packed / U-net variants | Same target RGB solver | Floating/INT8/ConvRot/E4M3/E5M2 × native/residual/hybrid CPU parity |
| Style / Control / Guide / NAG / swap | Prepared cached RGB source, shared target paths | Actual public Guide/style/Standard/LLLite RGB/RGBA requests and real CPU frozen conductor |
| Frontend | Native RGB labels, notice, control source mapping, style-input lookahead | Actual Node helper contracts and queue/API static review; owner build/browser pending |

Iris queued native `useLoopImage` conditions map to backend `use_input_image`;
ordinary Control/Guide and static style references can retain float chaining.
Style Transfer that reuses the previous loop image still needs its decoded
reference. Both the main step and preceding loop step retain image publication
for that next-step requirement; intermediate image-resize steps likewise use
shared cheap/skip-gallery behavior. Mask Control retains its explicit alpha/
known-region contract; a cached RGB source does not invent a mask channel.

Acceptance remains bounded to CPU/native API and static/Node frontend evidence.
Official GPU/cache-transfer performance, actual browser loop acceptance,
scheduled decoder/adapters and full-size memory remain pending. Loaded-model
geometry-aware loop handling is implemented in the following update.
See `docs/audits/IRIS_3B_RGB_LOOP_CPU_AUDIT_2026_10.md`.


### Loaded native/U-net loop geometry (2026-10-11)

LoadedModelInfo exposes `generation_dimension_multiples: {width,height}` for
Iris. Native models use their patch stride. Residual/hybrid models additionally
include cumulative down factors through nested regions in both main and pixel
streams, taking an LCM separately per axis. `dit_rewiring_token_stride` retains
its native preview meaning. An anisotropic residual model requiring width16,
height32 accepts exactly that rectangle; forcing both axes to32 is unnecessary.
Hybrid learned boundaries retain their existing isotropic2x restriction.

| Surface | Implementation | Evidence / remaining acceptance |
|---|---|---|
| Loaded geometry | Exact axis divisibility from validated topology | Independent shared preview oracle and real rectangular API generation |
| Public refusal | HTTP422 `iris_geometry_invalid` before encoding/model mutation | Both invalid axes, residual and nested hybrid |
| Loop editor/enqueue | Axis-specific slider steps, linked dimensions, scale conversion and frozen geometry | Actual Node helpers and TSX/static review |
| Queue compounding | Scale prior RGB/image dimensions on the frozen axis grid | Three actual scaled cache steps across native patch4/16 and residual/hybrid |
| Model changes | Refuse changed loaded geometry before queued dispatch | Node guard; matching-grid Iris weight changes remain allowed |

CPU/native API and Node/static evidence are recorded in
`docs/audits/IRIS_3B_LOOP_GEOMETRY_CPU_AUDIT_2026_10.md`. Owner frontend
build/type-check/browser and official-weight GPU acceptance remain pending.
This update does not enable reference/vision training or complete the full task.


Geometry verification: 68 targeted CPU cases passed. The broader run passed506
other cases and exposed44 stale Guidance-test assumptions; the frozen fixture
and public trainable-encoder acceptance were updated without production Guidance
changes. All155 final Guidance/Full-TE/LoRA-TE/GEMM cases passed, including13 actual
Node contracts with zero skips. CUDA remained uninitialized. Training census
classifications remain unchanged across385 options. Official GPU and owner
frontend acceptance remain pending.


### Request-scoped Iris generation compilation (2026-10-11)

`use_torch_compile` is now consumed by Iris generation. It compiles each main
and pixel block's bound forward after attention/adapters/placement are prepared,
without replacing registered modules or the model forward. Sampler, residual/
hybrid stream control, transfer hooks, FBCache wrappers and reference lifetimes
remain in the ordinary Python path. Native and restored topology share the
same installation/cleanup. CUDA graphs are explicitly disabled to preserve
transfer-slot and scheduled-adapter storage ownership; shape handling uses
PyTorch's automatic dynamic mode. Each block/request owns an isolated code object so Dynamo shared-frame limits
do not silently discard late blocks. No cross-request speedup is promised.

Compiler setup failure warns once and uses eager for the request. A Dynamo
forward failure restores Torch CPU/device RNG before one eager retry and disables
compiled execution for the remaining blocks. Other model/input errors and
cancellation propagate. Existing instance forwards and all module/state/parameter
identities are restored on success/failure/cancel; generation API warnings retain
fallback visibility. The default remains central GENERATION_DEFAULTS false.

| Surface | Implementation | Evidence / remaining acceptance |
|---|---|---|
| Main and pixel kernels | Bound block forwards, no registered module replacement | Actual CPU Dynamo/AOT graphs and solver output equality |
| Residual/hybrid and packed models | Existing native dispatch and quantized operators | Real CPU main/pixel graph and state-identity coverage |
| Failure/cancel cleanup | One request fallback, RNG restore, typed error propagation | Injected setup/forward failure and cancellation tests |
| Native source/reference/adapters | Shared RGB sampling and request hooks | Composition verification in the generation compile audit |
| Public API/frontend | Capability enabled, all four image transports, Iris-specific notice | ASGI and actual Node/static review; owner browser/build pending |

Official-weight Inductor/CUDA kernels, physical transfer memory/performance,
quality and owner browser/build/type-check remain pending. CPU AOT graph evidence
is not CUDA Inductor acceptance. See
`docs/audits/IRIS_3B_GENERATION_COMPILE_CPU_AUDIT_2026_10.md` for receipts.
The broader Iris goal remains active.


Final compile receipt:50 CPU cases passed in199.32 seconds, including all31
compile cases,19 GEMM cases and14 actual Node assertions with zero skips.
Official28-block counts across two consecutive requests produce56 independent
code objects and observed Dynamo/FX graphs without increasing global limits;
AOT-eager verifies native/residual/hybrid/packed numerical compositions. The
ordinary generation/failure/cancel regression passed409 cases in72.80 seconds.
Changed backend/test files compiled and real production imports kept CUDA
uninitialized. A partial-graph list.append warning occurs in the composed
reference path; exact output/ownership tests still pass. OpenAPI and385-option
census checks agree. GPU Inductor and owner frontend gates remain open.


### Reference encoder foundation (2026-10-11)

The actual local Qwen image-prefix encoder is implemented separately from the
public native text loader. It preserves native no-reference output and exposes
ordered image conditioning, mixed rows, masked caption/suffix states, dense
Vision gradient connectivity, token/context guards and scoped rope restoration.
The 92-case CPU receipt and limits are in
[the encoder audit](../audits/IRIS_3B_REFERENCE_ENCODER_CPU_AUDIT_2026_10.md).
No public reference/Vision training or generation flag is enabled by this slice.
Complete artifact/optimizer/EMA/resume and operation/frontend wiring remain
required before promoting the corresponding implementation-table rows.


### Vision/reference artifact foundation (2026-10-11)

Dense Vision, dense decoder and the strict versioned image-prefix recipe now
round-trip through the internal single/sharded writer and reference loader.
Joint restoration validates before either component mutates and rolls both back
on failure; re-export cannot silently discard Vision or rebind conditioning.
Actual RGB sampling, next optimizer updates and residual/hybrid topology have
bounded CPU evidence: 135 combined cases passed with CUDA untouched. See
[the artifact audit](../audits/IRIS_3B_REFERENCE_ARTIFACT_CPU_AUDIT_2026_10.md).
Public reference/Vision flags remain refused. The next required work is dataset
and shared-trainer ownership, complete continuation/EMA, public generation and
frontend wiring; the overall user objective remains active.


### Shared training reference update (2026-10-11)

Ordered reference paths now flow through the shared Iris caption/Full/MNT path.
Caption CFG null drops images before IO, owned RGB images close on failure or
cancellation, and decoder-or-Vision gradients keep live conditioning connected.
Reference-capable encoders resolve all requested text cache modes to live and
stage both modules together. Full weight saves retain Vision and decoder. Actual
shared-loop CPU fixtures cover mixed rows, frozen/trained decoders, MNT1/2,
nulls and complete weight export; public constructor selection and complete
continuation are not yet admitted. See
[the shared-reference audit](../audits/IRIS_3B_TRAINING_REFERENCE_CPU_AUDIT_2026_10.md).
Next required work is Full Vision optimizer/resume/receipt ownership and public
loader/runner selection, then corresponding generation/API/frontend wiring.

Final shared-reference receipt:243 CPU cases passed in120.24 seconds; two
Qwen fixture failures reproduced against committed baseline are separately
recorded, not claimed passing. Isolated native Full/LoRA regression passed12
cases in19.53 seconds. Changed files compiled and production imports kept CUDA
uninitialized. The385-option census remains synchronized; public reference
admission, complete continuation and owner frontend/GPU acceptance remain open.


### Dense Full Vision ownership update (2026-10-11)

Reference-capable Full preparation now owns dense Vision separately from decoder
and DiT, including its optimizer/LR group, metric bucket, named EMA/pending
parameters and complete save-capacity budget. Actual tiny-Qwen shared-loop
Vision-only/joint updates, EMA bundles, latest optimizer/RNG continuation,
external pending gradients and preview cleanup have bounded CPU evidence.
At this historical receipt, public admission/selection was substituted in the
test fixture. The later source-loading update below removes loader substitution. See
[the Full Vision audit](../audits/IRIS_3B_FULL_VISION_CPU_AUDIT_2026_10.md).
Next implement public Full constructor/runner selection, reference source/budget
and complete semantic receipt refusals, then preview/generation/API/frontend;
LoRA/ReLoRA/Control and official-weight GPU compositions remain in scope.

Final Full Vision receipt:192 CPU cases passed in145.17 seconds, including real
private latest optimizer-moment/EMA/RNG continuity and native Full/LoRA/ReLoRA/
Control regressions. Changed backend/test files compiled and real imports left
CUDA uninitialized. The385-option census is synchronized:282 CPU partial,5 GPU
partial,3 shared notifications,86 foreign,1 nonapplicable and8 public refusals.
Public admission, complete semantic receipts, image-conditioned preview and
generation/frontend plus physical GPU/owner acceptance remain required.

### Actual reference source selection and budget update (2026-10-11)

Production Iris ops now select an actual local reference source factory for
native/learned-decoder and strict Vision bundles. Full Vision acceptance removes
the loader substitute and retains only public admission substitution. The nullable
positive iris_reference_max_tokens field is wired through centralized defaults,
OpenAPI, strict API validation, four training YAML modes/edit restoration and
frontend types/gated input. Auto inherits an immutable bundle budget or resolves
the centralized native limit within local Qwen context. Public reference/Vision
admission remains refused; external Vision selection, semantic receipts,
reference-conditioned preview/generation and other method Vision ownership are
still required. See [the source loading audit](../audits/IRIS_3B_REFERENCE_LOADING_CPU_AUDIT_2026_10.md).
The current census contains386 defaults, including283 CPU partial entries;
remaining status counts are unchanged. Earlier385-option receipts are historical.

Final source-loading regression receipt:319 CPU cases in117.09 seconds; changed
backend py_compile and real imports passed with CUDA uninitialized. Frontend
static review completed; owner build/type-check/browser acceptance is pending.

### Reference Full semantic continuation update (2026-10-11)

Full reference state now records the validated complete conditioning recipe and
hash, effective reference switch and actual trainable parameter names/shapes.
Missing receipts or semantic/ownership changes are refused before checkpoint
scheduler/RNG/optimizer restoration; native legacy state remains supported.
See [the continuation audit](../audits/IRIS_3B_REFERENCE_RESUME_CPU_AUDIT_2026_10.md).
This closes the conditioning/ownership state gap, while complete dataset/content
and interrupted-window acceptance, public admission, preview/generation,
external Vision and other methods/GPU/UI remain in scope.

Continuation verification:122 combined CPU cases in69.86 seconds, followed by
8 strengthened receipt/runner cases in4.75 seconds. Real imports and compilation
passed with CUDA uninitialized; public/GPU/owner gates remain open.

### Internal reference-conditioned preview update (2026-10-11)

Ordered internal sample reference_image_paths now reach actual Qwen prefix
encoding and the RGB sampler through shared step-zero/scheduled dispatch, with
ordered PNG metadata and recipe hash. Singular reference_image_path stays a
separate diagnostic GT input. CFG/NAG negatives are text-only; image conditions
bypass the text-only cache. Modes/residency/rope state restore after cancellation,
Qwen/sampler failure and success. See [the preview audit](../audits/IRIS_3B_REFERENCE_SAMPLING_CPU_AUDIT_2026_10.md).
Public typed sample prompts, upload ownership/live validation and frontend
controls must still be extended; the public generation mixin supplies no prefix
paths yet. Public admission, other method Vision and GPU/owner gates remain open.

Preview verification:135 combined CPU cases in44.15 seconds, followed by10
final string/Path publication cases in5.07 seconds. Compilation and real imports
passed with CUDA uninitialized. Public upload/API/frontend admission remains open.

### Ordered sample reference transport update (2026-10-11)

OpenAPI/request validators, create/edit YAML/asset ownership and live sample
RPC now preserve nullable ordered reference_image_paths separately from the
diagnostic singular path. Missing ordered temp uploads refuse saving; existing
config remains intact. Actual ASGI/SQLite/upload-to-preview tests substitute
only public admission. Frontend types and live edit preservation are wired;
new UI controls and normal public Full flag admission remain pending. See
[the transport audit](../audits/IRIS_3B_SAMPLE_REFERENCE_TRANSPORT_CPU_AUDIT_2026_10.md).
The old List[Dict[str,str]]/singular-only transport restriction is superseded,
but this does not enable public reference/Vision training by itself.

Transport verification:174 CPU cases in24.95 seconds; compilation and real
imports passed with CUDA uninitialized. Frontend static review completed; owner
build/type-check/browser and ordinary public reference Full admission remain open.

### Public Full reference/Vision update (2026-10-11)

Full-only reference conditioning and optional dense Qwen Vision training now
pass ordinary API admission, generated YAML, runner preflight and actual shared
training. Vision training requires use_reference_images; Vision-only scope is
valid. The Full fixtures no longer replace admission. This supersedes the
historical public-Full refusal notes in the earlier foundation audits.

The UI exposes Vision learning rate, token budget and ordered preview reference
uploads, thumbnails, reorder/remove, and live edits gated by server capability.
Singular diagnostic GT remains separate. Frontend static review and syntax-only
parsing passed; owner build/type-check/browser acceptance remain pending.
See [the public Full audit](../audits/IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md)
for receipts and remaining generation, other-method, content/window and GPU gates.

### Ordinary reference bundle generation loading (2026-10-11)

The public Iris loader now recognizes learned Vision bundles and restores their
strict dense decoder/Vision/processor recipe for ordinary text generation.
Compatible text-encoder overrides retain learned Vision and atomically restore
the original bundle on reset; mismatched processors refuse. Single/sharded
Txt2Img/Img2Img/Inpaint and override ownership have actual tiny-Qwen CPU evidence.
See [the generation-loading audit](../audits/IRIS_3B_REFERENCE_GENERATION_LOADING_CPU_AUDIT_2026_10.md). This supersedes the earlier
ordinary-loader refusal; public ordered image-prefix generation API/UI transport
and official-weight GPU acceptance remain pending.

### Public ordered image-prefix generation (2026-10-11)

Existing ref_images multipart inputs now condition the positive Qwen prefix in
Txt2Img/Img2Img/Inpaint/Outpaint. Native sources are promoted without replacing
learned/runtime-packed decoder parameters; learned Vision bundles retain their
recipe/budget. Negative CFG/NAG is text-only. All three image panels have ordered
uploads, persistence and queue/loop File snapshots; owner UI/build is pending.
See [the public reference generation audit](../audits/IRIS_3B_REFERENCE_GENERATION_API_CPU_AUDIT_2026_10.md) for the 134-case
CPU receipt, temporary promotion RAM cost and remaining composition/GPU gates.
Earlier public image-prefix generation transport refusals are superseded.

### Selective native reference source (2026-10-11)

Native image-prefix generation now constructs the Qwen parent on meta, retains
the existing learned/runtime-packed decoder, and loads source Vision only.
Safetensors avoids language tensor reads and language-only shards. PyTorch zip
uses mmap; old non-zip fallback still reads full source storage. FP16/BF16
nonpersistent rotary buffers match the full loader.120 CPU cases passed;
official source RSS/GPU and owner UI acceptance remain pending. See
[the selective-source audit](../audits/IRIS_3B_SELECTIVE_REFERENCE_SOURCE_CPU_AUDIT_2026_10.md). Earlier duplicate-decoder promotion
cost notes are superseded for Safetensors sources.

### Ordered-reference generation compositions (2026-10-11)

Actual tiny Qwen/DeepStack CPU tests now cover learned Vision bundles with ordered
prefixes, dense-decoder Standard/LLLite Control, style and RGB Reference Guide for
Euler/Heun/DPM++ 2M, including cancellation and denoiser failure restoration. All
six mixed transformer/text adapter families also have an independent image-prefix
embedding oracle, scheduled re-encoding and post-activation cancellation evidence.
See [the composition audit](../audits/IRIS_3B_REFERENCE_COMPOSITION_CPU_AUDIT_2026_10.md)
for the bounded implementation table. Official-weight GPU, other operations,
packed-decoder Control companions, Control-plus-adapter, U-net and acceleration
compositions remain pending. This is additional generation evidence; the training
option census counts and public reference-LoRA refusal are unchanged.

The official code LICENSE and weight model card were reconfirmed as Apache-2.0 on
2026-10-11; see the same audit for primary links.

### Runtime-packed Control decoder companions (2026-10-11)

A dense Control decoder companion previously could not restore into an already
FP8-packed text decoder. Packed requests now construct and quantize a private
companion before publication, retaining the original decoder and borrowed Vision.
Normal exit, cancellation and exceptions restore original object/bytes/identity.
Native text-only and ordered-prefix Txt2Img with style/Reference Guide, both
Control kinds and FP8 formats have bounded CPU evidence. FP16/BF16 text compute
and prepublication failures are also covered. See [the packed Control audit](../audits/IRIS_3B_PACKED_CONTROL_DECODER_CPU_AUDIT_2026_10.md)
for the implementation table and temporary dense RAM/GPU/other-operation gates.
Existing API defaults and frontend quantization controls are unchanged.

### Image-prefix LoRA artifact foundation (2026-10-11)

Reference-enabled adapter exports now record a strict image-prefix recipe,
frozen eval Vision identity and precision. Resume and generation check that
contract before restoring/installing branches. Six adapter families across
transformer-only/text-only/mixed updates have actual tiny-Qwen CPU export,
sampling-oracle and next-optimizer-step evidence. See [the artifact audit](../audits/IRIS_3B_REFERENCE_ADAPTER_ARTIFACT_CPU_AUDIT_2026_10.md)
for the bounded implementation table. Public reference-image LoRA API/UI admission,
shared latest/semantic continuation and native custom-budget negotiation remain
pending; the existing public guard and census counts are unchanged. Frozen Vision
is required; dense Vision updates still use Full training.

### Reference-adapter generation budget negotiation (2026-10-11)

Image-prefix generation now selects the saved common adapter recipe/budget from
headers. Native Vision budget views borrow existing decoder/Vision, reset to the
central automatic budget without adapters, and survive compatible TE overrides.
Learned bundle budgets remain immutable. The actual image-prefix mode controls
whether full Vision identity or only native caption compatibility is required.
Actual mixed LoRA artifacts have four-operation multipart CPU evidence with native
and learned-bundle sources, including refusal/no-gallery boundaries. See [the
budget audit](../audits/IRIS_3B_REFERENCE_ADAPTER_BUDGET_CPU_AUDIT_2026_10.md)
for the implementation table and remaining GPU/composition/public-training gates.
Public reference LoRA admission, shared sample/latest/semantic continuation and
frontend enablement are still pending; defaults/census counts are unchanged.


### Public frozen-Vision reference LoRA (2026-10-11)

Public API/YAML/runner and frontend now admit reference-conditioned LoRA with
transformer-only, decoder-only or mixed updates. Dense Vision remains frozen;
its updates require Full. Ordered create/edit/live preview inputs are run-owned
and consumed by real shared previews. Six adapter pairs have actual shared
MNT2/GAS2, CFG dropout, branch updates, sample train/checkpoint-mode restoration,
EMA/moments/RNG and latest continuation CPU evidence. LoRA semantic receipts
include strict frozen Vision identity and selected trainable layout, checked
before optimizer/RNG restoration. Existing Full receipt schema is preserved.
See [the implementation table](../audits/IRIS_3B_PUBLIC_REFERENCE_LORA_CPU_AUDIT_2026_10.md).
This supersedes earlier public LoRA refusal/pending notes. Census counts remain
unchanged; official GPU, owner UI/build/type-check, real process lifecycle and
reference ReLoRA/Control acceptance remain pending.


### Public reference ReLoRA and complete conditioner bases (2026-10-11)

ReLoRA now admits frozen-Vision reference conditioning through public API/YAML,
runner, ordered shared previews and frontend controls. Merged-base and EMA-base
companions preserve decoder/Vision/processor recipes, including transformer-only
runs; initial storage estimates count those dense components. Reference loaders
restore decoder merged-base identity. Semantic continuation records the ReLoRA
method, adapter Vision contract and selected ownership before state restoration.
See [the implementation table](../audits/IRIS_3B_PUBLIC_REFERENCE_RELORA_CPU_AUDIT_2026_10.md).
Earlier reference-ReLoRA refusal notes are superseded. Dense Vision remains
Full-only; reference Control, real process/GPU and owner frontend gates remain
pending. Complete conditioner bases increase save disk/I/O cost; census counts
are unchanged.


### Public reference Control (2026-10-11)

Iris Standard/LLLite Control now admits frozen-Vision image prefixes through
public API/YAML, ordered shared previews and frontend controls. Dense decoder
training is optional; the RGB transformer and Vision remain frozen. Control
headers record the reference recipe and frozen Vision identity. Retain matching
original Qwen source or a learned reference bundle: Control does not bundle Vision.
Reference runs require schema-v4 complete continuation receipts even with a
frozen decoder. LoRA and Control selections share one compatible prefix budget,
and generation checks Vision before installing a private decoder.
See [the implementation table](../audits/IRIS_3B_PUBLIC_REFERENCE_CONTROL_CPU_AUDIT_2026_10.md).
Earlier reference-Control refusal/pending notes are superseded. Official-weight
GPU, real subprocess/live TCP, owner UI/build/type-check, external Vision
paths/routing and complete content/window receipts remain pending. Existing
386-option status counts are unchanged; this is bounded CPU acceptance.


### Reference Control real runner (2026-10-11)

The Control main runner now forwards reference/Vision settings to trainer.train.
Previously it reset dataset reference conditioning to false while reference
previews still rendered, producing incomplete continuation declarations. See
[the real-worker audit](../audits/IRIS_3B_REFERENCE_CONTROL_WORKER_CPU_AUDIT_2026_10.md)
for actual manager/subprocess/DB acceptance and precise remaining gates. Other
reference methods' worker lifecycles and live TCP remain pending. Source review
also found Control worker parameter-tracking/priority forwarding still missing.


### Iris Control priority and parameter tracking (2026-10-11)

Control runner now forwards priority/tracking options. The tracker measures the
trained branch and selected decoder, with dedicated Control update/drift metrics;
frozen RGB/Vision are excluded. Public stop before the current batch's first MNT
step no longer skips that batch on restart. See [the implementation table](../audits/IRIS_3B_CONTROL_PRIORITY_TRACKING_CPU_AUDIT_2026_10.md).
This supersedes the Control forwarding-gap note. Priority's central None default
adds its evaluation to the census (387 rows); broader epoch/crop priority
accounting, GPU, uninterrupted equivalence and owner frontend gates remain.


### Priority bucket/crop epoch plans (2026-10-11)

Iris priority now retains assigned canvases and complete crop/reference metadata
for prefix and normal tail. Crop per-epoch counts include repetitions and bucket
rounding before scheduler/DB/save setup; saved-epoch count selection preserves
mid-epoch continuation. A shared loop fix keeps configured batch size intact
after small tails. Full/LoRA and variable-count batch2 CPU receipts are in
[the implementation table](../audits/IRIS_3B_PRIORITY_CROP_BUCKET_CPU_AUDIT_2026_10.md).
Resolution curriculum priority, other methods' crop/epoch workers, GPU and
owner frontend gates remain pending. This supersedes the ordinary bucket/crop
priority accounting gap, not the broader composition gates.


### Priority resolution curriculum plans (2026-10-11)

Iris priority now counts repeated buckets in warmup and normal resolution phases,
rounds warmup against its repeated MNT plan, and initializes accurate epoch/step
targets. Path-seeded selection matches phase re-bucketing and saved-epoch counts
avoid false structure-change resumes. Native Full/LoRA max/random and checkpoint
suffix receipts are in [the implementation table](../audits/IRIS_3B_PRIORITY_CURRICULUM_CPU_AUDIT_2026_10.md).
This supersedes that fixed-dataset accounting gap. Control/ReLoRA workers,
reference/Vision/hybrid, changed recipes, GPU and owner frontend gates remain.


### Control priority crop/curriculum and constructor continuation (2026-10-11)

Iris Control now inherits a constructor checkpoint request into train() unless
the call explicitly overrides it, matching Full/LoRA continuation behavior.
Standard/LLLite priority crop/bucket and max/random curriculum run real RGB
condition oracles, frozen-base checks and Control weight continuation comparisons.
See [the implementation table](../audits/IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_CPU_AUDIT_2026_10.md).
This supersedes the native in-process Control transform acceptance gap; real
workers, decoder/reference/Vision combinations, ReLoRA, GPU and owner UI remain.

### ReLoRA priority crop/curriculum continuation (2026-10-11)

Native ReLoRA step-unit merging now has 12 CPU continuation cases for priority
crop/bucket and resolution curriculum. Exact RGB suffixes, phase/merge counts,
merged base and adapter states match continuous training. ReLoRA frontend
fallbacks now read startup API defaults. See
[receipt](../audits/IRIS_3B_PRIORITY_RELORA_CPU_AUDIT_2026_10.md) for scope and remaining worker/GPU/UI gates.

### Control priority transforms through the public worker (2026-10-11)

Standard/LLLite crop and resolution curriculum each pass public manager/runner
stop/latest continuation with priority repeat2 and MNT2/GAS2. Four cases verify
actual condition RGB, crop windows, phase canvases, frozen base and persistent
metrics through12 worker launches. See [receipt](../audits/IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_WORKER_CPU_AUDIT_2026_10.md).
Live WebSocket, official-weight GPU and broader compositions remain separate.

### Reference gradient-routing assessment (2026-10-11)

Four actual Qwen/Iris CPU prototype cases establish decoder/Vision gradient
separation under ordinary and checkpointed mixed reference batches. Public
routing remains refused pending lifecycle integration; output detach is not a
valid implementation because it drops Vision gradients. See
[assessment](../audits/IRIS_3B_GRADIENT_ROUTING_FEASIBILITY_2026_10.md). Earlier reference/Vision refusal descriptions
are historical; public reference conditioning and Full dense Vision are shipped.

### Public reference gradient routing (2026-10-12)

Full/LoRA/ReLoRA/native Control now accept gradient_routing_ve with references.
Production batch-wide decoder freezing retains Vision/RGB/Control gradients;
plain/CFG-null batches retain decoder learning. Semantic receipt v2 records the
policy, treating legacy v1 as false. Frontend checkbox/submission and API defaults
are wired. See [CPU acceptance](../audits/IRIS_3B_GRADIENT_ROUTING_TRAINING_CPU_AUDIT_2026_10.md) for the tested scope,
checkpoint recomputation memory constraint and remaining worker/GPU/UI gates.

### Native Control reference-routing worker acceptance (2026-10-12)

Standard/LLLite reference routing now has public API/DB/process-manager evidence:
six real workers preserve exact decoder weights at priority steps2/4, then update
the decoder on ordinary data at step6. Persisted TE metrics are0,0,positive;
latest checkpoints retain semantic receipt v2/routing=true. Two routing cases
pass in82.40s; two routing-disabled reference regressions pass in81.46s.
See [worker receipt](../audits/IRIS_3B_GRADIENT_ROUTING_CONTROL_WORKER_CPU_AUDIT_2026_10.md).
Full/LoRA/ReLoRA routing workers, live WebSocket, official GPU and owner UI
acceptance remain pending; this does not establish worker numerical continuation parity.

### Public routing worker completion and ReLoRA entry fix (2026-10-12)

Full/LoRA/ReLoRA and Standard/LLLite Control now have bounded actual worker
routing receipts: priority decoder freeze, normal-data recovery, SQL TE metrics,
public stop/latest continuation, ordered previews and v2 policy persistence.
ReLoRA's worker passed uninitialized priority_training/concept_batch_order;
the runner now reads both from YAML/central defaults and preserves legacy paths.
Four matrix cases pass before that branch-local fix; corrected ReLoRA passes1
with a merge at6. Routing-disabled worker regressions pass2; related shared
regressions pass21. See [all-worker receipt](../audits/IRIS_3B_GRADIENT_ROUTING_ALL_WORKER_CPU_AUDIT_2026_10.md)
for failed-run history and exact scope. Live TCP/WebSocket, dense Vision workers,
worker numerical parity, official GPU and owner UI remain separate gates.

### Separate compatible Qwen Vision training source (2026-10-12)

Public Full/LoRA/ReLoRA/native Control accept vision_encoder_path with references.
Only Vision weights come from the compatible local Qwen3-VL directory; decoder,
tokenizer and conditioning recipe are retained. Shared training/save/latest,
Full learned-Vision reload, frozen-weight resume guards and request/YAML/edit
have bounded CPU receipts. Frontend source input/defaults/submission is wired.
See [source receipt](../audits/IRIS_3B_TRAINING_VISION_SOURCE_CPU_AUDIT_2026_10.md).
Public generation now accepts the same Vision directory per request and restores
the loaded source on success, failure or cancellation. Adapter identity is checked.
See [generation source receipt](../audits/IRIS_3B_GENERATION_VISION_SOURCE_CPU_AUDIT_2026_10.md).
Real frozen-Vision source workers now pass Full/LoRA/ReLoRA/Standard/LLLite
public stop/latest acceptance (5 CPU cases, 15 worker launches). See
[worker source receipt](../audits/IRIS_3B_TRAINING_VISION_SOURCE_WORKER_CPU_AUDIT_2026_10.md).
Mixed Full dense Vision now passes public worker stop/latest, learned-Vision
restoration/generation and ve parameter tracking after fixing source reset on
resume. See [dense worker receipt](../audits/IRIS_3B_DENSE_VISION_RESUME_WORKER_CPU_AUDIT_2026_10.md).
Broader worker scopes, official GPU/compositions and owner UI remain pending.


### Vision-only public Full worker (2026-10-12)

Explicit frozen denoiser/decoder/bridge with dense Vision now passes public
create/stop/latest worker acceptance after fixing the adapter-only admission
rule. Ordered references in every update retain a Vision gradient path; native
RGB/decoder remain frozen. Vision metrics, complete bundles and learned-Vision
generation are CPU verified. OpenAPI example and UI guidance agree. See
[Vision-only worker receipt](../audits/IRIS_3B_VISION_ONLY_PUBLIC_WORKER_CPU_AUDIT_2026_10.md).
Broader combinations, official-weight GPU and owner UI remain pending.


### Vision source changes on resume (2026-10-12)

Full reference resume preserves all checkpoint Vision tensors, frozen or learned;
the separate source is an initializer with compatibility validation. Frozen
LoRA/ReLoRA/Standard/LLLite Control resume refuses changed Vision weight identity.
Real CPU workers verify checkpoint preservation or refusal without advancing
metrics/artifacts, plus manager/coordinator cleanup. API detail/status preserve
the diagnostic; TrainingList/TrainingMonitor expose failed-run reasons and a new
start clears the previous error. See [source-change worker receipt](../audits/IRIS_3B_VISION_SOURCE_CHANGE_WORKER_CPU_AUDIT_2026_10.md).
Official code, Iris weights and Qwen3-VL-4B-Instruct cards were reconfirmed as
Apache-2.0. Broader GPU/compositions, source restore-and-retry and owner UI remain
pending.


### Frozen Vision recovery worker acceptance (2026-10-12)

LoRA/ReLoRA/Standard/LLLite now have a real-worker recovery receipt: restore the
original source after the identity refusal, start the same run without editing,
stop at4 and resume latest to6. Error detail/status clear, original artifacts
remain intact and loss steps stay contiguous. Four CPU cases pass (16 worker
launches). See [recovery receipt](../audits/IRIS_3B_VISION_SOURCE_RECOVERY_WORKER_CPU_AUDIT_2026_10.md).
This closes the earlier source restore-and-retry CPU gap for these fixtures;
official GPU, broader combinations and owner UI/build remain pending.


### BF16 reference Full CPU acceptance (2026-10-12)

Six actual trainer cases cover Vision-only, Vision+decoder and mixed DiT/decoder/
Vision scopes, with BF16 weights/training/export and autocast off/on. Exact CPU
checkpoint/optimizer/EMA/RNG continuation and learned-reference generation pass.
See [BF16 receipt](../audits/IRIS_3B_BF16_REFERENCE_CPU_AUDIT_2026_10.md).
Owner run176 was active; official CUDA, public BF16 workers, broader compositions
and owner UI/build remain pending.


### Saved summary Full base → additive LoRA (2026-10-12)

The earlier refusal is superseded: Full summary weights stay frozen and LoRA
trains a separate zero-output summary payload. Generation and resume validate
the recorded summary-base identity. Six adapter families, native/residual/hybrid
partition continuation and a genuinely trained native Full-to-LoRA lifecycle
pass CPU checks; OpenAPI/API and UI guidance agree. See
[additive-base receipt](../audits/IRIS_3B_GLOBAL_ADDITIVE_BASE_CPU_AUDIT_2026_10.md).
Official GPU, public workers, packed conversion/reference combinations and owner
UI/build remain pending.


### Packed saved summary bases (2026-10-12)

A 26-case CPU matrix accepts INT8/ConvRot/FP8 E4M3/E5M2 original summaries with
separate floating additive payloads. Direct LoRA/LoHa/LoKr and native/residual/
hybrid shared LoRA continuation, plus native training-time FP8 companions, pass.
The summary output layer is genuinely packed; frozen bytes and matching converted
base identity are verified. See [packed summary receipt](../audits/IRIS_3B_GLOBAL_PACKED_BASE_CPU_AUDIT_2026_10.md).
Official GPU, BF16 packed compute, public workers, reference/swap compositions and
owner UI/build remain pending; earlier packed-composition CPU pending notes are
superseded only for this matrix.


## Region REPA follow-up (2026-10-12)

One whole-image teacher target is reused across core-only student alignments;
area weighting excludes duplicate halo supervision. Residual/hybrid taps restore
the complete local image grid. Auxiliary RGB derivative replay and projector
alignment share one backward call with the existing scaler/MNT/GAS contract.
Projector groups, sidecars and optimizer restoration use the shared subsystem.
Region timing sums projector event pairs into the existing metric. See the
[CPU receipt](../audits/IRIS_3B_PARTITION_REPA_CPU_AUDIT_2026_10.md) for gradient,
actual lifecycle and public-contract scopes. This supersedes earlier region
REPA refusal notes. Region Block Swap/fused backward, broader reference/global/
routing/outpaint compositions, official GPU and owner frontend remain pending.


## Current main U-Net merge (2026-10-12)

Main `7d24f293` is integrated with retained Iris-specific multigrid, RGB source,
CPU offload and artifact contracts. Declared full-rank fusion composes with
region REPA and Full/LoRA/Standard/LLLite projector restoration. Measured Anima
candidates remain architecture-specific; Iris keeps native trunk/PiT geometry.
See [merge CPU receipt](../audits/IRIS_3B_MAIN_UNET_MERGE_CPU_AUDIT_2026_10.md).
This supersedes the previous pending merge note for that fixed main revision.
Official GPU, broader compositions and owner frontend acceptance remain open.


## Region Block Swap with conventional accumulation (2026-10-12)

Native/residual region Full/LoRA and Standard/LLLite now accumulate streamed
parameter gradients on CPU before the conventional optimizer update. This
preserves fixed weights across regions and MNT/GAS, including token-threshold
full-frame fallback. The [CPU receipt](../audits/IRIS_3B_PARTITION_BLOCK_SWAP_CPU_AUDIT_2026_10.md)
supersedes earlier region Block Swap refusals for this scope and corrects the
former frozen Full body in the independent REPA oracle. CUDA/checkpoint/mutable
transfer gates remain. Extra host buffers/blocking copies are required; tested
optimizer AdamW, groups0. Hybrid/fused, physical CUDA and broader compositions
remain pending or refused as stated in the receipt. Public Control config now
forwards memory settings, and frozen U-Net Control honors checkpoint replay.


## Folded native regions with Block Swap (2026-10-12)

Native Full/LoRA and Standard/LLLite region training now permits Folded BlockSkip
with host-accumulated Block Swap. Weights remain fixed through the no-grad full
pass and middle replay until the conventional optimizer boundary. The
[CPU receipt](../audits/IRIS_3B_PARTITION_FOLDED_BLOCK_SWAP_CPU_AUDIT_2026_10.md)
records gradient/RNG/auxiliary ownership, actual MNT/GAS and threshold fallback,
summary/REPA continuation and public setting restoration. It supersedes older
native region folded-swap refusals only for this scope. Other architectures,
non-region folding, residual/hybrid folding and fused updates remain refused.
GPU/performance/quality, extended packed/reference compositions and owner UI
remain open. Frontend folded help no longer incorrectly disables region training.

## Shared sparse inference follow-up (2026-10-23)

Iris joint sites declare their actual text prefix into the
[shared sparse policy](SHARED_SPARSE_ATTENTION.md); Sol's existing numerical
operator is reused. Text-only self/decoder, style, masks, GQA and query slices
stay exact. Residual/hybrid topology inherits only explicitly eligible sites.
CPU integration is covered; the linked MOSS profiling audit is not official
Iris sparse image-quality or GPU acceptance. No Iris training contract changes.
