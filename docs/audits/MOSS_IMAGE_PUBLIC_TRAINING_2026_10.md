# MOSS public training and U-Net acceptance — 2026-10-17

This is bounded integration acceptance, not full feature parity. Main's committed
`a9f88584`, `be977663` and `823d2104` were merged into the isolated worktree by
`38acb2ee`. The main checkout and owner backend/frontend were not modified or
restarted. No original floating DiT/TE source checkpoint was retained.

## Public contract

LoRA, Full and native paired Control are public through the versioned training API. FP32
ReLoRA is conditionally public. The same MOSS contract runs during request
validation, config generation, YAML runner preflight, component loading and
shared `train()` entry. HTTP POST, GET params and PUT use actual FastAPI ASGI
routes and temporary SQLite training/dataset databases; no training subprocess
or server is started by those HTTP tests. Invalid options create no run row or
output directory. The standalone GPU job drives the production trainer directly.

`moss_image_max_sequence_length` is schema-owned in `param_defaults.py`, bounded
1–4096, persisted into YAML and edit/preset state, and read by captions, null
encoding and previews. DiT and native caption bridge ownership/LR are separate;
Qwen encoder training is refused. Packed Full requires the existing explicit
materialization opt-in before loading. Native VAE stays FP32. Ordinary LoRA
exports master factor precision; Full honors output dtype except native rotary
and preservation constants. Full files retain strict configs and TE/VAE locator
sidecars. Native and paired-swap Full artifacts can embed the codec as described in the latest acceptance sections below; text encoders remain external.

The [generated census](../reference/validation/moss_training_options_2026-10.md) covers404 top-level
SSOT keys and444 rows including nested default values. JSON also lists candidate
consumer source locations. AST string occurrence is explicitly not execution
proof. Dynamic mapping members and dataset DB-only caption/augmentation controls
are separate surfaces; Danbooru dataset controls are shared, not foreign model
controls. `qwen_guidance_loss_*` are shared legacy aliases, not discarded as
Qwen-only fields. Shared optimizer/LR/EMA/crop/activation controls remain marked
unexhausted rather than claiming every combination has GPU acceptance.

## U-Net and artifact ownership

MOSS delegates joint stream transport to the same residual executor and gated
teacher preservation brought from main. Native order is image then true-length
text; transport uses text as a prefix and restores image-first order around each
native block. Coarse image RoPE is reconstructed at its declared integer grid;
text coordinates remain unchanged. Padding never enters the joint attention.
The default42-block preset pools the image grid2x2 across blocks10 through31.
The backbone hidden width stays3072. Topology dimensions must divide the packed
latent grid; preview dimensions align upward and generation refuses invalid grids.

Zero gates preserve initial native outputs exactly in the tested FP32/BF16 tiny
fixtures, with checkpointing both off/on. Gate gradients are finite/nonzero.
Full and LoRA exports reload trained predictions; ordinary LoRA carries gates as
an architecture-owned structural payload through the existing shared full-module
payload class. Retirement flags are validated metadata. Strength1, no step/block
modulation, one structural owner and consistent topology are required. Failure,
cancellation and unload restore prior modules/topology. The exception for this
MOSS payload leaves other architectures' full-only preservation rules intact.
Native topology identity and parameter counts are available to the existing editor.
Anima parent-token lift and learned hybrid modules remain explicitly unsupported.

## ReLoRA boundary

The existing trainer performs merge, reinitialization, optimizer reset and LR
restart. MOSS retains merged low-rank factors on CPU and concatenates every cycle
with the active factors at export, absorbing each scale into the up factor. Thus
inference targets the original floating base and does not lose previous merges.
Export rank is `(completed_cycles+1)*training_rank`; storage/host memory grow
accordingly. Two manual cycles and a real two-update image-dataset loop verify
reload predictions within FP32 absolute/relative3e-6. Incomplete merges refuse
further checkpoint export.

Accepted recipe: native floating FP32 base, FP32 LoRA, mixed precision off,
GAS1, native topology. Packed ConvRot bases are refused before loading; use a
floating trained Full artifact when ReLoRA is needed. Post-merge continuation now
requires a `.moss-resume` safetensors companion alongside the cumulative adapter
and ordinary optimizer/state files. It retains exact merged FP32 target weights
and unscaled live rank-r factors; inference still loads only the cumulative adapter.
The original native base digest, adapter SHA256, owned targets, rank/alpha, merge
count and merge/reset/restart recipe must match. Missing, mismatched or malformed
companions and state disagreements refuse continuation. Old inference-only
exports remain usable for generation; they cannot resume after a merge.

Saving exact targets avoids replay differences from matmul device/rounding. Each
companion can approach the owned dense DiT size in disk space and temporary host
memory, in addition to cumulative factors and optimizer state. Retention deletes
it with its weight entry, and checkpoint discovery never selects it as a LoRA.
CPU/CUDA dataset continuation saves at step3 after the step2 merge and one live update, resumes through
a further merge and live update, and compares weights, nonempty optimizer moments
and LR within1e-6. A nonunit alpha/rank ratio is exercised.

## GPU evidence

NVIDIA RTX6000 Ada, torch2.10.0+cu130. Owner generation/training were idle before
and after each standalone probe. Parallel spot activity is possible; times are
not isolated performance benchmarks.

| Probe | Result | Time / memory |
|---|---|---|
| Official packed SFT,512px real image dataset, rank4 FP32 LoRA/BF16 activation, native U-Net, guidance weight0.5 | Two AdamW updates; three256px/two-step previews;128 checkpoint calls; gate becomes−0.0001862755; frozen DiT SHA unchanged |104.672s including encodes, updates, checkpoints and previews, excluding constructor/hash scans; allocated10,012,032,000B (9.32GiB), reserved11,517,558,784B (10.73GiB) |
| Reload that SFT adapter on the original packed base,1024px/50 native steps, CFG3, seed14 | All50 steps; saved finite RGB; native topology and structural modules restored after unload |289.5s generation,8.016s load; allocated9,922,159,104B, reserved11,565,793,280B |
| Actual tiny MOSS/Qwen/Flux2 FP32 CUDA LoRA/Full continuation | Seven cases: six mid-epoch ordinary/MNT2/GAS4/epoch-boundary continuations plus native ReLoRA dataset merge/export;28 CUDA runtime captures; exact continuation traces, weights/moments within1e-6 and cumulative artifact reload within3e-6 |7.75s; allocated26,715,136B, reserved31,457,280B |

Receipts: official trainer（非公開証跡）,
adapter generation（非公開証跡）,
tiny CUDA continuation（非公開証跡）.
The1024px image was visually inspected: sleeping fox in snow under warm light,
with no blank output or visible tiling discontinuity. Two training updates do not
establish quality improvement or convergence. Official Full/ReLoRA GPU acceptance
and BF16 CUDA continuation remain pending. Optimizer scalar counters may reside
on different devices after restoration; numerical comparison normalizes device
without relaxing precision tolerances.

The prior official Base probe recorded the checkpointing flag, but its frozen
root remained in eval mode and did not enter the native checkpoint branch. This
pass puts the LoRA root in train mode and counts actual checkpoint invocations.
Do not compare those memory measurements as if only the architecture changed.

## Control feasibility and remaining options

Control is public through the existing `controlnet` training method and generation
`controlnets` transport. `controlnet_type=lllite` selects the native
`moss-image-control-v1` artifact; this does not make SD ControlNet/LLLite weights
compatible. MOSS has42 joint image/text blocks and no SD down/mid feature contract.

A shared condition encoder and zero-initialized residual per joint block modify
only image-token slices. Features are resized in two spatial dimensions. Native
16px grids are accepted; if an input edge is16px, the condition encoder receives
a 2x spatial upsample before its stride32 convolutions. Encoder/branch math and
master parameters remain FP32 under autocast; residuals return to the DiT
activation dtype. Conditions are explicit forward arguments, so cancellation and
checkpoint replay do not depend on persistent patches or mutable condition hooks.

Training consumes each item's first `reference_images` entry as prepared RGB.
Target and condition must describe the same full frame. Resize bucketing, crop
augmentation off and `swap_onthefly`/`onthefly_gpu` latent encoding keep the pixel
geometry aligned. Disk latent caches have a different crop policy and are refused,
including direct `train()` overrides. Automated preprocessors and four-channel
outpaint were refused at this milestone; subsequent [CPU preprocessing](MOSS_IMAGE_CONTROL_PREPROCESSING_2026_10.md)
and [outpaint training/canvas](MOSS_IMAGE_OUTPAINT_CONTROL_TRAINING_2026_10.md) ports now implement those paths. At the native-Control milestone, Control with U-Net grids installed by a base or LoRA was refused, including
inherited artifact headers.
Masked-source image editing already works independently.

Only the Control module is optimized; the packed/floating DiT, text encoder and
VAE stay frozen. Flow/reconstruction, CFG-null and guidance loss share the native
MOSS objective. Atomic native saves bind the model configuration; training resume
also binds the frozen-base digest, rank/channels and step metadata. Intentional
pretrained Control initialization may transfer between native bases with matching
geometry; exact continuation requires the same base. CPU/CUDA dataset tests cover
ordinary and MNT2/GAS4 mid-window continuation, optimizer moments, LR, preview
RNG/modes and cancellation. Scheduled previews produce actual saved images.

Generation loads native artifacts independently, validates images/configs before
residency changes and supports multiple Control modules, relative denoising step
ranges0..1000 and finite nonnegative `MMB00`..`MMB41` block strengths. Each residual
reads the same input image tokens before additive composition. Native Euler CFG
and SLG forwards use the same controls. Separate Control prompts and reference-guide
entries are refused. Actual metadata records format, resolved artifact path/SHA256,
strength, range and block weights. No Control module is patched onto the model.

Discovery recognizes the native format without loading tensors, and returns native
MMB names. The frontend exposes those names and rejects stale asynchronous layer
responses after model changes. Control item defaults now come from
`CONTROLNET_ITEM_DEFAULTS` via `/schema/generation-defaults.controlnet_item`, including
the decoded default end value1000. This retains the existing request defaults.

At the original public-training milestone, REPA, crop-decode/regularization/debug
losses, spatial partitioning, block swap, non-native attention, learned hybrid
modules, VAE swap, additional adapter
algebras and advanced sample CFG/NAG remain refused or listed pending. Concept
ordering remains staged. Explicit enabled unsupported settings fail rather than
silently claiming feature parity. Fixed/inactive subordinate settings can remain
in serialized configs for existing preset compatibility.

## Follow-up CUDA acceptance

The post-merge probe now passes15 cases: six ordinary LoRA/Full continuation
cases, native ReLoRA merge/export, one post-merge continuation and seven rejection
cases. It captures45 CUDA runtime states and uses27,512,832B peak allocation /
31,457,280B reservation in12.657s. The final optimizer contains live moments,
so equality is checked after a real update rather than only an empty merge reset.
Receipt: post-merge continuation（非公開証跡）.

Native Control passes5 CUDA cases, including packed ConvRot frozen-base input
gradients and checkpointing. Peak allocation28,333,056B / reservation29,360,128B,
9.812s. Receipt: native Control foundation（非公開証跡）.
Both probes use tiny actual native model instances on RTX6000 Ada, not official
weights; both observe owner generation/training idle before and after. Failed
probe setup attempts were corrected before these final receipts: model buffers
must move explicitly to CUDA, while package conversion/readback remains on CPU.
This does not change the separate pending official-weight Control/ReLoRA gates.

Caption-bridge-only LoRA now enters the shared injection dispatcher. A real
single-image update verifies only bridge parameters change; previously the
MOSS contract accepted the request but the dispatcher skipped all branches.

## Public Control GPU acceptance

Official SFT packed DiT + packed Qwen + native VAE ran512px paired Control training
for2 updates with rank4 FP32 Control masters, BF16 DiT activations, guidance weight.5
and3 conditional256px/2-step previews. The native checkpoint branch was invoked84
times. Frozen DiT SHA256 remained
`60516d41b9443bead40c3ac4eee75f4c902ab64a0e7137251cf3a51c823c6c23`.
The run took127.985s excluding construction/base hashing, peak allocated
9,948,667,904B, reserved11,408,506,880B; artifact4,781,224B.
Receipt: official Control training（非公開証跡）.

The saved artifact then loaded through the production native generation path at
1024px/50 steps, CFG3, seed14, full strength/range and the same prepared RGB image.
Generation took270.234s plus3.641s loading, peak allocated9,921,826,816B,
reserved11,565,793,280B. All50 steps completed and topology/structural ownership
restored. The saved image shows a sleeping red fox in snow without blank output
or visible tiling discontinuities. Image SHA256
`b5c545ce724572483e49ea63c3cb4f688256b818376a59183866c2810993448c`.
Receipt: official Control generation（非公開証跡）.
These two updates establish execution/serialization, not learned conditioning
quality, convergence or an improvement over the starting model.

The extended tiny CUDA continuation probe passes17 cases and captures59 CUDA runtime
states, including ordinary and MNT2/GAS4 paired Control continuation plus previews.
Peak allocated26,715,136B / reserved31,457,280B,15.813s.
Receipt: Control/shared continuation（非公開証跡）.
A separate6-case CUDA native Control suite covers zero residual identity,
frozen ConvRot backward, strict reload, step/block gating, cancellation and FP32
branch computation under BF16 autocast. See
Control core（非公開証跡）.
Every probe observed owner generation/training idle before and after; no server
restart or model switch was performed. The initial official attempt stopped before
any updates at the shared Control guidance guard; that guard now selects the native
MOSS teacher path and is exercised by CPU and the final official run.

## Verification and frontend review

Compilation and real imports cover every changed Python module, including API,
train runner, native model, adapter and shared rewiring paths. CPU harnesses stub
CUDA initialization and assert no context is initialized. The integrated selected run passes269 Python cases plus6 subtests and14 Node cases
(11 native-control cases and3 training-parameter cases). This includes shared
rewiring/output-preservation regression ports, not only MOSS fixtures.

Frontend static review covers API types, schema defaults, MOSS method filtering,
bridge/Full materialization controls, token validation, request/edit/preset
round trips, topology inspection, error/cancellation paths and model switching.
Node VM tests execute transpiled parameter restore/request functions and native
controls. These are not a semantic TypeScript check or owner build; owner-run
build/type-check and interactive UI acceptance remain outstanding. The existing
unrelated YuE2/Chimera velocity-sign AST-suite limitation remains recorded in the
prior acceptance audit; no all-repository green claim is made.


## Parallel main development inspected

After this branch's previous merge, main acquired `components/parent_grid.py`,
`rewiring/parent_grid.py` and `rewiring/parent_unet.py` work. It introduces a native
codec parent lattice and a variable prefix length through residual execution.
At that earlier inspection those files were read only and were not copied. Main has now committed them as
`1cbf712e` (Preserve native codec states with shared parent-token U-Nets), now
merged on this branch; the MOSS-specific port is recorded below. MOSS currently preserves its
true-length text prefix; a later parent-grid port must supply model IO ownership,
image-first rotary context transport and prefix-aware block callbacks against the now-committed shared contract. Current residual/gated-teacher acceptance does not
claim parity with that in-progress parent-grid work.


## Shared parent-grid merge verification

Main `1cbf712e` is merged with both parent-token equipped-checkpoint validation
and the MOSS preservation-payload exception retained. The selected CPU suite
passes401 cases plus6 subtests: all269 MOSS/shared checks plus native parent-grid,
VAE grid-transport and latent-adapter contract cases. Changed Python files compile;
actual API/trainer/parent-grid imports complete without CUDA initialization.
Existing14 Node cases still pass. This establishes shared-source merge regression
coverage, not a MOSS parent-token IO or VAE-swap acceptance claim. MOSS needs a
packed outer-channel latent IO declaration, dynamic text prefix/RoPE transport
and per-item image capture because its forward embeds batch items separately.


## MOSS native-codec parent-token Full port

The shared `1cbf712e` contract is now wired to MOSS. The latent IO declaration
matches the real C-outer 2x2 packer, with packed input/output widths and no output
bias. The runtime transports image-first rotary contexts and variable text
prefixes; per-item input capture is reset because native MOSS embeds each batch
item separately. Parent presets use average pooling and nearest delta transport.
Inspection counts include learned parent IO, and component cache schema8
invalidates older records without this wiring.

Full training explicitly materializes a packed base before installing parent IO
when the existing opt-in is enabled. Materialization provenance survives export
and continuation. Tests cover native-equivalent initialization, nonzero learned
IO gradients, different text lengths in a batch, checkpointed backward, bitwise
state restoration, exception cleanup and detach. The actual shared Full trainer
also updates/exports/reloads/resumes floating and packed-base fixtures, produces
a native48x32 preview without overpadding and exactly resumes MNT2/GAS4 pending
gradients. The preview test calls the same architecture dispatcher used by
scheduled training samples.

The latest selected CPU suite passes452 cases plus6 subtests, with changed-file
compilation and actual API/trainer imports without CUDA initialization. Existing
14 Node cases pass; frontend build/type-check remains owner-run. The bounded
CUDA probe passes5 core and3 shared Full cases in18.563s, peak allocated
126,736,896 bytes, with owner generation/training idle before and after. See
data/moss_parent_port_cuda_2026-10.json（非公開証跡）
and `tools/probe_moss_image_parent_gpu.py`. These use tiny real native components;
official-weight Full acceptance and convergence remain pending.

Parent profiles currently require Full training. Inherited parent checkpoints
are refused for LoRA/ReLoRA/Control before loading, and inherited nonnative
ReLoRA topology is refused. MOSS VAE swap remains explicitly pending in the
registry: native codec IO ownership does not establish replacement-codec BN,
packing, loader or export correctness. The residual U-Net Control port follows below.


## Equipped residual U-Net Control

Control now inherits an equipped residual-delta U-Net Full checkpoint with its
existing topology and frozen gates. Creating or editing topology during Control
training, parent-token Control, replacement codecs and hybrid topology remain
refused. Native-grid artifacts remain compatible: an absent topology metadata
field means the original native grid.

Each callback carries its current spatial grid alongside image-first RoPE, so
Control features resize in two dimensions for both coarse execution and gated
teacher replay. Skipped blocks skip Control too. Control alone owns optimizer
parameters; the DiT and structural gates remain unchanged. The base digest now
supports scalar gates while preserving the byte stream of existing nonscalar
weights. Shared training canvas/bucket alignment now includes MOSS topology
factors, including the parent/native ratio from the preceding port.

Equipped U-Net artifacts use `moss-image-control-unet-v1` so older native-only
loaders refuse them. The artifact stores `moss_control_topology`; initialization, generation and
continuation compare it with the equipped model. Continuation additionally
requires the same frozen base digest, including its gates. Generation may transfer
to another weight set with the same native config and recipe; matching topology
does not prove matching body weights or conditioning quality. Generation metadata
records the topology, artifact SHA, range, strength and block weights.

The latest selected regression suite passes461 Python cases plus6 subtests,
including legacy native artifacts without topology metadata. Existing14 Node
cases pass. The suite
includes public POST/GET/PUT and YAML handling of an equipped Control run, actual
paired training/conditional previews, ordinary and MNT2/GAS4 pending-gradient
continuation, variable text prefixes, zero-strength identity, strict artifact
mismatch and stacked generation preparation. Changed files compile and actual
API/trainer imports complete without CUDA initialization.

The bounded CUDA probe passes4 core and2 shared trainer cases in18.938s, peak
allocated22,757,376 bytes; owner generation/training is idle before and after.
See data/moss_unet_control_cuda_2026-10.json（非公開証跡）
and `tools/probe_moss_image_unet_control_gpu.py`. This proves tiny native component
integration; official-weight U-Net Control acceptance and convergence remain pending.

Frontend static review confirms the existing Control request/preview/error/cancel
paths are retained. Control inherits its selected checkpoint, so the topology
editor remains limited to LoRA/Full; the Control help text explains the equipped
checkpoint requirement. Four TS/TSX files transpile syntactically; owner-run build,
semantic type-check and interactive acceptance remain pending.


## Equipped parent-token Control

Control can now inherit a native-codec parent-token Full checkpoint. The IO,
phase parameters and DiT remain frozen; Control owns its condition encoder and
image residuals. The existing `moss-image-control-unet-v1` format binds the entire
parent recipe, with the same exact-base requirement for continuation. Creating
parent IO or editing its recipe during Control training remains refused, as do
parent LoRA/ReLoRA, hybrid modules and replacement codecs.

The shared residual runtime now supplies optional current `prefix`, `height` and
`width` keywords only to callbacks that declare them. Height includes grouped
frames on grouped streams. This replaces MOSS's tuple-context workaround: RoPE
stays in its native tensor form for parent transport, while Control resizes
condition features to the actual lifted/coarse grid. Nested teacher replay also
receives the restored parent grid. Existing three-argument callbacks remain
valid. A nested two-region oracle asserts every block's grid during coarse
execution and both teacher replays; shared native-port regression tests cover
other architecture callbacks.

MOSS tests exercise a nonzero learned fine-input branch, two different text
lengths per batch, both checkpoint settings, actual condition-dependent updates,
zero-strength identity, unchanged DiT/parent IO and strict saved topology. Public
POST/GET/PUT and YAML handling, generation preparation/discovery and ordinary/
MNT2-GAS4 paired-data continuation/previews also cover equipped parent profiles.

The bounded CUDA probe passes6 core and4 shared trainer cases in23.187s with
peak allocated24,337,408 bytes. Owner generation/training was idle before and
after. The probe uses tiny real native modules and does not establish
large official-weight performance, convergence or conditioning quality. See
data/moss_parent_control_cuda_2026-10.json（非公開証跡）
and `tools/probe_moss_image_unet_control_gpu.py`.

The frontend retains automatic checkpoint inheritance, existing error/cancel
paths and schema defaults; its explanatory text now includes parent profiles.
Four TS/TSX syntax transpiles pass. Owner build/type-check remains pending.


Latest selected CPU regression:475 cases plus6 subtests pass, including shared
nested runtime and native preservation ports. Changed Python files compile and
actual API/trainer/runtime imports complete without CUDA initialization. Existing
14 Node tests pass; frontend changes also pass syntax transpilation only.


## Equipped parent-token LoRA

LoRA may now inherit a native-codec parent-token Full checkpoint without edits.
The parent IO and phase parameters remain frozen; ordinary DiT/caption-bridge
ownership and separate rates select only the existing additive targets. Creating
parent IO or editing its recipe during LoRA training remains refused. ReLoRA
still requires a native-topology floating FP32 base.

Parent adapter metadata records `moss_parent_lora_base_sha256`. Resume computes
the equipped base digest before branches are installed, compares it and then
restores topology/live factors. This rejects changed body or learned parent IO
weights. The digest is reused during adapter setup. Inference continues to
require an equipped checkpoint with the same recipe, and may intentionally
transfer to another body with that recipe; it does not enforce exact base weights.
No parent IO tensors or preservation-gate payloads are copied into the additive
artifact. Zero strength and ordinary strength/block/step modulation remain
available because the equipped parent IO owns its structural state.

Tests exercise actual shared training with both checkpoint settings, guidance
loss, scheduled48x32 previews, variable-length two-prompt generation, strict
non-equipped-base rejection, original parent-module identity/state after adapter
unload and exact zero-strength output. Ordinary and MNT2/GAS4 continuation compare
noise, data, model weights, optimizer moments, update count and LR. Changing the
source fine-input weights rejects continuation. Public POST/GET/PUT and YAML
configuration also exercise equipped parent LoRA.

The CUDA probe passes5 cases in7.984s, with18 CUDA runtime captures and peak
allocated24,622,592 bytes. Owner generation/training was idle before and after.
See data/moss_parent_lora_cuda_2026-10.json（非公開証跡）
and `tools/probe_moss_image_parent_lora_gpu.py`. These use tiny native components;
official-weight parent LoRA throughput/quality remains pending. Frontend static
review retains existing topology inheritance, edit/preset transport, errors and
cancellation; help text explains frozen equipped IO. Four TS/TSX syntax transpiles
pass; owner semantic type-check/build remains pending.


Latest selected CPU regression passes481 cases plus6 subtests; actual changed-file
compilation and API/trainer imports complete without CUDA initialization. Existing
14 Node tests pass. The public parent LoRA case uses temporary real databases and
ASGI, without changing or restarting the owner's running backend.


## Parent ReLoRA and partial joint-block checkpointing

ReLoRA now accepts an equipped native-codec parent-token floating FP32 checkpoint
with unchanged topology. Parent IO/phase parameters remain frozen through merge,
reinitialize and restart cycles. The existing cumulative inference adapter remains
relative to the original equipped base; its parent topology requires an equipped
matching inference model. Post-merge continuation still requires the exact merged
base/live-factor companion, matching base and artifact hashes, rank/alpha, target
ownership, merge count and restart/reset recipe. Native and parent FP32 bases are
accepted with FP32 LoRA, mixed precision off and GAS1. ConvRot codes, newly created
parent IO, topology edits, gated-teacher and hybrid ReLoRA remain refused. Gated
payloads are full-module parameters and do not implement the additive merge/reset
or cumulative export contract used here.

The parent tests compare resumed model weights, nonempty optimizer moments, LR
and merge history after a saved post-merge checkpoint; they assert bitwise frozen
parent IO. Separate cases reject missing companions, changed body/parent IO,
wrong rank, changed cumulative artifact, wrong/zero merge state and recipe drift.
Public REST create/edit/params and YAML preflight also cover equipped parent runs.

`dit_gradient_checkpointing_blocks` now selects the first N native joint blocks.
Null resolves to actual model depth;0 disables block recomputation. The global
`gradient_checkpointing=false` wins while preserving the selected count for later
editing. Evaluation/no-grad never checkpoints. Native depth is read from the
artifact before weight loading, including API/YAML process preflight. The same
policy drives native, residual teacher replay and parent execution. Partition
checkpoint controls remain unsupported; no block-swap capability is implied.

Tests inspect exact checkpointed block identities/counts for native, gated residual
and parent models at null/0/2/all, with the global switch on/off and variable text
lengths. Outputs and all parameter gradients match the uncheckpointed reference.
An actual two-block-checkpoint parent LoRA run verifies previews, frozen IO,
artifact reload/unload and resume; REST/YAML round trips preserve the count. UI
state/preset/pass-through tests preserve null and explicit0; frontend help describes
the global switch and actual-depth validation. Existing defaults remain schema-owned.
Four TS/TSX files pass syntax transpilation; owner build/type-check remains pending.

The bounded CUDA probe passes24 native/checkpoint cases and11 shared parent
LoRA/ReLoRA training/continuation/rejection cases in28.797s, with23 CUDA runtime
captures and peak allocated24,269,824 bytes. The public HTTP cases run on CPU in
the integration suite. Owner generation/training was idle before and after. See
data/moss_training_options_cuda_2026-10.json（非公開証跡）
and `tools/probe_moss_image_training_options_gpu.py`. These are tiny native FP32
components, not official-weight throughput, low-precision exactness or convergence
acceptance. The refreshed census has46 verified-path rows and119 pending/refused
rows within404 top-level defaults /444 total rows; a verified path is not an
exhaustive method/dtype cross-product claim.


Latest selected regression:524 Python cases plus6 subtests pass, with changed-file
compilation and real API/trainer imports without CUDA initialization. Existing
and added Node checks pass15 cases. No live backend restart or model switch was
performed; frontend build and semantic type-check are still owner-run.


## Replacement-codec runtime groundwork

MOSS conditioning now accepts `NormalizedImageVAE` without reapplying native
FLUX.2 BN normalization. Its C-outer2x2 packing remains explicit. Native codec
arithmetic is unchanged. `latent_geometry` distinguishes external4C target-codec
state from internal4C backbone width, using2x the target codec compression for
pixel stride. Training loss/latent validation, sampler allocation, preview/canvas
alignment, production generation and Control conditions consume that geometry.
Outpaint alignment additionally includes the current pooled/parent grid factors.

A calibrated `SpatialAlignmentPair` maps native target x_t before the DiT and maps
its velocity afterward. The affine input bias is scaled by1-sigma; output velocity
uses the negative clean bias. v2 noise correction receives current native x_t and
scheduler sigma, without a teacher image or actual training noise at runtime.
Bridge input/output are cast to their compute dtype, retaining the native FP32
sampler state for estimated output correction. Uncalibrated, malformed, stale-width
and legacy exposure-noise contracts are refused. v3 source-grid diffusion states
remain refused by the common native-codec validator.

CPU tests use real AutoencoderKL codecs at2x/8x/16x with nontrivial shift/scale,
an independent affine-convolution oracle, contraction/equal/expansion parent grids,
variable text prefixes and backward to both bridges and DiT. Production manager
txt2img/img2img/inpaint runs use synthetic calibrated bridges with real codecs;
this is not a saved or trained swap artifact. Native-state CFG/SLG, masked editing,
Control conditions, malformed-state refusal, FP32/BF16 estimated noise and shared
flow/reconstruction loss are exercised. Calibration statistics are fitted on CPU
before moving the tested native modules to CUDA, matching shared calibration's
CPU-accumulator contract.

The bounded CUDA probe passes12 cases in11.75s, peak allocated23,608,832 bytes,
with owner generation/training idle before and after. See
data/moss_codec_boundary_cuda_2026-10.json（非公開証跡）
and `tools/probe_moss_image_codec_gpu.py`. It uses tiny actual modules and proves
runtime boundaries; it does not prove official-weight swapped-codec quality or
public swap support.

### VAE swap integration checklist at the groundwork milestone

The following checklist records the boundary at the groundwork milestone; the next section supersedes its public refusal after completing this artifact path:

1. Add MOSS handler wiring/compatibility, paired calibration and apply_swap using
   `initialize_image_swap` with source BN norm-pack2 and model patch2. IO resizing
   must synchronize MOSS `config.latent_channels=4*backbone_channels` explicitly;
   the generic in_channels/out_channels config sync does not name this field.
   Rebase topology, install the shared parent recipe and materialize packed Full
   bases with the existing opt-in before changing IO. Restore calibrated bases
   without installing a second bridge or rerunning calibration.
2. Write common codec declaration, bridge metadata/weights and optional bundled
   inner VAE through Full export. Read the declaration before native component
   assembly; an embedded replacement codec must not require an old native VAE
   directory. Strictly install bridge/parent modules before state assignment,
   reject orphan bridge/VAE tensors and verify ready/finiteness after load.
3. Connect `apply_latent_space` before optimizer construction and run the handler
   calibration callback before the first step. Resolve normalized raw-channel/scale wiring and cache
   identity. Preserve file/registry locator hashes when not bundling. Bind inherited
   adapters/Control to the saved codec identity as well as topology where required.
4. Exercise actual Full swap train/export/reload/generation/resume, pending gradients,
   bundled and locator variants, target-channel expansion/contraction and U-Net
   grids. Then remove API/registry refusals, expose the UI path and update OpenAPI
   and the implementation census. Official-weight acceptance remains separate.


Latest selected regression passes538 Python cases plus6 subtests, including14
codec-boundary cases; changed files compile and actual API/trainer/native imports
complete without CUDA initialization. Existing15 Node tests and four TS/TSX syntax
transpiles pass. Loaded model info exposes optional external packed-channel count
and pixel stride with matching OpenAPI/frontend types. No new VAE-swap request
capability is advertised. Owner build/type-check and official-weight acceptance
remain pending.


## Public paired VAE swap and strict artifact acceptance

The prior groundwork checklist is implemented. MOSS now advertises `vae_swap`
through the public capability schema. The existing SSOT source, initialization,
calibration, token-policy and bundle controls reach the shared migration port;
OpenAPI and the frontend explanation describe the Full/DiT and fresh-base gates.
No new default or request parameter was introduced. The common registry declares
MOSS `paired_spatial`; legacy zero remains refused.

Fresh migration starts from an unequipped native base. INT8 ConvRot weights must
be materialized with the existing explicit Full opt-in before resizing. Native
FLUX.2 BN/pack2 source wiring and actual text width are captured before replacing
the VAE. The MOSS config width is synchronized explicitly. Shared paired
calibration fits input/output boundaries and the shared preserve-N/D parent
grid is installed before optimization. An already aligned artifact restores its
codec and bridge without a second calibration pass. Original run recipes are
translated to saved parent geometry without reinstalling learned parent IO;
strict resume checks the resulting recipe.

Full export writes the codec declaration, calibrated bridge and parent weights
together. `bundle_vae=true` embeds the inner replacement VAE; false retains its
checked locator/hash. Restoration reads this declaration before assembling
components, so neither variant needs the old native VAE directory. Loader checks
reject missing bridge/parent weights, uncalibrated or nonfinite bridges, missing
codec declarations and locator weight drift. At this milestone the native Full writer still used
a native VAE locator even with `bundle_vae=true`; the following native bundle
section closes this option gap. The text encoder remains external in all these artifacts.

Saved aligned Full models support subsequent LoRA, FP32 ReLoRA and paired RGB
Control training and production generation. Adapter sessions receive common
latent identity. New Control artifacts use `moss-image-control-codec-v1` and bind
target codec identity/geometry as well as native config and topology. Native and
prior U-Net Control formats remain available for their matching bases. Generation
validates the native codec grid through the parent-aware planning helper.

`backend/tests/moss_image_vae_swap_test.py` passes16 CPU cases using actual tiny
MOSS/Qwen/FLUX.2 and AutoencoderKL modules:

- Compression2/channel1 and compression16/channel3, bundled and locator exports,
  previews, saved production txt2img and exact parent-weight restoration.
- Full continuation, MNT2/GAS4 pending-gradient continuation and public HTTP
  POST/GET/PUT plus YAML preflight using temporary real databases.
- Inherited LoRA/ReLoRA/Control train/export/generate, packed-base materialization
  opt-in/provenance and five structural corruption refusals plus locator drift.

The corresponding bounded CUDA probe passes15 cases (the HTTP case is CPU-only)
in28.407s, with38 CUDA runtime/RNG captures and peak129,279,488 bytes allocated /
142,606,336 bytes reserved on RTX6000 Ada. Owner generation and training were idle
before and after. The reproducible entry point is
`tools/probe_moss_image_vae_swap_gpu.py`; its
receipt（非公開証跡） records the exact scope. These are
FP32 integration/continuation checks, not official-weight swap quality or
convergence acceptance.

Frontend static review confirms the served capability exposes the shared VAE
selector, Full method gating, paired initialization and disabled legacy zero;
the added explanation names native-base and materialization constraints. API
types, defaults ownership, edit/preset paths and existing cancellation/error
paths were reviewed. Existing15 Node checks and four TS/TSX syntax transpiles
pass. Owner frontend build/type-check and interactive acceptance remain pending;
no backend/frontend server was started or restarted.

The regenerated census still covers404 top-level defaults /444 rows:46 verified
paths,8 conditional VAE-swap rows and112 pending/refused rows, with shared but
unexhausted controls explicitly separated. Official-weight swapped-codec Full
and ReLoRA validation, learned hybrid U-Net modules, block swap, additional
attention/cache backends and the other marked options remain work to complete.

Final broad regression:554 Python cases plus6 subtests pass; changed Python files
compile and actual API/trainer/native imports complete without CUDA initialization.
The final method-specific experimental advisory and Full-only UI gate additionally
pass53 registry/capability/public-training regression cases, including explicit
non-Full, disabled-DiT and legacy-zero refusals.


## Native Full VAE embedding

`bundle_vae=true` now embeds the native FLUX.2 codec as well as replacement
codecs. It uses the SSOT bundle resolver; the native default remains false.
The writer records class/config, raw channel count, spatial8/temporal1 geometry,
BN/pack2 normalization and a content hash, with original FP32 codec weights and
BN buffers under `vae.`. Both single-file and sharded exports use the same
component declaration. The text encoder/tokenizer remain external.

The loader recognizes a native bundle separately from paired alignment. It
checks class, channel/config agreement, geometry and weight hash, materializes
the native codec, and keeps the native BN packing path without an alignment
bridge. A declared embedded codec cannot be overridden by a different VAE path.
Starting Full training from a bundled native codec requires `bundle_vae=true`
so it cannot discard the only authoritative codec payload; this is checked
before loading weights. Full and LoRA training receive the saved codec identity for caches; production
model info and generation metadata include its latent hash and native flags.
Ordinary native LoRA retains the common channel-only adapter declaration.

`backend/tests/moss_image_native_bundle_test.py` passes10 CPU and10 CUDA cases.
Two actual tiny Full runs cover single/sharded train/export/preview, removal of
the original VAE directory, bitwise FP32/BN restoration, production generation,
step2 continuation and inherited LoRA train/export/generate. Eight negative
cases use otherwise resolvable artifacts and reject hash drift, changed weights,
missing weights/payload/declaration, wrong normalization, channel declaration and
class. This closes the native embedding gap recorded in the prior section.

Run `tools/probe_moss_image_vae_swap_gpu.py --scope native_bundle --output <fresh-directory>`
for the bounded CUDA probe. The
receipt（非公開証跡） records9.157s,6 CUDA
runtime/RNG captures, peak26,586,112 bytes allocated /31,457,280 reserved and
owner generation/training idle before and after. These are tiny FP32 integration
checks; official-weight Full artifact training/quality acceptance remains open.

OpenAPI documents the existing bundle option's native MOSS behavior. No API
parameter/default or frontend control was added. Static review confirms that
the current Bundle VAE control and generic metadata JSON transport cover this
path. Frontend build/type-check and interactive acceptance remain owner-run.
The option census now has7 conditional VAE-swap rows and2 method-dependent
export rows; its404 top-level keys /444 total rows are unchanged.

Final regression including the bundle-retention preflight passes564 Python cases
plus6 subtests, with changed-file compilation and actual API/trainer/native
imports without CUDA initialization. The existing15 Node cases and OpenAPI YAML
parse pass. Owner servers and the main checkout were not changed.


## Mutable joint-block swap

MOSS now uses the shared `LayerOffloadConductor` on its native `layers` list.
Construction follows Full/LoRA wrapping and trainability selection; Control
constructs it after freezing the base. CPU masters and GPU slots use the common
mutable engine, update fences and fused optimizer lifecycle. No separate MOSS
transfer engine was introduced. Shared encoder-refill moves already preserve
managed weights; native previews now use that residency helper too. Closed
conductors do not intercept subsequent device moves or force checkpoints.

The native and rewired loops share `_should_checkpoint_block`: active swapped
tails always checkpoint, even when the requested resident prefix is zero.
Global checkpointing must stay enabled. Validation checks raw count/ring types,
actual header depth, checkpointing, fused-backward optimizer and GAS1 before
loading. EMA, H2D-only mode and optimizer groups remain refused.

An actual mutable-engine backward experiment exposed the gated teacher boundary:
replaying a physical layer twice in one graph reaches its backward hook after
the current single-use fence has released it (`layer 2 reached backward without
[checkpoint recomputation]`). This combination is refused in header/run
preflight and conductor setup. Default42-block gated presets are also refused
before weight loading. Plain residual and parent grids execute each layer once
and are accepted; supporting gated replay requires shared multi-use fence and
leaf-node accounting, not dropping the teacher gradient.

API capability now exposes block swap as experimental. POST/GET/PUT and YAML
preflight use temporary real databases for all four methods. Control config
generation now retains the MOSS block settings rather than dropping them. The
frontend exposes count/pinned/ring controls, uses the official42-block range,
explains checkpoint/fused/GAS/teacher constraints and clears stale H2D-only
settings when changing to MOSS. Existing defaults remain server-owned.

`backend/tests/moss_image_block_offload_test.py` verifies native, plain residual
and parent-grid predictions and fused-SGD updates against a resident oracle at
checkpoint prefixes0/2/all. CPU compatibility tests run the real transfer engine
on CPU slots. The CUDA probe adds actual shared Full/LoRA/Control/ReLoRA runs,
previews, export, step2 resume and comparison to uninterrupted training. It
also covers real ConvRot packed LoRA, pinned memory with ring1, ring2 and paired
Full VAE migration/calibration. Resumed/uninterrupted parameter comparisons use
atol2e-6/rtol2e-5. All operations use actual tiny modules.

`tools/probe_moss_image_block_swap_gpu.py` passes104 cases:90 execute CUDA,7
check API/preflight contracts and7 cover legacy optimizer bias correction. The
receipt（非公開証跡） records43.859s and
peak51,869,696 bytes allocated /73,400,320 reserved on RTX6000 Ada, with owner
generation/training idle before and after. This proves integration and bounded
continuation; official-weight memory/throughput and low-precision cross-products
remain unaccepted.

The census now marks3 block-swap controls conditional and109 rows pending/refused;
its404 top-level defaults /444 nested-inclusive rows are unchanged. H2D-only remains a separate pending/refused row.
Frontend static review covers method capability gates, bounds, state carryover,
defaults and shared error/cancellation paths. Owner build/type-check and
interactive acceptance remain pending; owner servers and main were not changed.


### Ring-buffer partial-block correction

The default AdamW8bit continuation case passed. Extending the test to ring-buffer
AdamW exposed differences up to9.645e-5 in32-element bias/normalization weights
while step1 artifacts were bitwise equal. The cause was early thread return
before CUB block reduction in the common CUDA kernels, leaving undefined
partial-block collective inputs. Both AdamW and Lion now keep padded lanes
active with zero contributions and guard reads/writes; AdamW cautious masking
normalizes by the valid element count. No optimizer state layout changed.

All four fused optimizers now pass the MOSS uninterrupted/resume comparison.
The independent64 CUDA cases exercise AdamW/Lion, sizes1/31/32/33/255/256/257/511,
FP32/BF16 and cautious on/off. They check first-step arithmetic and FP32 scale
maxima, then exact weight/state replay after save/load. CUDA FMA may choose the
adjacent BF16 first-step rounded value; FP32 tolerances remain2e-6/2e-5 and
restore comparisons are bitwise. See
[RINGBUFFER_PARTIAL_BLOCK_CUDA_20261017.md](RINGBUFFER_PARTIAL_BLOCK_CUDA_20261017.md).


Final selected regression passes580 Python cases plus6 subtests;14 CUDA-only
cases in that broad run were skipped and are covered by the dedicated probe.
After extending the optimizer cases, the final targeted CPU regression passes75
cases with90 CUDA-dependent cases skipped, and a CUDA-enabled compatibility job
passes11 additional legacy cases plus2 subtests. The shared training-config
regression passes19 cases. Changed Python files compile; real API/trainer/native
imports complete without initializing CUDA in the CPU verification process.
The15 Node cases, four TS/TSX syntax transpiles and OpenAPI YAML parse pass.
Owner frontend build/type-check remains pending.
Final conductor setup/contract retest passes16 CPU cases with17 CUDA trainer
cases skipped; setup itself now arms checkpointing after validating the global
setting. This uses the same enabled checkpoint state as the successful CUDA runs.


## Dense attention follow-up

Native/Flash/TQ training and native/Flash/Sage/TQ generation now route the DiT
caption-refinement/joint blocks through the shared attention conduit. The
[attention audit](MOSS_IMAGE_ATTENTION_2026_10.md) records 42 actual CUDA
FP16/BF16 cases, checkpointed backward and per-request observed-backend metadata.
Sage training and structural SLA remain refused; the external Qwen encoder is
unchanged. This supersedes the earlier non-native-attention refusal above.


## Learned hybrid follow-up

The [hybrid audit](MOSS_IMAGE_HYBRID_2026_10.md) supersedes the earlier learned
module boundary. Shared-main parent additions now support MOSS native/parent
Full and ordinary LoRA structural payloads, plus equipped Control inheritance.
Hybrid ReLoRA and official-weight hybrid quality remain pending. The mutable
streaming follow-up in the hybrid audit supports GPU/CPU saved skips for Full,
ordinary LoRA and equipped Control; replay/EMA/H2D-only modes remain refused.


Follow-up: [2026-10-17 flow sampling acceptance](MOSS_IMAGE_SAMPLING_2026_10.md) supersedes the earlier Euler-only sampling boundary.
