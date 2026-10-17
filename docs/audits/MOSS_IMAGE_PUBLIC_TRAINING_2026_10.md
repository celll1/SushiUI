# MOSS public training and U-Net acceptance — 2026-10-17

This is bounded integration acceptance, not full feature parity. Main's committed
`a9f88584`, `be977663` and `823d2104` were merged into the isolated worktree by
`38acb2ee`. The main checkout and owner backend/frontend were not modified or
restarted. No original floating DiT/TE source checkpoint was retained.

## Public contract

LoRA and Full are public through the existing versioned training API. FP32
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
sidecars; they do not bundle those external components.

The [generated census](data/moss_training_options_2026-10.md) covers404 top-level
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

Control remains unavailable: API/YAML/direct trainer refuse it before component
loading, and generation refuses Control/reference requests. The existing shared
ControlNet trainer creates SD1.5/SDXL multiscale down/mid-block residual adapters;
MOSS has42 joint image/text blocks and no such U-Net feature hierarchy. Sending
MOSS through the SD1.5 fallback would be a different architecture, not support.
The new `moss-image-control-v1` module/artifact is an internal native path; no
public Control request, trained official-weight Control artifact or quality claim
is accepted yet.

The native module shares LLLite encoder/low-rank primitives, uses one condition
encoder plus a zero-initialized residual per joint block, resizes condition
features in two dimensions and modifies only image-token slices. It requires
aligned RGB dimensions >=32 and native grids; U-Net Control is refused.
Conditions and module are explicit forward arguments, including all Euler CFG/SLG
branches, so no hooks or mutable condition context survive cancellation or
checkpoint recomputation. Strict artifacts bind the native configuration and
FP32 tensor layout; SD formats fail. CPU/CUDA tiny checks cover zero-output
identity, frozen-base training/checkpointing, condition sensitivity, reload and
cancellation. Public generation loading, shared paired dataset/preview/resume
geometry, per-step/block strength and official-weight/quality acceptance remain
implementation work.
Outpaint four-channel conditioning also needs its own aligned geometry/loss
contract; image editing via masked source latents already works separately.

REPA, crop-decode/regularization/debug losses, spatial partitioning, block swap,
non-native attention, learned hybrid modules, VAE swap, additional adapter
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

## Verification and frontend review

Compilation and real imports cover every changed Python module, including API,
train runner, native model, adapter and shared rewiring paths. CPU harnesses stub
CUDA initialization and assert no context is initialized. The integrated selected run passes253 Python cases plus6 subtests and14 Node cases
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

After this branch's merge, main acquired uncommitted `components/parent_grid.py`,
`rewiring/parent_grid.py` and `rewiring/parent_unet.py` work. It introduces a native
codec parent lattice and a variable prefix length through residual execution.
Those files were read only and were not copied. MOSS currently preserves its
true-length text prefix; a later parent-grid port must supply model IO ownership,
image-first rotary context transport and prefix-aware block callbacks after the
shared contract is committed. Current residual/gated-teacher acceptance does not
claim parity with that in-progress parent-grid work.
