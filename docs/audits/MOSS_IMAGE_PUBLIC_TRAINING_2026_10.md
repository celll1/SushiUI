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
floating trained Full artifact when ReLoRA is needed. Post-merge continuation is
refused explicitly because the cumulative inference adapter does not contain
live merged-base/optimizer branch history. Ordinary LoRA and Full continuation
are separately accepted; this is not a claim of post-merge ReLoRA resume.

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
There are no accepted MOSS Control weights/artifact contracts in this integration.

A native lightweight image-condition encoder with zero-initialized projections
into only the image-token slices is feasible, but must own a versioned artifact,
condition/target crop alignment, native/coarse-grid placement, packed-base input
gradients, CFG/step ranges, loading/unloading, paired dataset and resume semantics.
Those pieces and their GPU/quality acceptance are not implemented in this pass.
Outpaint four-channel conditioning also needs its own aligned geometry/loss
contract; image editing via masked source latents already works separately.

REPA, crop-decode/regularization/debug losses, spatial partitioning, block swap,
non-native attention, learned hybrid modules, VAE swap, additional adapter
algebras and advanced sample CFG/NAG remain refused or listed pending. Concept
ordering remains staged. Explicit enabled unsupported settings fail rather than
silently claiming feature parity. Fixed/inactive subordinate settings can remain
in serialized configs for existing preset compatibility.

## Verification and frontend review

Compilation and real imports cover every changed Python module, including API,
train runner, native model, adapter and shared rewiring paths. CPU harnesses stub
CUDA initialization and assert no context is initialized. The integrated selected run passes239 Python cases plus6 subtests and14 Node cases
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
