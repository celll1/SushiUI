# Iris control-training integration

Status: public native Standard/LLLite Control training and generation are wired.
Bounded CPU acceptance covers RGB/known-mask conditions, generated preprocessing
and caching, checkpoint continuation, online injection, block-swap ownership,
optimizer groups, region training with cross-region seam gradients and shared
target/condition crop geometry. Official
Control GPU acceptance, learned-detector/live-network acceptance and owner
frontend build/type-check/browser acceptance remain pending. Historical sections
below describe earlier stages; latest receipts and the option census record the
current boundary. See [IRIS_3B_DESIGN.md](IRIS_3B_DESIGN.md).

## Existing boundaries

The shared `ControlNetTrainer` creates an SD15/SDXL adapter and calls the UNet
residual path in `BaseTrainer.train_step_controlnet`. An Iris transformer is not
a UNet, has no VAE, uses updated layerwise text prefixes and emits RGB velocity.
Its standard and low-rank control implementations therefore need native model
ownership and architecture-tagged artifacts rather than SD checkpoint aliases.
The existing SD LLLite helper flattens and interpolates a conditioning map in
one dimension and can repeat batches implicitly. Neither operation represents
Iris's global two-dimensional patch geometry, text prefix or PiT pixel slots.

## Private foundation

`control_conditioning.py` provides one full-canvas encoder for unit-range RGB
or RGB plus a unit-range known-mask channel. Only RGB is normalized to[-1,1];
the fourth channel retains fractional feather values. Encoding precedes region
selection, so convolution neighborhoods at a partition edge remain those of
the full canvas. The feature field keeps its explicit patch size and provides
strict global region/grid lookup and explicit batch index selection.

Main-stream features average the full-resolution field over patch regions and
integer coarse grids. PiT preserves the row-major pixel positions inside each
patch and pools only the patch lattice. The native residual U-Net path reshapes
`[B*patches,p*p,hidden]` to`[B,patches,p*p*hidden]` before spatial pooling; resizing
the RGB feature image directly would mix different pixel slots and is incorrect.
The new codec matches that patch-lattice operation at both native and coarse
resolutions. Learned hybrid spatial codecs will require their own binding and
policy acceptance; this field does not claim to replace their learned codec.

`IrisLLLiteResidual` uses the shared `LLLiteLinearLayers` down/mid/up algebra
and zero up initialization. It consumes already-mapped features and an explicit
prefix length. Prefix residuals are exactly zero; batch repeats, prefix guesses
and sequence interpolation are refused. PiT callers use the native per-patch
batch layout. Constructors require explicit dimensions; no API defaults are
duplicated and no model or public method capability is opened.

## Verified subset

Forty-six CPU cases pass. Independent cell/pixel-slot formulas compare global,
nonzero-origin, native and coarsened fields plus gradients. The real native
PixelEmbedder proves pixel order; its grouped patch-grid pooling proves the
coarse codec differs from image resizing. Encoder checks preserve input RGB and
soft known masks and demonstrate why full-canvas convolution must precede crops.
FP32 low-rank outputs match an independent affine formula exactly; BF16 uses a
bounded rounding tolerance for strided prefix slices and gradient comparisons.
Zero initialization updates the up layer while protecting text-prefix gradients.
Invalid images, dimensions, coordinates, grids and batch indices refuse.

Six private-hook tests use actual tiny frozen Iris models: native/residual/hybrid
cross main/PiT embedding injection. Zero initialization preserves baseline output,
then two optimizer updates train the control encoder/residual and affect velocity.
All base parameter bits remain unchanged, receive no gradients and reproduce
baseline output after hook removal. These test-owned temporary embedding hooks
prove field/gradient compatibility; they are not the final attention bindings,
public trainer lifecycle, checkpoint format or request-scoped generation path.

Changed backend files compile and real helper imports complete with CUDA
uninitialized. Official weights, physical CUDA, resource/quality acceptance and
frontend/live REST acceptance are unverified for this new control foundation.

## Private attention bindings

`control_network.py` owns a separate encoder and a low-rank residual for each
native image QKV input projection. The base network owns no new parameters.
MM-DiT excludes text projections; single-stream residuals leave the explicit
text prefix zero. PiT hooks its compact attention input, so its field uses
main patch averages rather than the per-pixel embedding layout above. Residual
and hybrid U-Net bindings use the current coarse patch grid after their codec.
This defines attention conditioning; it does not replace a learned hybrid codec.

Forward receives an explicit immutable control context. A checkpoint callable
captures its full-canvas field, partition box, grid and control-network ownership.
It installs projection hooks only during that block call and removes them in a
finally clause, including checkpoint replay and cancellation. The encoded field
retains its graph for encoder gradients. Batch selection is explicit; non-global
regions require matching partition geometry. TREAD and folded BlockSkip with
control refuse until their retained-token mapping is defined.

Sixty-five tiny CPU cases compare native/residual/hybrid, fused QKV/GQA, global
and nonzero-origin partition geometry, and four activation-checkpoint policies
against independent projection hooks and affine formulas. All condition/input/
text/control gradients agree; frozen base parameters receive no gradients.
Zero initialization and zero strength preserve baseline output exactly; active
control changes velocity, explicit batch selection agrees, and later uncontrolled
calls reproduce baseline with no leaked hooks or altered base state. Six cases
also compose model-local native attention routing with full checkpoint replay
and compare output/gradients exactly. Invalid contexts and cancellation clean up.

The broader selection passes352 CPU cases across these65 new cases, conditioning,
native forwards, attention routing, U-Net rewiring, partition forwards/training
and global-summary training. Changed backend files compile and real imports
finish with CUDA uninitialized. Log:`iris-control-network-regression.txt` in
the verification host TEMP; the session terminates with exit0.

These bindings remain private. The temporary hooks have no concurrent/shared-base,
CUDA, torch.compile or activation-offload acceptance yet. Official-weight quality,
public control lifecycle, artifacts, sampling and frontend acceptance remain open.
The 20 control/conditioning/outpaint options remain unassessed in the public census.

## Native control artifact and adapter lifecycle

`control_artifacts.py` saves a separate single-file safetensors payload with
`artifact_type=iris_control_lllite` and `sushi.iris.control`. Schema 1 fixes the
image-QKV-input residual algebra, full-canvas encoder and coordinate convention.
Its declaration includes the native model configuration, residual/hybrid topology,
global-summary geometry, target names/input widths, input/conditioning channels,
rank and nonnegative step/epoch counters. No base or text-encoder weights are saved.
The contract checks geometry; it deliberately does not bind to one base weight hash.
Matching floating/packed bases retain the same native contract.

Loading compares the complete declaration and tensor header shapes before any
live mutation. Missing/extra tensors, nonfloating or mixed parameter dtypes,
nonfinite values, invalid counters, duplicate/unknown JSON fields and incompatible
base geometry refuse. Requested pretrained/resume dimensions refuse before tensor
materialization. A meta template preserves CPU RNG. Loads own their parameter
storage; converted overflow refuses before restore. Writes validate the complete
state and use an atomic replacement, retaining an existing checkpoint on failure.
Counters come from metadata rather than the filename. Only FP32/FP16/BF16 control
parameters are accepted; frozen base packing does not quantize trainable control.

`Iris3BControlAdapter` owns creation, exclusive control optimizer groups, native
RGB prediction and artifact save/restore. Its base transformer must remain frozen;
its condition source is checked before low-precision conversion. RGB and RGB plus
fractional known mask are supported. LLLite always starts with a zero up residual;
`init_from_unet` does not copy a branch in this method. Standard native control
initialization remains a separate required implementation. Calling the UNet
residual interface refuses explicitly. The adapter is not yet registered in the
public ControlNet trainer, so this is not a public method enablement.

Seventy-nine CPU cases cover three topologies, RGB/mask inputs and three artifact
floating dtypes, malformed-payload and atomic-write refusals, explicit geometry
preflight and base isolation. Actual AdamW four-update control continuation after
step-2 artifact/optimizer restoration agrees exactly. Twelve adapter lifecycle
cases train two updates, restore and reproduce velocity exactly; eight guard cases
reject wrong owners/options. Three actual BF16 autocast cases update and restore
exactly. Four packed-base cases (INT8, ConvRot INT8, FP8 E4M3/E5M2) retain base bits
and propagate finite control gradients. Global-summary presence is part of the
contract; source-file overwrite cannot change loaded parameters. Real imports
keep CUDA uninitialized. The related selection passes 264 CPU cases; the final
79-case run strengthens source overwrite verification. Logs in host TEMP:
`iris-control-artifacts-regression.txt` and `iris-control-artifacts-final79.txt`,
both terminal exit 0. No official-weight physical GPU or public runner acceptance.

The official deployment configuration also constructs on meta without CUDA.
Central defaults (conditioning channels 32, rank 64) produce 76 projection targets:
72 with input width 2560 and four with width 1280. RGB control has 24,916,384
parameters; adding the known-mask input gives 24,916,672. FP32 weights occupy
about 95.05 MiB; weights, gradients and two FP32 Adam moments occupy about
380.19 MiB. These are static parameter-state counts, independently checked against
conv/affine formulas, excluding the base/TE, activations, workspaces, allocator and
optimizer scalar overhead. They are not a measured VRAM peak or throughput promise.
Receipt: static geometry（非公開証跡）.

## Native training dispatch receipt (2026-10-10)

The shared forward/backward dispatcher now passes explicit full-frame condition
images and RGB loss maps into Iris native ops. The base remains frozen; only
separate control parameters receive optimizer gradients. This receipt uses the
actual shared dispatcher with a FullParameterTrainer donor, not the public
ControlNetTrainer constructor, runner or API lifecycle.

The positive prediction and selected frozen null teacher use the same explicit
condition context. Weighted native velocity loss supports per-item normalization
and cross-seam error differences. Native reconstruction, concept/per-item loss,
RGB crop auxiliary loss, SNR/energy regularizers and convergence diagnostics remain
reachable. Legacy chart fields named `eps_*` contain Iris RGB velocity error;
`t` contains actual noise sigma. Empty monitored regions retain NaN for the
existing chart sanitization. Invalid conditions/maps refuse before noise sampling;
FP32 weight overflow and broadcast/non-RGB prediction contracts refuse explicitly.
Partitioned control currently refuses; this reduction accepts full-frame runs only.

Eighty-one tiny CPU cases compare independent cell/edge loss formulas and every
control/input/text/condition gradient across native/residual/hybrid topologies,
normal/blended/stochastic guidance, normalization and weighted/unweighted loss.
They also exercise actual shared backward dispatch, frozen base bits, RGB crop
loss, auxiliary callbacks, metrics and malformed-input guards. The final selection
including warning tests passes 118 cases. Changed backend files compile and real
imports leave CUDA uninitialized. Host TEMP log:
`iris-control-training-final.txt`, terminal exit 0.

The broader earlier selection passes 513 cases and has three existing failures:
two convergence tests reference absent Git object
`032cf97722eaae4b10ad4b6866baaa9afd065902`; another requires Ming to declare
`supplies_predicted_latent` in its own class body. The same three selected tests
from HEAD 798704ac reproduce those failures; Ming source was not edited. Logs:
`iris-control-training-regression.txt` and
`iris-control-diagnostics-head-baseline.txt`. The broad selection is not wholly
green; the final 118-case selection covers subsequent shape/overflow guards and
guidance-only metric logging.

Public control capability remains disabled. Paired dataset geometry, preprocessing,
cache/planner construction, actual ControlNetTrainer freeze/factory/resume/sample
lifecycle, partition control, standard native branch and generation/API/frontend
acceptance remain required. The 20 control options remain unassessed in the public
385-option census; private consumers do not establish public feature acceptance.

## Native trainer lifecycle receipt (2026-10-10)

`Iris3BControlTrainer` now extends the real shared ControlNet trainer. It selects
only the native Iris adapter, freezes the complete transformer/caption bridge and
TE, and exposes only separate control parameters to the optimizer. SD LLLite keeps
its RGB-only contract; the native trainer explicitly permits RGB plus known mask.
The shared constructor defaults now reference `TRAINING_DEFAULTS`.

Training method resolution recognizes the actual ControlNet trainer class. Native
control resume does not enter LoRA topology inheritance. Saved residual/hybrid
bases remain frozen and are bound by the control artifact geometry. Saved global
summaries require explicit matching dimensions and remain frozen; a control run
cannot introduce new summary weights. Partitioned control, routing, folded BlockSkip,
block swapping/grouped transfer and torch.compile currently refuse rather than
silently losing conditioning. Native training samples are wired in the receipt below.

Native checkpoint names share the exact step stem with optimizer/state sidecars.
Latest selection validates the full native control payload and filename/metadata
counter before selecting it; invalid higher-step files are skipped. Present state
counters must agree with the artifact. Explicit cross-output resume uses the source
sidecars. Shared checkpoint cleanup handles these native single-file artifacts.

Actual shared training now builds outpaint weight maps at Iris RGB resolution,
retaining the existing SD /8 grid. Paired and outpaint source geometry are verified
on a non-square spatial gradient image. Only aligned resize without crop augmentation
is accepted; pre-encoded image-cache crop alignment remains pending. Text residency
is independent of this image-cache restriction. Shared preprocessors and both
condition-cache modes still need native runner acceptance.

Eight actual CPU continuation cases cross four text-residency modes and MNT 1/2:
four uninterrupted AdamW updates agree exactly with two updates plus step-2
artifact/optimizer/RNG/dataset restoration and two more updates, for every control
parameter and optimizer state. Actual paired/outpaint loops also preserve base/TE
bits and restore optimizer state before the next native forward. Six actual
constructor/checkpoint cases cover native/residual/hybrid and floating/ConvRot
bases. These are tiny CPU receipts, not official-weight GPU resource acceptance.

Thirty-four new native trainer CPU cases cover these plus malformed higher-step
selection, counter disagreement, constructor/runtime geometry guards, explicit
cross-output continuation and actual frozen-summary training. The final related
selection passes 405 cases; changed backend files compile and real imports,
including API routes, keep CUDA uninitialized. Host TEMP log:
`iris-control-trainer-final405.txt`, terminal exit 0.

A separate common method-gate selection has 13 existing fixture failures (Anima
stub lacks blocks, LTX stub lacks attention backend, SDXL refers to nonexistent
`model.safetensors`). Restoring the HEAD 9f8f24f9 method resolver in memory reproduces
all 13 failures and 13 passing cases. That selection is not wholly green and is not
included in the 405-case claim. Logs: `iris-control-trainer-global-geometry.txt`
and `iris-control-method-head-baseline.txt`.

The public runner/API/frontend control capability is still disabled. Standard
native control, public controlled-sample/generation lifecycle, preprocessing/cache,
partition loss, additional auxiliary/memory/optimizer combinations and official
GPU/owner UI acceptance remain required. The public 385-option census therefore
keeps the 20 control options unassessed.

## Native controlled sampling receipt (2026-10-10)

Native pixel sampling now accepts an explicit control context. It validates the
base geometry, full batch/canvas/device and absence of a partition box before
sampling. CFG repeats image fields in null/positive batch order; NAG appends the
same image fields for its extra negative-attention branch. Condition tensors are
not implicitly repeated inside native attention modules. Plain sampling retains
the old calls when no control context is supplied.

Both the manual native trainer `generate_sample` entry and the shared training
loop's direct architecture sample dispatcher apply control. Per-prompt source
paths take priority; otherwise paired previews use a dataset reference image and
outpaint previews use the dataset image. Missing/unreadable conditions refuse
rather than producing an unconditioned preview. RGB and RGB/fractional-known-mask
conditioning are supported. Outpaint reuses the shared resize/crop/feather builder,
starts generated areas from noise and restores hard known-region pixels exactly.
Preview crop epoch is fixed at zero so comparisons across training updates keep
the same known area. The native planner uses the effective `run_seed`, rebuilding
if continuation changes that seed; the SD shared planner is not changed.

The separate control module temporarily adopts the sampler device/eval mode and
restores residency/mode on success, cancellation or error. Field construction is
under no-grad; preexisting control gradients, base/control weights and training
RNG are preserved. Native per-block control hooks and temporary NAG attention
bindings are removed after callback cancellation or a failure inside a projection.

New tests:216 tiny CPU cases. A 144-case native/residual/hybrid matrix covers all
three samplers, constant/linear CFG (including scale-one dynamic CFG), NAG on/off
and one/two distinct image fields. Outputs agree with independently installed
projection-input hooks and explicit affine formulas. Thirty-six actual native
trainer previews cover RGB/three-channel outpaint/four-channel outpaint, explicit
and dataset source paths, sampler/NAG variation and exact known pixels. Six
invalid-context cases and six actual failure cases verify refusal/cleanup. Eight
actual shared training runs save conditioned step previews across four text
residency modes and paired/outpaint training. Fifteen packed/floating sampling
cases verify zero-up and strength-zero bit-exact no-op, active control effect and
base isolation for INT8, ConvRot, FP8 E4M3/E5M2. One planner case verifies stable
preview geometry and effective seed changes.

Related final CPU regression:358 passed, including actual native trainer
continuation, previous Full/LoRA previews, generation, NAG/packed NAG and schedule
contracts. Changed backend files compile; real imports including API routes keep
CUDA uninitialized. Host TEMP log: `iris-control-sampling-regression.txt`, terminal
exit 0. Earlier logs: `iris-control-sampling-first.txt` (108 passed) and
`iris-control-sampling-expanded.txt` (200 passed). No official-weight GPU or UI
acceptance is claimed.

This does not register control in the public runner/API/frontend or generation
manager. The native standard branch, preprocessing/condition cache, strict
continuation sidecar policy, memory/partition/auxiliary combinations, public
control strength/window/discovery and official-weight acceptance remain required.
All 20 public control-option census rows remain unassessed; private core and tiny
CPU previews do not establish public feature parity.

## Native control inventory and manager lifecycle (2026-10-10)

`inspect_control` validates native declarations and tensor headers without loading
payload values or initializing CUDA. It reconstructs native/residual/hybrid base
geometry on meta, including saved global summaries, then checks canonical base
contracts and exact tensor keys/shapes/uniform floating dtype. Discovery does not
check finite tensor values; actual `load_control` does. Native artifact metadata
wins filename exclusions, while malformed native artifacts cannot fall through
into SD filename/key heuristics.

`ControlNetManager.load_iris_control` requires the compatible Iris base and keeps
native controls separate from SD/LLLite caches. Cache identity includes resolved
path, file mtime/size, canonical base geometry, device and dtype. Cached modules
must remain frozen/eval with the requested placement. Loading checks source
stability and assigns the cache only after complete finite-payload validation;
failed replacement preserves the previous cache without returning it as a
successful load. Compatibility is geometry-based, not tied to base weight bytes.
Generic SD loading refuses native Iris artifacts. Individual/all unload clears
native caches. Meta constructors avoid process RNG snapshot/restore, including
the shared hybrid constructor; physical initialization retains its existing RNG
protection.

New CPU manager cases:46. They cover three topologies, RGB/mask, F32/F16/BF16,
malformed declarations/headers, cache invalidation/isolation, standalone unload,
filename exclusions, additional directories, saved summaries, existing async
inventory/info handlers and actual manager-loaded controlled sampling. Handler
calls are direct, not HTTP/server acceptance. Frontend static review confirms the
existing `ControlNetInfo` shape is unchanged; LLLite info still reports empty
layers. No frontend build/type-check was run.

Related final CPU regression:383 passed, terminal exit0, including artifacts,
controlled sampling, native trainer, shared preview staging and hybrid
initialization. Changed backend files compile and real imports keep CUDA
uninitialized. Host TEMP log: `iris-control-manager-final383.txt`. The earlier
46-case log passed before final unload placement review; the final383 run includes
the standalone-unload correction and verifies generic SD refusal preserves cache.

This completes artifact discovery and a native manager loader, not the public
Iris generation pipeline/session or training runner. Multiple controls, strength
windows/layer weights, preprocessing/cache, standard native control, public
runner/API/UI capability enablement and official-weight GPU acceptance remain
required. All 20 public control-option rows remain unassessed.

## Multiple native controls in the generation mixin (2026-10-10)

`IrisControlBundle` combines explicit contexts. Each projection receives the sum
of branch residuals computed from the same original hidden input, not sequentially
modified branch inputs. Each branch has a finite scalar strength, optional exact
native-projection weights, and an ordered integer 0..1000 step range. Bounds use
inclusive floor-scaled sampling-step indices; all evaluations within a Heun step
share its active set. Runtime repeats every branch consistently for CFG/NAG,
validates all fields/options before sampling RNG, and keeps zero/empty/all-zero
weight cases bit-exact with unconditioned sampling. Physical strength-times-layer
weight overflow refuses. Partition preparation retains each returned region.

`generation_controls` now reaches actual Iris txt2img/img2img/inpaint sampling
inside the adapter/attention scopes. It loads compatible native artifacts through
the manager, resizes RGB or explicit RGBA known-mask conditions (unknown RGB becomes neutral
gray and fractional alpha blends RGB, matching training), owns independent
condition fields, reuses repeated artifact paths within a request, and restores
control modules to CPU after success, cancellation or failure. Configs must carry
resolved strength/start/end bounds and matching decoded images. Missing conditions
refuse; separate prompts, reference-guide/style semantics and unresolved named
preprocessors refuse instead of being ignored. Mask artifacts require explicit
alpha/known-mask input. This session does not infer a known mask from an RGB image.

45 new bundle CPU cases compare three topologies, three solvers, CFG/NAG and two
image rows to independent simultaneous projection injection, including overlapping
windows and per-projection weights. They also cover zero/no-op and malformed
options. Actual generation cases cover two RGB/RGBA controls, all three solvers,
txt2img/img2img/inpaint, exact known pixels, decoded-image identity, repeated
artifact reuse, missing masks and failure cleanup. These are tiny CPU receipts,
not official-weight GPU residency or network endpoint acceptance.

Actual generation new CPU cases:24. Final related regression:524 passed,
terminal exit0, covering bundles, generation, independent network/gradient hooks,
manager/artifacts, controlled sampling/trainer, shared staging and hybrid init.
Changed backend files compile and real imports keep CUDA uninitialized. Host TEMP
log: `iris-control-generation-final524.txt`. No physical GPU acceptance is claimed.

Frontend static review found `ControlNetConfig.layer_weights` currently typed as
`{down,mid,up}`, whereas native control uses exact projection names; existing
LLLite info hides layers. These are concrete remaining UI/type contracts. No
frontend source change or owner build/type-check is claimed in this receipt.

Public capability remains disabled pending OpenAPI/intake defaults and error
contracts, shared preprocessing, native layer-info/UI controls and owner/GPU
acceptance. Training runner and standard native control are separate pending
work. The 385-option public census remains unchanged, including20 unassessed
control-training rows. Main7d24f293 was inspected read-only; no new Iris/U-Net
structural delta or tracked working change was available.

## Public control information and native layer editor (2026-10-10)

The existing `/controlnets/{controlnet_path}/info` router now reports validated
native Iris projection names, `architecture`, `input_channels`, and
`supports_layer_weights`. Native inspection runs once on headers without loading
payload values or creating CUDA state. Missing paths or malformed native headers
return the existing200 error shape with `exists:false`, empty layers, null native
metadata and disabled weights. Legacy standard/LLLite and directory information
retain their layer semantics. OpenAPI now describes the actual response fields;
the previously advertised but absent type/size/hash fields were removed.

Frontend `ControlNetConfig.layer_weights` accepts a projection-name map. The native
editor lists exact names with numeric inputs, full-name titles/accessibility labels,
finite negative/positive values, deletion of an explicit weight and a reset to
inherited weights. RGB/RGBA-known-mask requirements appear next to the editor.
Legacy standard controls retain the graph; legacy LLLite keeps weights disabled.
Model changes clear inherited projection keys unless the caller supplies new
weights. Metadata is refreshed for the layer reader; errors remain visible and
failed lookups are not cached. Effect cleanup discards late/unmounted responses,
and the model badge checks the current selection before applying async results.

16 new in-process ASGI HTTP cases exercise the actually registered info router:
three topologies and RGB/mask, missing/bad headers, legacy SD/LLLite/directory,
encoded nested/absolute paths and nonfinite payloads (header discovery succeeds;
actual loading refuses). Assertions use the checked-in OpenAPI required fields,
property types and nullability. This is router/HTTP acceptance, not production
middleware/authentication or a running-server receipt.

Final related CPU regression:138 passed, terminal exit0. Changed API routes
compile and real imports keep CUDA uninitialized. Host TEMP log:
`iris-control-info-final138.txt`. Frontend Node log:
`iris-control-info-ui-final.txt` (10 passed).

10 Node component cases execute the extracted native layer component with a
synthetic hook/JSX harness, using the repository's existing test style. They cover
native names/inputs/reset, legacy graph/LLLite, errors, stale responses, unmount
and empty selection. They are not a real-browser/React renderer acceptance or an
owner frontend build/type-check. Static review covers API types, optional new
fields for older hosts, model-change/reset paths and async/error handling.

Public generation capability remains disabled until request intake/defaults,
preprocessing, mask/output contracts and official-weight/owner acceptance are
complete. Training runner and standard control are also still pending. All20
control-training rows remain unassessed; the385-option census is unchanged.

## Canonical control inputs and shared preprocessing (2026-10-10)

`CONTROLNET_ITEM_DEFAULTS` owns one base control entry. `ControlNetConfig`, the
schema generation-defaults response (`controlnet_item`), shared image decoding,
Iris request preparation and frontend creation consume it. The shared decoder's
previous omitted end bound1 now resolves to1000, matching the existing API/UI
scale. Explicit values remain explicit. OpenAPI documents returned defaults and
optional request fields separately; a minimal request only requires model_path
and its condition source. Frontend creation waits for schema defaults and owns
its projection-weight map.

Native image API decoding validates primitive types, finite strength/weights,
strength-times-weight overflow, ordered integer bounds, flags and unsupported
text/style/reference semantics. Bad native declarations/base64/images raise422;
legacy image-decode skipping stays intact. Request preparation also validates
manually supplied controls and can decode direct base64. Raw caller objects are
not mutated. Both decoder and request resolver reject empty non-array shapes.

Iris uses a request-scoped instance of the shared preprocessor implementation.
Explicit or auto-detected enabled processors run on RGB; source alpha is preserved
and resized to the returned geometry. Disabled preprocessing consumes the supplied
image. Strict native dispatch validates names and propagates optional-detector
import/runtime failures instead of returning grayscale/original placeholders.
The existing legacy preview/fallback behavior is unchanged. Actual learned-detector
weights/device acceptance and preview option transport are still pending.

61 new bounded CPU cases cover schema HTTP/Pydantic/OpenAPI agreement, dynamic
central defaults, malformed numeric/range/flag/image inputs, real Canny/invert/
binary/threshold on RGB/RGBA, disabled/auto selection, eight learned-detector
dependency-failure families and runtime failure. Six minimal decode/preprocess
requests reach actual Iris generation across both channel formats and all three
samplers, preserving seed, shared CPU RNG and CPU control placement. This does
not establish complete generation-endpoint/job or middleware/auth acceptance.

Four cases execute the actual image-handler exception boundaries around native
input failures. `APIError` preserves422 and code `iris_control_invalid`, invokes
failure cleanup and attaches generation identity; it is not wrapped as500. The
boundary cases use stub status/identity side effects and do not replace complete
HTTP/job acceptance.

Final related CPU regression:249 passed, terminal exit0. All seven changed
backend files compile and real imports keep CUDA uninitialized. Node regression:
16 passed (six defaults/add cases plus ten editor cases). Host TEMP logs:
`iris-control-inputs-final249.txt` and `iris-control-inputs-ui.txt`.

Six new Node cases cover schema-only creation, optional fields, owned weight maps
and the actual selector add callback; the related native editor cases remain in
scope. Owner frontend build/type-check and real-browser acceptance are pending.
The public generation capability remains disabled until generation-job HTTP,
input-image reuse, preprocessing-option/preview, output/mask and official-weight
acceptance are finished. Training runner/standard control and all20 unassessed
control-training rows remain pending; the385-option census is unchanged.

## Required next gates

- Extend the private attention bindings to retained-token routing, shared-base
  lifecycle, packed bases, compile/offload combinations and physical GPU acceptance.
- Native trainer selection is connected in the real runner with bounded CPU receipts;
  complete full worker/HTTP, learned preprocessing/device and public optimizer/RNG/dataset continuation
  acceptance on nontrivial datasets and official weights, including strict policy
  for missing/corrupt optimizer/state sidecars (artifact-only restore is not a
  full continuation receipt).
- Implement the standard native control branch and assess copy/random/pretrained
  initialization; refuse SD15/SDXL or mismatched Iris payloads before mutation.
- Extend the connected shared-processor/cache resize path to aligned crop and
  online exposures. Reuse deterministic outpaint crop
  and feather planners where their semantics match native RGB.
- Verify public map/planner construction against the implemented full-frame RGB
  weighted objective; extend reduction and seam accounting to partitioned control.
- Finish generation-endpoint/job HTTP acceptance; input-image reuse and
  preprocessing option/preview transport have bounded CPU receipts. Verify owner native layer-info/UI operations
  and mask/outpaint API condition contracts
  and official-weight device residency for the connected native generation session.
- Verify actual Full control/LLLite MNT/GAS, optimizer/artifact continuation,
  packed frozen bases, auxiliary/memory combinations and owner/GPU acceptance.

This list preserves the original integration objective. A private zero residual
or passing layout test does not satisfy the public control-training requirement.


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
Reference style transfer remains unsupported. Existing selector badges, native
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


## Native Control region training

Standard/LLLite now enter the shared native region backward path. A full-canvas
condition field supplies aligned regional trunk/PiT tokens; its encoder graph is
shared across sequential regions. Both the frozen base and Standard branch honor
the partition checkpoint depth and restore their prior policies. Null-teacher
prediction receives the same Control context. Native Full/LoRA behavior remains
unchanged.

Core losses use the full-image mask mean when normalization is enabled. Applying
each core's own mask mean would change the objective when mask coverage differs.
Ring-weighted masks and cross-region outpaint seam gradients are supported.
Positive seam weights use full-canvas RGB derivatives and replay each region
forward; zero retains the ordinary single-forward regional path. Samples remain
full-frame. Existing partition incompatibilities (fused backward, Block Swap,
REPA, TREAD, stochastic depth, folded BlockSkip and auxiliary crop loss) remain.

The independent CPU oracle stitches every regional prediction into one full
image, then compares loss, every Control parameter gradient, text/condition input
gradients and frozen-base ownership with sequential backward. It covers Standard/
LLLite, 2/4 cores, normalized/unnormalized maps and checkpoint ON/OFF. Actual
trainer fixtures exercise preprocessor/outpaint, MNT2/GAS2, guidance ON/OFF,
updated weights, per-step samples, saved-state restoration and continuation.
Canonical/legacy API request-YAML-runner construction and update also pass.
Official-weight GPU memory/quality and owner frontend build remain pending.
See iris_3b_control_partition_test.py and the latest receipt below.


Final receipt: TEMP/iris-control-partition-acceptance-final2.txt,233 passing
backend cases (36 new Control region cases plus related native Full/LoRA/global/
guidance and Control regressions). Five changed production modules, including
api.routes, compile/import with CUDA untouched. The region/swap/group Pydantic
field descriptions match OpenAPI, and their defaults match TRAINING_DEFAULTS.
Related frontend suites40 passed (TEMP/iris-control-partition-ui.txt). Static UI
review confirms shared option serialization/defaults and available Iris controls;
no new state/cancellation path was introduced. Owner build/type-check remains
pending. The385-row census write/check passes with unchanged bounded status counts.


## Cross-region outpaint seam gradients

Positive seam weights now include known/generate boundary pairs across regional
cores. A graph-free regional pass produces the stitched RGB canvas. The native
full-image objective differentiates an RGB leaf; its already-scaled derivative is
then replayed through one regional model graph at a time. This also preserves the
direct target/reconstruction input derivatives. Each region restores its original
Torch RNG state, and final RNG/checkpoint policies restore on replay exceptions.
Zero seam weight retains the existing single-forward region path. This computes
the full-canvas loss of regional predictions, not full-frame attention.

The extra pass trades forward time and full RGB output/gradient storage for
avoiding simultaneous retention of every region's model graph. CUDA peak-memory
and timing have not been measured. CPU acceptance compares full stitched-image
loss and all Control/text/condition gradients for Standard/LLLite, 2/4 regions,
normalization and checkpoint ON/OFF, seam OFF/ON. Four additional INT8 ConvRot
base cases verify the positive-seam gradients. Randomized forwards with a CPU
16x scaler oracle verify image-input gradients, a single scaling application,
no-grad/grad pass order, exact final RNG and exception restoration. This is not
physical CUDA GradScaler acceptance.

Actual native Control training uses positive seam weights with MNT2/GAS2,
guidance ON/OFF, samples, updated artifacts, restore and continuation. Canonical/
legacy public request-YAML-runner paths also accept positive seams. UI/OpenAPI
explain the added forward cost and retain central defaults. Owner build/type-check
and official-weight Control GPU acceptance remain pending.


Final receipts: related five-file regression252 passed (TEMP/
iris-control-partition-seam-acceptance.txt); final direct-autograd Control suite60
passed, including the four added packed-base cases (TEMP/
iris-control-seam-direct-backward-final.txt). The suites overlap in56 cases:
256 distinct bounded CPU cases. Frontend suites40 passed (TEMP/
iris-control-seam-ui.txt). Five production files compile/import with CUDA
untouched; Pydantic/OpenAPI descriptions and central defaults match. The385-row
census write/check passes. The final replay passes RGB derivatives directly to
autograd, avoiding an extra regional RGB product allocation. Static UI review
confirms the existing seam field, serialization and Iris option paths; owner
build/type-check/browser and physical CUDA acceptance remain pending.


## Online injected Control images

Native Standard/LLLite now admits the shared online collector when selected
processors can derive each injected image's condition. Outpaint already admits
own-source images; its RGB path now retains the injected source through target
and condition decoding. Previously the target consumed _danbooru_image_bytes,
so later conditioning tried to open the synthetic danbooru:// path. The retained
reference is per item; no compressed source is added to persistent dataset state.
Paired-only preprocessing with online injection and no selected processor is
refused before component loading. Static paired references keep priority.

RGBA flattening and full-source processor-before-resize semantics stay shared.
pre_generate caches new online sources on first use with the existing pixel/key
validation and atomic publication. Cache signatures include the changed provider
source; old entries are derived artifacts and are regenerated when needed.
Online dataset contents remain dynamic; exact restoration of a live collector's
queue is not claimed. The existing Control crop/geometry limits remain enforced.

CPU fixtures use the real collector header decode, bucket assignment and drain
with a mock network client. A non-square RGBA source checks target/generated-
condition alignment and outpaint known-region/mask weights, plus live/cached
processing, Standard/LLLite updates, samples after injection, saved-state restore,
continuation and collector shutdown under two text residency modes and two saved latent-mode recipes.
Public request-YAML-runner construction also verifies recipe propagation. Live
network, learned-detector and official-weight Control GPU acceptance remain open.
Frontend explains the selected-processor requirement and clears processors when
Iris switches to outpaint; legacy LLLite still selects Standard in outpaint.
Owner frontend build/type-check/browser acceptance remains pending.


Final receipt: TEMP/iris-control-online-images-regression-final.txt,130 passing
backend cases (29 new native Control online cases plus existing condition-cache,
Full/LoRA online and Control regressions). Frontend suites40 passed (TEMP/
iris-control-online-ui.txt). Four changed production modules compile/import with
CUDA untouched (TEMP/iris-control-online-import-final.txt); the two updated
Pydantic field descriptions/defaults match OpenAPI/TRAINING_DEFAULTS. The385-row
census write/check passes. Static frontend review confirms optional processor
serialization, recipe restoration, functional state updates for mode/processor
clearing, cancellation paths and the existing augmentation component. Owner
build/type-check/browser remains pending. Main HEAD7d24f293 was read only.


## Saved image-encoding recipe compatibility

Native Iris Control now accepts the saved `pre_encoded_cache` image encoding
mode, as Full/LoRA already do. BaseTrainer resolves every native Iris image
encoding recipe to on-the-fly RGB before cache setup. This is recipe
compatibility, not implementation of a VAE or an RGB disk cache. Generated
condition PNG caching remains an independent feature. Aligned resize/no-crop
Control requirements remain enforced. The generic SD1.5/SDXL outpaint VAE
center-crop cache refusal remains in place.

The actual online trainer matrix covers Standard/LLLite, generated live/cached
conditions/outpaint, two text residency modes and all three saved image encoding
modes, with non-square RGBA source alignment, updates, samples, save/restore and
continuation. Failing hooks prove that neither VAE disk cache setup nor latent
cache generation runs. Public request/YAML/runner construction preserves all
three requested recipe values; execution normalizes only the local image mode.
Legacy VAE constructor guard coverage uses a stubbed loaded base. This does not
accept physical CUDA, actual network downloads or exact online queue replay.


Saved-mode compatibility receipt:133 distinct backend passes (131 related
Control online/runner/trainer cases in TEMP/iris-control-cache-alias.txt and
two legacy VAE constructor guards in TEMP/iris-control-cache-alias-legacy.txt).
The online suite contains36 actual update/sample/save/resume recipe combinations,
12 public request/YAML/runner recipes and explicit invalid-online/legacy guards.
Related frontend suites40 passed (TEMP/iris-control-cache-alias-ui.txt). Three
production modules compile/import with CUDA untouched and both changed schema
descriptions/defaults match OpenAPI/TRAINING_DEFAULTS (TEMP/iris-control-cache-
alias-import.txt). The385-entry census write/check passes. Static frontend review
checks the existing optional string request field, restored-mode handling,
capability-driven latent UI visibility and the new native RGB compatibility
explanation; cancellation and operation paths are unchanged. Owner frontend
build/type-check/browser and physical GPU/live-network acceptance remain open.
Main HEAD7d24f293 was read only.


## Public capability and frontend configuration boundary

The served required-value table no longer pins native Control block swap or
optimizer groups to zero, or canonical/legacy region-training flags to false.
Those mechanisms have separate bounded CPU receipts above; obsolete pins caused
the frontend configuration adjustment effect to erase supported input. All three
saved image encoding modes are now admitted. Aligned resize/no-crop, TREAD-off
and compile-off requirements remain; runtime combination validation is still
authoritative. Removing a blanket UI pin does not accept every combination.

The new acceptance fixture calls GET /api/v1/schema/arch-capabilities through
ASGI, passes the actual response into frontend trainingRequiredValues and the
actual TrainingConfig useEffect callback, and exercises separate memory, native
region and legacy region profiles across the three image modes. Invalid geometry
and pending execution modes still adjust; YAML restoration, preserved recipes
and unloaded capabilities defer adjustment. Existing native update/save/resume,
packed memory and region-gradient tests independently verify execution. This
verifies state logic and public transport, not a rendered browser or owner build.


Public contract receipt:196 distinct related backend cases pass (TEMP/
iris-control-public-contract.txt), covering public runner construction, float
and packed Control memory, regional gradient/lifecycle and online image recipes.
The final cross-surface case passes again after adding OpenAPI example equality
(TEMP/iris-control-public-contract-final.txt); its subprocess verifies seven
frontend cases with zero skips against the actual served schema. Existing
Control frontend suites40 pass (TEMP/iris-control-public-contract-ui.txt), for47
distinct frontend cases. The changed capability module compiles/imports, and
schema_routes imports with CUDA untouched (TEMP/iris-control-public-contract-
import.txt). The385-row census write/check passes. Main HEAD7d24f293 was read
only. GPU utilization was63% at observation; these CPU receipts leave physical
Control GPU and owner build/type-check/browser acceptance pending.


## Exact native Control image geometry

Native Standard/LLLite now admit center crop, random crop and epoch-dynamic
crop augmentation. BaseTrainer records the PIL operations actually executed
on the target, including intermediate resize sizes and the chosen crop in
that resized coordinate system. The condition provider replays those operations
after full-source preprocessing or paired-source loading. It does not reconstruct
an integer original-image bounding box or draw a second random offset. Full-source
condition PNG caches remain independent of epoch crop selection.

Outpaint builds its known-region RGB and loss map from the exact transformed
target image, including injected image sources, rather than reopening and
resizing the original. Geometry and target-image references are consumed per
item and cleared on cleanup. A paired condition describes the same full viewport:
when an original-space crop needs a differently sized reference, it first scales
the reference to the target source size. A leading resize applies directly to
the reference, avoiding an unnecessary extra resample. This aligns coordinates,
not the semantic content of an incorrectly paired dataset.

Epoch-dynamic crops still require bucketing and use the existing seeded planner,
fall back when no valid crop is found, and use the existing resume crop fingerprint.
The generic SD1.5/SDXL outpaint resize/no-crop and VAE-cache restrictions remain.
Native Control TREAD and compilation remain refused. The public capability table
admits all three strategies and no longer forces crop augmentation off. UI help
distinguishes native Iris geometry from legacy SD requirements.

Bounded CPU evidence includes24 real Standard/LLLite lifecycle combinations
(center/random/epoch crops x paired/generated live/generated cached/outpaint),
12 public request/YAML/runner recipes, eight exact target-record cases with
small-image upscale and clamped crop boxes, three smaller-reference/priority/
invalid-output-size cases, and six legacy SD geometry guards. The pixel oracle
computes the PIL operations independently; it also checks frozen base weights,
Control updates, sample output and restored continuation. Crop options beyond
this fixture subset, physical CUDA and owner browser/build acceptance remain open.


Eight additional real-collector/mock-network fixtures exercise center/random
crops on injected non-square RGBA sources with Standard/LLLite generated-cache
and outpaint conditions, updates, samples and saved-state continuation. At that stage, newly
injected items did not receive the earlier epoch-local crop planner's CropSpec;
they follow the active bucket strategy. This is the shared queue boundary, not
proof of epoch crop augmentation on injected items or exact queue restoration.


Geometry receipt:260 distinct backend cases pass. The initial related seven-file
run had242 passes plus one OpenAPI YAML quoting failure (TEMP/iris-control-
geometry-regression.txt); the corrected public contract case passes in TEMP/
iris-control-geometry-contract-final.txt. Final geometry/cache cases68 pass
(TEMP/iris-control-geometry-final.txt), adding three smaller-reference cases;
six additional legacy guards pass (TEMP/iris-control-geometry-legacy.txt). The
final online suite59 passes, adding eight injected crop cases and rechecking
all51 existing online cases (TEMP/iris-control-geometry-online-final.txt).
Overlapping cases are counted once. Existing Control frontend cases42 pass
(TEMP/iris-control-geometry-ui.txt); the actual REST-schema subprocess checks
seven more with zero skips, for49 distinct frontend cases.

Seven production modules compile/import with CUDA untouched. Three Pydantic
descriptions/defaults match OpenAPI/TRAINING_DEFAULTS, and the public capability
example matches its authoritative table (TEMP/iris-control-geometry-import-
final.txt). The385-row census write/check passes. Static UI review covers
request types, optional field serialization, bucketing-gated crop enablement,
restored recipes, native/legacy help, state adjustment and unchanged cancellation
paths. Owner build/type-check/browser and physical GPU/live-network acceptance
remain pending. Main HEAD7d24f293 was read only.


## Epoch crop planning at image injection

Newly collected Iris image sources now receive the current epoch's CropSpec
when drained into training, using the existing configured planner seed and
danbooru://post identity. Header dimensions come from compressed bytes without
a full pixel decode. Target dimensions and CropSpec are attached to cloned
items; compressed payloads and captions remain intact. Known unfit dimensions
are excluded. Items are grouped by resulting dimensions before text prefetch,
so a single collector drain can produce multiple homogeneous training batches.
Non-Iris and crop-disabled runs retain the original drained batch.

This applies to native Iris Full/LoRA and Control. The target encoder consumes
the per-item CropSpec, and Control's exact transform replay/outpaint RGB path
remains responsible for condition alignment. Progress uses the post-splice
training batches; collector total_injected_batches remains its original drain
metric and can differ from the number of shape-split training batches. Native
frontend augmentation help and the public crop description explain planning
at injection. No parameter, default or checkpoint format is added.

Bounded CPU evidence covers two Full/LoRA source-crop forwarding fixtures, four
Standard/LLLite generated-cache/outpaint injection crop lifecycles, four multi-
item Control lifecycles whose drains actually split into different target
shapes, and real-planner grouping/epoch/exclusion/payload preservation. Control
cases check independent target/condition pixels, updates, frozen bases, samples,
saved-state restore and continuation. Live network, exact asynchronous queue
restoration, physical GPU and owner browser/build acceptance remain pending.


Injected epoch crop receipt:110 distinct related backend cases pass. The online
Control/Full/LoRA plus real-planner suite109 passes (TEMP/iris-injected-epoch-
crops-regression.txt); four actual multi-item split assertions pass again in
TEMP/iris-injected-epoch-crops-split-final.txt. The public schema contract case
passes separately (TEMP/iris-injected-epoch-crops-contract.txt), exercising seven
frontend cases with zero skips. Existing Control frontend cases42 pass (TEMP/
iris-injected-epoch-crops-ui.txt), for49 distinct frontend cases.

Three production modules compile/import with CUDA untouched, and the changed
crop description/default match OpenAPI/TRAINING_DEFAULTS (TEMP/iris-injected-
epoch-crops-import.txt). The385-row census write/check passes. Static frontend
review confirms the existing bucketing-gated crop flag, restored config handling,
optional request types and the updated augmentation notice; cancellation paths
are unchanged. Owner build/type-check/browser, physical CUDA and live network
remain open. Main HEAD7d24f293 and status were read only; no tracked main edits
were present.

Native Control TREAD now routes the same sorted image-token subset in the frozen
base, Standard private branch and LLLite condition features. The sparse trunk
outputs scatter back to the full patch grid before PiT; text tokens remain
complete. Full-grid sampling and saved-state/RNG continuation are CPU verified.
Native float/INT8 ConvRot output and all-Control-gradient oracles cover dual,
single and combined spans with checkpointing off/on. Public request/YAML/runner
and capability-driven UI keep TREAD enabled for Iris Control.

Zero/rounded-zero, eval and no-grad Control paths retain full-grid outputs and
consume no routing RNG. Shared indices must be sorted, unique, correctly sized
and on the token device. Native topology is required; residual/hybrid, Block
Swap and regional-training combinations remain pre-load refusals. Folded
BlockSkip, Control compilation and stochastic-depth integration remain separate
work. Physical Control GPU, quality/memory and owner UI acceptance remain open.
See `backend/tests/iris_3b_control_token_routing_test.py` and the385-row census.

Control TREAD receipt:595 distinct related backend cases pass. The native
routing/Control branch/projection/trainer/public-runner/capability regression
suite290 passes (TEMP/iris-control-tread-regression.txt). The307-case sampling/
bundle/zero-route suite passes (TEMP/iris-control-tread-sampling.txt), with two
zero-route cases overlapping the first corpus. Those cases additionally check
rounded-zero and zero ratios after the final fixture edit.

Frontend Control tests49 pass (TEMP/iris-control-tread-ui-final.txt); the served
ASGI capability contract runs seven additional frontend cases with zero skips,
for56 distinct frontend cases. Static review confirms existing optional API
fields/schema defaults, Control-specific visibility, checked-value persistence,
restored/deferred config handling and existing error/cancellation paths. Owner
build/type-check/browser acceptance is separate and remains pending.

Six changed production modules compile and import without CUDA initialization;
four TREAD defaults/descriptions and the adapted DiT provenance hash match
(TEMP/iris-control-tread-import.txt). The385-row census write/check passes.
Main7d24f293 was inspected read-only and has no tracked owner edits to incorporate.
Official-weight Control GPU and quality/memory acceptance remain open.

Native Standard/LLLite Control stochastic depth now activates on its frozen
eval-mode base under a training Control context and autograd. One validated
trunk drop mask is shared with Standard's independent branch; executed block
deltas use the same inverted keep scaling on both image/text streams. PiT always
executes. TREAD-routed and protected trunk blocks cannot be dropped, and sampling
uses the complete network.

Independent identity/scaled-block references cover dual/single/both skips,
protected blocks and TREAD exclusion, FP32/INT8 ConvRot, checkpoint none/full,
outputs and every Control/condition/text gradient. Actual paired/outpaint CPU
updates, full-network samples, saved-state/RNG continuation and optimizer
counters pass for Standard/LLLite, with/without TREAD, including MNT2/GAS2.
Zero, full protection, eval and no-grad paths are exact without dropout RNG.
Invalid shared state refuses before Standard branch execution; invalid rate/
bounds and Block Swap/folded/region/configured-or-inherited residual topology
combinations refuse before component loading.

The public request/YAML/runner retains the stochastic-depth recipe and the Iris
Control UI exposes it using the existing schema defaults. Residual/hybrid,
Block Swap and regional combinations remain unavailable; folded Control
BlockSkip and compilation remain separate work. Official-weight Control GPU,
speed/memory, quality and owner browser/build/type-check acceptance remain open.
See `backend/tests/iris_3b_control_stochastic_depth_test.py` and the385-row census.

Control stochastic-depth receipt:327 distinct related backend cases pass across
two receipts. The corpus in TEMP/iris-control-depth-final.txt passes323 cases;
four MNT2/GAS2 fixtures initially expected the wrong scheduled-sample step name.
The corrected four pass in TEMP/iris-control-depth-mnt.txt, including actual
saved MNT/GAS metadata, dropout/routing RNG suffix and optimizer counters.
MNT sampling uses the first interval step in its window; no trainer change to
that established scheduling behavior was required.

Frontend tests55 pass (TEMP/iris-control-depth-ui.txt), plus seven served ASGI
capability contract cases with zero skips, for62 distinct frontend cases.
Static review checks Control visibility, schema/default-driven numeric inputs,
optional API fields, restored/deferred recipe retention, error/cancellation and
unavailable-combination help. Owner build/type-check/browser remain separate.
Five changed production modules compile/import with CUDA untouched; three
stochastic-depth defaults/descriptions and the DiT provenance hash match (TEMP/
iris-control-depth-import.txt). Main7d24f293 was inspected read-only; no tracked
owner edits were present to incorporate.

Native Standard/LLLite Control now accepts folded BlockSkip. Its complete
controlled no-grad pass preserves the forward values and full-pass RNG;
middle-only replay shares the same base/Standard spans and uses identity
prefix/suffix gradient bridges. Standard exports every declared image-block
output during the full pass, then replaces middle captures with trainable
replay outputs. PiT and sampling retain complete native execution. Skipped
Control parameters remain optimizer-owned and receive no gradients.

Independent identity-Jacobian hooks verify outputs and every Control/condition/
text gradient across five front/back pairs, FP32/INT8 ConvRot and checkpoint
off/on. Synthetic stochastic Control projections additionally verify replayed
mask/output/RNG consistency. Actual paired/outpaint Standard/LLLite runs update
the middle, preserve skipped Control weights and frozen base bits, sample every
block, and save/latest-resume with equal input/RNG suffix, Control weights and
optimizer counters. MNT2/GAS2 and packed-base continuation are also verified.

Public request/YAML/runner and the served capability contract expose the native
Iris Control recipe; frontend defaults and numeric inputs remain schema-owned.
Zero spans/eval/no-grad retain exact outputs. Invalid spans/integers and
TREAD/stochastic/Block Swap/region/configured-or-inherited residual combinations
refuse before component loading. Generic Control trainers and non-Iris Control
capabilities remain refused. Iris ReLoRA remains refused. Control compilation is
still separate work.

Folded Control receipt:294 related backend cases pass in TEMP/iris-control-
folded-final.txt. The new Control file has111 cases; the corpus also includes
native Full/LoRA folding, existing native Control lifecycle/projection and
public capability regressions. Earlier80-case independent oracles and170-case
native/Control lifecycle receipts passed before the final input-suffix/gate
fixtures were added.

Frontend cases61 pass (TEMP/iris-control-folded-ui.txt), plus seven served ASGI
capability contract cases with zero skips, for68 distinct frontend cases. Static
review verifies Control-only visibility, central defaults, numeric/toggle API
fields, restored/deferred recipe retention, existing error/cancellation paths
and unavailable-combination help. Owner build/type-check/browser remain pending.
Eight changed production modules compile/import without CUDA initialization;
folded defaults/description/capability and DiT provenance checks pass (TEMP/
iris-control-folded-import.txt). The385-row census is updated. Main7d24f293 has
no tracked new owner edits to incorporate. The GPU observation was16129/49140MiB
at100% utilization; this work performed no GPU allocation. Official-weight
Control GPU, activation-memory/speed/quality acceptance remain pending.
