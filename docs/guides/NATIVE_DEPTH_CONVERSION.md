# Native layer addition and removal

`backend/core/depth/` changes native block count or selected block operators while retaining the codec,
latent format, patching and hidden width. This is an offline conversion into
a separate candidate, not an in-place edit to a running training model.

## Supported contracts

| Port | Native block list | Count field | Identity initialization |
|---|---|---|---|
| Anima | `blocks` | `num_blocks` | Zero self/cross-attention and MLP output projections. |
| Qwen-Image 2.1 | `transformer_blocks` | `num_layers` | Zero attention and image MLP output projections. |
| Ming-Image 0.1 | `layers` | `n_layers` | Zero attention and FFN output projections. |
| Z-Image | `layers` | `n_layers` | Zero attention and FFN output projections. |
| Krea2 | `transformer_blocks` | `num_layers` | Zero attention and FFN output projections. |

The ports cover the main image denoiser stream. They do not edit text encoders,
Ming/Z-Image input refiners, or native multi-stream/video/audio networks.
Unsupported architectures fail explicitly. Native CNN U-Nets need a dedicated
port; equal tensor sizes alone do not establish a compatible residual contract.

Residual U-Net and hybrid/SDXL-like topologies on these ports retain their
spatial modules. Edits stay within a contiguous stage contract. Region
boundaries and stream counts are remapped, and topology hashes are recomputed.
Hybrid refiners on removed blocks remain attached to a compatible surviving
block in the same stage. Skip endpoints are protected; deleting one requires
an explicit preceding topology edit. A stage must retain an original block.

Plain native streams can retain as few as one block. This is a structural
lower bound, not a claim that one block can preserve a trained model's function.
Streams too shallow to contain a valid U-Net interval have no initial U-Net spec.

Runtime adapters, live gradients, block offload, compiled wrappers, reference
style state and inference skip/cache state must be inactive. Anima per-block
absolute position injection is refused. Source DiT weights must be floating.
Packed conditioner assets in a Ming package remain supported and unchanged.

## Editing layers

The training configuration's U-Net editor contains **層の追加・削除**. Load the
matching source as the generation model and stop training before execution.
Preview checks the loaded native graph without GPU execution. Start reserves
the model lifecycle gate; another generation, training or mutation cannot overlap.
The panel exposes the full conversion recipe as JSON using server-provided defaults.

Indices always refer to the original block list:

```json
{
  "remove": [12],
  "insert": [{"before": 20, "donor": 19, "count": 1}]
}
```

`before` is an original boundary; the source block count appends at the end.
The donor supplies native upstream weights and must share the insertion stage.
Only the added block's residual output projections are zeroed. Surviving blocks
keep their original order. At least one edit and one original survivor are required.

For residual blocks, zeroing the residual projections makes an insertion an
identity at initialization while allowing projection gradients. Copying a whole
trained block into the sequence is not an identity. In Anima, zeroing only local
AdaLN gates is insufficient because shared AdaLN gates are added to them.
Exact insertion equality is verified for supported configurations; it does not
promise identical stochastic training RNG consumption or useful new capacity
before further learning.

## Packed and convolutional block operators

`replace` selects original block indices without changing block count or the
external hidden grid. Anima and Krea2 ports are supported; other native depth
ports refuse replacements. Example:

```json
{"remove": [], "insert": [], "replace": [
  {"block": 3, "kind": "packed_attention", "factor": 2, "rank": 128}
]}
```

`packed_attention` rearranges each spatial factor-by-factor group into a phase
axis. The native Q/K normalization and positional transforms run before packing.
Each phase attends to the same phase in other groups using shared native weights;
a convolutional correction mixes nearby positions. Native FFN weights are shared
across phases without a dense factor-squared increase in FFN width. Since this
position-wise FFN commutes with packing, it executes in native position order to
avoid unnecessary hidden copies. Packing and
unpacking are reversible, but restricting cross-phase attention is approximate.
Ignoring text prefixes, the QK/AV arithmetic falls by factor-squared; projections
and FFNs remain approximately unchanged, and local processing adds work. It is
not a factor-squared whole-model speedup or activation-memory reduction.

`cnn_attention` replaces image self-attention with a depthwise 3x3 convolution,
a low-rank nonlinear pointwise correction and a learned global-mean contribution.
The native value/output projections, modulation, FFN and text conditioning remain.
Anima removes inactive Q/K projections and norms. Krea keeps native text-query
updates against the complete sequence and image-to-text attention; its image
interaction becomes convolutional. Text normalization/interactions are therefore
not claimed identical for image queries. This is a conditioned convolutional
replacement, not an algebraic rewrite of content-dependent global attention.

Both methods require `compensation: neighbor`. `operator_linear` first fits a
bounded ridge correction folded into the native attention output projection;
`linear_rank`, ridge, token limit and delta-norm cap apply. Local/global budgets
then distill the selected attention modules, leaving FFNs and other blocks frozen
unless `global_scope: all` is explicitly selected. The same disjoint-prompt,
native-prediction and student-rollout acceptance checks apply. No original
attention or teacher inference branch is saved. Calibration teachers receive the
same noisy state and conditions, not a teacher clean latent as model input.

The architecture-neutral implementation is `backend/core/block_ops/`. A new port
must provide native projections, a verified image grid, masking/position handling
and preserved condition/auxiliary updates. Capability refusal is preferable to
inferring these from tensor shapes. Anima currently accepts a single image frame;
reference-style injection, inference caches/routing and quantized artifacts are
refused. Krea supports a text-prefix/image-tail grid, including masked text keys
and grouped-query heads. Packing pads/masks incomplete groups and anchors phases
to explicit full-canvas origins; a tiled CNN still requires its receptive-field
halo and does not promise equality to full-canvas attention.

Checkpoint metadata declares operator kinds, indices, factor and rank with a
digest. Normal Anima/Krea loaders construct these modules before loading weights
and reject missing/mismatched operator state. Depth edits remap installed operator
indices. Unchanged named moments survive; discarded Q/K states are omitted, fitted
states reset by default, and new operator parameters start fresh. Anima's unchanged
training SplitLinear IO aliases are retained in named optimizer continuation.
Anima activation-dispatch signatures include the operator declaration; checkpoint
selection retains the actual block input/output grid rather than pretending that
packed FFN storage shrank with its attention sequence length.

The [block-operator audit](../audits/NATIVE_BLOCK_OPERATORS_20261020.md) records
full-weight Anima held-out generation, calibration limits and matched GPU
measurements. Its SDPA timings do not establish production FlashAttention speed.

## Removal and compensation

### Lossless region state

`phase_regions: ["middle"]` converts an existing independent 2x2 region into a
mean/detail stream. The shared runtime retains one mean and three independent
Haar detail coefficients per group. Native blocks execute on the full fine grid;
their detail input gains start at zero. The pretrained mean path, parent
positions, learned boundaries, local modules, adaptive detail gain and compressed
skips are retained. Detail inputs and new residual detail updates become
trainable without storing a teacher inference branch.

At initialization, ordinary or phase-packed attention sees repeated parent
means. Its output agrees with the original mean computation up to floating-point
kernel differences. CNN replacement still approximates content-dependent
attention and requires calibration. Mean-coordinate ridge fitting precedes
native end-to-end prediction fitting; local hidden fitting is bypassed because
the teacher and student internal grids differ. FFNs and unselected blocks remain
frozen under the default fitting scope; detail input gains are fitted.

`phase_cnn_attention` applies the shared CNN separately to each packed phase
grid. It differs from `cnn_attention`, whose convolution uses the native fine
spatial neighborhood. Example: set `phase_regions: ["middle"]` and select
`replace` entries for the desired subset of its blocks. Unselected blocks execute
ordinary fine-grid attention. All region states retain the fine positions,
regardless of how many attention operators are replaced.

The verified native port is Anima's image-only stream, including its specialized
parent lift and SDXL-like topology. Nested phase regions, generic parent IO,
joint text-prefix streams, teacher replay and compressed-skip encoder replay are
refused. Other operator/depth ports require an explicit region integration test
before advertising this capability. Phase gates are strict structural weights;
normal loaders restore them, and compatible depth edits remap their identities.

Packing reduces the attention pair work relative to fine native attention, not
the FFN or full hidden storage. Compared with the original pooled region, four
phase sequences do more work. FP32 detail accumulation and checkpoint boundaries
also consume memory. Preview and checkpoint selection report the actual fine
grid, not the shorter attention sequence. Measure speed and memory before adoption.

`compensation` selects `neighbor` (the existing local/end-to-end distillation),
`linear_fold` (analytical calibration), or `none` (uncompensated deletion).
The latter two do not use update counts, learning rate, or an optimizer. All
three still require disjoint held-out prompts and both prediction/rollout gates.

### Analytical folding

`linear_fold` supports Anima, Qwen-Image 2.1 and Krea2. Each contiguous removed
interval selects an immediately adjacent surviving block in the same stage,
preferring the preceding block. Hybrid refiner/skip boundaries and insertions
inside that interval are refused. Ming and Z-Image have nonlinear normalization
after their FFN output projections; this folding contract explicitly refuses
them rather than applying an invalid matrix merge.

By default `linear_following` also folds a compatible following surviving MLP.
This second solve consumes the already corrected student interval and matches
the teacher exit after that following block. It is another closed-form solve,
not iterative training. Disable it to retain only the first folded projection.

For the retained block's terminal projection output `z`, its channel gate `g`,
and the teacher interval exit `y`, the local corrected exit is
`student_exit + g * (z Q C)`. `Q` is an uncentered PCA basis of calibration projection
outputs; separate gated ridge systems solve columns of `C` in FP64 without
backpropagation. The target is the interval residual gap, normalized per example
by teacher hidden energy. No division by `g` occurs, including at zero gates.
The existing projection is rewritten as `W + (Q C)^T W`, and its existing bias
as `b + (Q C)^T b`. No new bias, module, hook or inference-side matrix is retained.
Only these folded tensors are marked fitted for optimizer/EMA continuity.

`linear_rank` controls the maximum PCA rank, `linear_ridge` is relative to each
gated Gram matrix's mean diagonal, and `linear_max_delta_norm` caps the spectral
norm of the additive transformation. `linear_tokens_per_example` bounds
deterministic token sampling. Calibration tensors and solver workspace are
bounded by `max_cache_bytes`. BF16 storage uses stochastic writeback by default.
These controls reduce numerical amplification; they do not guarantee generation
equality or make a conditional attention block globally linear. Teacher outputs
are offline targets, never inputs to the published model. Hidden matching,
held-out native predictions and complete student trajectories have distinct roles.

This is a gate-aware, rank-limited adaptation of linear block replacement,
not a claim to reproduce another paper's recipe. Background:
[ReplaceMe](https://arxiv.org/abs/2505.02819) and
[Ghosted Layers](https://arxiv.org/abs/2605.15491).

For example, set `"compensation": "linear_fold"`, `"local_updates": 0`,
`"global_updates": 0` in the conversion panel's JSON. `linear_following: true`
uses both compatible neighbors; `false` uses the first projection alone. The
default compensation method remains `neighbor`. Analytical calibration is a
data-based parameter estimate even though it uses no optimizer updates.

### Neighbor distillation

The converter reloads exact checkpoint tensors rather than fitting a copy of
inference-rounded weights. It freezes teacher, codec, TE, IO and spatial module
weights. Native forward inputs are collected from seeded pure-noise generations;
no teacher image or teacher clean latent is injected into the student forward.

For each removal, a compatible neighboring interval is compressed, for example
three original blocks into two retained blocks. Local fitting matches interval
exits at the same input and conditioning. It never matches layers merely because
their numeric indices coincide after deletion. Windows do not cross stage changes.
When a window contains additional hybrid refiner/skip execution, its local budget
uses end-to-end fitting instead of omitting those operations.

End-to-end fitting then adjusts compatible neighboring native blocks against fixed teacher
predictions, normalizing each example's loss by its teacher output energy so
large-output timesteps do not starve the clean end. It compares the model's
actual native return: clean sample, epsilon,
velocity or flow output as applicable. There is no singular conversion through
division by a clean-endpoint sigma. Positive and negative conditioning use the
actual sampler's native calls. Midway through global fitting, optional student
rollouts add student-generated states labeled by the fixed teacher. Held-out
prompts are never used in fitting.

The default `global_scope: local` keeps the remaining distant blocks frozen;
`all` permits fitting the full retained body. The official-weight probe showed
that fitting billions of parameters to a few trajectories can improve fit loss
while worsening held-out prompts. Full-body fitting requires broader calibration;
it is not the safe default for a short conversion.

The teacher can be offloaded during global fitting because teacher targets are
already captured. Student and teacher residency alternate when labeling new
rollout states. Local hidden caches and native calibration tensors are bounded.
The implementation still requires enough memory for the selected model and
native AdamW repair; this is not a low-memory full-model training replacement.
BF16 weights use FP32 AdamW moments and sequential FP32 updates with stochastic
BF16 writeback by default. FP16 source weights are promoted to FP32 before
fitting; mixed/native inference precision remains part of the comparison recipe.

The implementation uses direct interval compression followed by global fitting.
The proposed gradual-gate strategy is not the default: the preliminary CPU study
did not show an advantage from a fixed gate decay schedule. No removed layer or
teacher inference branch is stored in the final artifact.

## Acceptance and interpretation

The recipe separates fit and holdout prompts. It evaluates native prediction
RMS error relative to teacher output energy for each held-out prompt and the
observed early/middle/late trajectory strata. These strata use evaluation order,
not a claim that different architecture clocks have the same numeric sigma.
Student-generated held-out trajectories undergo the same prediction check after
fitting. Every observed stratum must pass `max_relative_rms` before publication.

This tolerance is a configurable numerical acceptance criterion. It does not
guarantee equal images, all-prompt generalization, or a universal removable layer
percentage. Review ordinary generation at multiple seeds, CFG scales, resolutions
and clean-endpoint detail before adopting a candidate. The saved record is
historical conversion evidence; subsequent fine-tuning can change its quality.

Failure or cancellation publishes no candidate. The original checkpoint is never
overwritten. Loaded component ownership is restored before the lifecycle gate is
released. The job does not select its result for generation or modify a run.
The panel's explicit result-selection button changes the training base selection.

## Artifacts and continuation

Outputs live in a new `.depth` container in the source parent or an explicit
existing `output_directory`. Native single files, or Qwen/Ming packages, and their
optional optimizer/EMA/state siblings are published together by an atomic directory
rename. Qwen packages reference unchanged TE/VAE assets; Ming packages copy owned
assets, separate VAE alignment, optional global adapter and training provenance.
Input paths and existing destinations are never overwritten.

Metadata carries source/target config and topology, original-to-target parameter
mapping, edits, fitted/fresh parameters, recipe, measurements and source digest.
The source digest is `named_files_sha256_v1`: native weight filenames and bytes,
plus external alignment weights where present. It is not the bare SHA256 of a
single file. Normal native loaders use the updated count/config and standard
weights; no conversion runtime is required.

Optional continuation requires matching training state JSON at an optimizer
boundary. Pending gradients, including Ming runtime gradients, are refused.
The output basename must contain `_step_<global_step>` so the normal resume path
can discover its matching sidecars.

Named optimizer entries and EMA values follow original parameter identity across
index shifts. The unique native owner prefix is inferred, or explicitly required
through `resume_prefix`. Removed entries are omitted, additions start fresh, and
unchanged entries retain their moments/step. By default, repaired block moments
and EMA entries reset to account for conversion fitting; `resume_reset_fitted`
allows explicit retention instead. Fused optimizer chunks retain their separate
ownership. Unnamed optimizer checkpoints are refused rather than paired by position.
Sidecars use `torch.load(weights_only=True)` without an unsafe fallback.
Obsolete structure-transition receipts are cleared so an old N/U-Net operation
cannot be applied again while resuming the depth-converted model.

## API and extending ports

- `GET /api/v1/schema/depth-conversion`: supported ports and recipe defaults.
- `POST /api/v1/models/depth/preview`: source-index edit validation.
- `POST /api/v1/models/depth/convert`: exclusive cancellable conversion job.
- `GET /api/v1/models/depth/convert`: latest job and diagnostics.
- `DELETE /api/v1/models/depth/convert/{job_id}`: cooperative cancellation.

API defaults live in `backend/api/param_defaults.py`; the contract is in
`openapi.yaml`. Direct Python callers can use `construct`, `fit` and `publish`
separately, supplying native examples and a prediction-call callback.

To add a port, declare its native block list, count field, local state argument
and verified identity output projections in `core/depth/ports.py`. Supply its
native config/topology owner and artifact format binding. Verify condition,
position, masking, auxiliary execution and native save/load behavior; do not
register a model by matching parameter shapes alone. Keep dtype forward/backward,
source immutability and strict reconstruction tests for the new port.

GPU smoke tests are opt-in through `SUSHI_DEPTH_GPU_SMOKE=1` and must run in a
separate process without CUDA stubs. Tests and limits are recorded in the
[depth conversion audit](../audits/NATIVE_DEPTH_CONVERSION_20261019.md).

Analytical folding smoke tests use `SUSHI_DEPTH_LINEAR_GPU=1` and
`backend/tests/depth_linear_test.py -k cuda` in a separate unstubbed process.
