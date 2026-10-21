# MOSS mean/detail phase regions

This ports the mean/detail region mechanism from main `152392c9d` to MOSS's
joint image/caption stream. It does not yet port packed/CNN attention operator
replacement. A native block still runs at the full fine image grid.

The original generic Parent refusal below is superseded for MOSS 2D image
grids by [Parent phase acceptance](MOSS_IMAGE_PARENT_PHASE_2026_10.md).
Other Parent ports and the remaining refusals are unchanged.

## Public operation

The existing depth conversion preview/job accepts `phase_regions: ["middle"]`.
Select existing independent 2x2 regions in an installed residual or hybrid U-Net.
The list defaults to empty in `DEPTH_CONVERSION_DEFAULTS`; preview, job, typed
client, conversion editor and OpenAPI carry the same field. The schema response
reports `phase_region_architectures`. Conversion validates disjoint fit/holdout
prompts, uses native prediction acceptance and publishes a separate artifact.
With a local fitting scope, only the new input gates are calibrated; the existing
native blocks remain frozen. Layer edits continue to remap structural gate IDs.

Alternatively configure a full training run with an explicit `dit_rewiring_spec`
containing `phase_regions`. Full training learns the input gates. Equipped
checkpoint inheritance for LoRA/ReLoRA/Control keeps those source gates frozen;
fresh phase configuration requires Full because adapter exports do not carry
new phase-gate payloads. Teacher replay, generic Parent IO, nested phase regions
and compressed-skip encoder replay remain refused by the shared contract.

## Joint stream and initialization

The shared Haar transform keeps the pooled mean and three independent image
detail coefficients per 2x2 group. Each native phase block receives the repeated
current mean plus `tanh(input_gate) * image_detail`. Input gates start at zero.
Residual detail updates accumulate in FP32; learned hybrid boundaries, local
modules, compressed skips and adaptive detail gates operate on the original
mean grid. The exit restores the original fine bypass plus mean and detail
updates. RoPE repeats the existing parent image positions, retaining caption
positions and partition coordinates.

Native depth conversion retains its floating-source requirement; existing INT8
sources require a materialized Full export before that conversion. Equipped
INT8 ConvRot phase generation/reload is tested separately.

MOSS has joint caption/image attention. Repeating image positions fourfold
without caption replication changes the softmax measure and the pretrained
mean prediction. The MOSS block callback temporarily repeats every caption
position fourfold as well, then averages its four output copies. Both image and
caption keys therefore have the same multiplicity. Ragged caption masks are
resolved by native per-image selection; NAG's positive/negative lengths scale
with the temporary caption copies. No attention bias or backend override is
needed. A negative test removes this compensation and detects a changed result.

TREAD subsets are selected after caption replication and restored before caption
aggregation. Checkpoint callbacks retain explicit arguments and the fine grid.
The existing LoRA, Control, SLG, NAG and block-swap calls remain native. CPU
transfer simulation tests are distinct from physical CUDA transfer acceptance.
Control uses the phase fine-image grid; preservation against a pooled Control
teacher is not claimed.

## Storage, export and cost

Phase input gains are strict structural state. Native load rejects missing,
wrong-shaped or nonfinite gains; Full export and frozen/quantized loading keep
them precise. Structure transitions classify and remove/remap this branch
explicitly. A depth edit preserves surviving gates and zero-initializes inserted
gates. Native hybrid teacher initialization also exports all phase gates in the
copy-through Anima and MOSS paths, including packed MOSS sources; the teacher
itself remains the unchanged native source and is restored after calibration. Full pending-boundary continuation includes gate gradients, optimizer
ownership and EMA through the existing named-state machinery. Native teacher
calibration is distinct from the refused per-forward teacher replay mechanism.

Preview and checkpoint policy count fine-grid native blocks. Hybrid activation
inventory distinguishes original coarse compressed skips/mean inputs from the
fine bypass and both initial/live Haar detail coefficients. This logical forward
inventory excludes autograd and temporary attention/caption copies. Actual FFN,
attention and caption work grows over the former pooled stream. No speed or
memory improvement is claimed.

## Acceptance

Latest-result acceptance covers **392 distinct CPU cases**, including **38 phase
cases**. The full run recorded 325 passed and one strict Qwen CPU reload mismatch;
after normalizing CPU parameter storage, the targeted 48-case supplement passed. The subsequent native teacher/export
acceptance passed all 100 cases, including plain/packed MOSS and Anima phase
exports. An initial save-time validation signature mismatch was corrected; its
failed-run evidence remains recorded.
All failed full-run logs remain in the receipt. No tolerance was relaxed: Qwen
weights and predictions are checked exactly, including three repeated seeds.
The new metadata field changed safetensors storage alignment, which can change
CPU reduction order. The existing MOSS loader already handles that sensitivity.
Frontend contracts: **37 passed**; final type-check and production build: **exit 0**.
The training census stays byte-identical at 410 top-level / 450 expanded rows.

Machine-readable results are in `data/moss_phase_region_cpu_2026-10.json`.
CPU verification includes real imports and py_compile, independent Haar checks,
FP32/BF16/FP16 initialization and strict reload, trained hybrid boundaries,
Full training/EMA/pending-boundary continuation, native conversion/holdout
fitting/publication, gate remapping and selected generation compositions.
Physical GPU quality, speed/memory, official-weight acceptance and browser
operation remain pending. Packed attention and phase CNN conversion require a
separate MOSS operator port. Parent and nested phase combinations remain outside
the accepted shared contract.
