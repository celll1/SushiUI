# MOSS spatial attention operators

The dedicated MOSS branch ports the spatial operator recipe inspected in main
`152392c9d1119d253b3499a1ffc17fec346b9251` to MOSS's image-first joint stream.
The public depth API accepts `replace` entries with `block`, `kind`, `factor`
and `rank`; values omitted by clients come from `param_defaults.py`.
Only MOSS is advertised for operator replacement in this branch.

## Native contract

`packed_attention` groups image queries and image K/V by spatial phase while
retaining all caption K/V. Caption queries retain dense joint attention.
The depthwise/local, low-rank and global residual start at zero for this kind.
In mean/detail regions the image-side packed attention removes redundant
caption copies so zero phase gains preserve the former pooled joint measure
at factor two. Caption-query computation still sees all copies and images.

`cnn_attention` replaces image/image attention with a local depthwise 3x3,
low-rank nonlinear correction and global mean term, adding image/caption
attention. `phase_cnn_attention` applies that convolution on separate complete
phase grids. Both retain dense caption updates and native Q/K/V/O projections,
q/k norms, modulation, RoPE and FFNs. CNN is an approximate replacement.

The output projection can receive bounded ridge initialization using teacher
and student calls in matching image/caption coordinates (`operator_linear`).
Neighbor repair on replacement-only plans fits attention parameters; FFNs
stay frozen. Explicit all-block repair and layer-removal repair keep their
existing broader ownership. Holdout prompts remain separate and must pass
the configured native prediction error threshold before publication.

## Persistence and boundaries

Canonical hashed operator metadata binds architecture, block count, kind,
factor and requested rank. Strict native load retains operator tensors and
rejects damaged, nonfinite or undeclared state. Depth edits remap surviving
operators and inserted donors; explicit operator reconfiguration gives the
operator parameters fresh optimizer ownership. Resume recipes include the
actual installed operator declarations. Declared LoRA/Control artifacts
require the matching converted base; undeclared legacy native adapters keep
shape-compatible projection compatibility.

Native depth conversion still requires a dense floating source. A packed
source must first use the existing materialized Full export. Ordinary
checkpoint loading restores operator modules before ConvRot substitution.
Full training owns operator weights; LoRA/ReLoRA/Control inherit frozen ones.
Active TREAD and reference-style injection are explicitly refused. Query
chunking keeps complete K/V; phase CNN requires complete physical grids,
including U-Net/Parent scaling and partition origins. Mean/detail's existing
Parent/nesting/replay refusals still apply.

CPU fixture results, regressions and UI checks are recorded in the companion
`data/moss_operator_cpu_2026-10.json`. These are implementation checks, not
acceptance of official-weight image quality, CUDA transfer, memory or speed.
Browser operation, Regional Attention and Boundary Determinism Relaxation
remain pending. The running main checkout and its servers were not changed.

## CPU verification receipt

The latest result for each of **313 distinct CPU cases** passes, including
**45 new operator cases**. This is an aggregate of four recorded runs, not a
single clean invocation. The first broad run found 115 regressions because
new grid kwargs were rejected by the existing depth path; the 175 passing
cases in the next run verify that repair. Eight new training cases then
exposed the native zero query-chunk sentinel; all pass after matching that
contract. Three final ConvRot cases needed a corrected fixture import. The
last 76-case run passes all operator cases and native/loader regressions.

The runner compiles changed Python files and imports real API, trainer and
Control modules with only CUDA initialization triggers stubbed. It asserts
CUDA remains uninitialized. Full/EMA pending continuation, frozen operator
inheritance in LoRA/ReLoRA/Control, declaration binding, real ConvRot conversion
and reload, independent NumPy attention/CNN recipes, BF16 phase measure,
public worker owner restoration, query chunks, CPU AOT and host-backed
streaming with LoRA/Control/NAG are exercised. Quantization now preserves
source structural metadata; the operator and phase tensors survive unchanged.

Frontend source review covers types, schema-owned defaults, preview/start,
cancellation, error and stale async responses. **38 contract tests**, isolated
type-check and production build pass (exit 0). Browser operation was not run.
The **410 top-level / 450 expanded training-default assessments** are unchanged.
