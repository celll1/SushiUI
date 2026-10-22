# MOSS compact fine-state stages

The shared implementation from main `952861fda` is integrated with the MOSS
joint image/caption stream. Its Anima implementation and fitting-only best-state
selection remain available. This port preserves MOSS-specific depth history,
operator mappings, lifecycle release, private recipe filtering and explicit
RoPE token-axis handling rather than replacing those paths with main's versions.

The original Parent refusal below is superseded by the [2026-10-21 Parent
compact port](MOSS_IMAGE_PARENT_MULTISCALE_2026_10.md); other refusals remain.

## Execution and artifact contract

A disjoint, unnested 2x2 pooled interval retains its pretrained coarse DiT
blocks, caption updates and native FFN. A narrow full-grid dense ResNet evolves
image detail in parallel. Captions stay in the coarse joint stream; they are
never reshaped into a spatial fine tensor. The fine branch receives the actual
MOSS timestep embedding before block modulation, repeated for the NAG pair.
Coarse/fine feedback and entry-difference decoding follow the shared design.

Adding the branch to an existing pooled region preserves the initial prediction
exactly. A newly coarsened interval is approximate and needs calibration. Width
is bounded by native MOSS `dim`. Parent IO, nested/phase overlap, teacher replay
and compressed-skip replay retain explicit refusals from the shared design.

The existing depth preview/conversion API accepts `multiscale_regions`; it can
augment an existing interval or declare a new interval. Defaults live only in
`param_defaults.py`; OpenAPI, schema and editor transport are updated together.
The conversion editor explains fine/coarse cost and approximation boundaries.
Fitting-only best-state selection uses no public holdout prompts. Source weights,
model ownership and caller RNG survive offline jobs. Published MOSS history
reconstructs the exact requested compact conversion, including step-name maps
for subsequent depth edits and named optimizer remapping.

Fine tensors retain their recorded precision on native reload. Missing,
nonfinite and mismatched structural tensors refuse. INT8 ConvRot only replaces
eligible native projections; the fine branch remains floating. Full training
updates fine states; inherited LoRA/ReLoRA/Control use the equipped frozen fine
state. Fresh compact adapter configuration is refused; structural adapter
inference requires the equipped compact base topology, preventing reconstruction
of a trained branch from a fresh initializer.

## Verification

CPU tests cover FP32/BF16/FP16 initial identity, ragged captions, exact tensor
reload, fine/coarse geometry, gradients after multiple updates, checkpointing,
real Full/LoRA/ReLoRA/Control training, public conversion fitting/publish/reload,
streaming generation with Control/LoRA/NAG/regional attention and B3/RePaint.
Additional checks cover exact checkpoint continuation, INT8 ConvRot and actual
CPU AOT graphs. Exact counts, failures/corrections and hashes are recorded in
the CPU receipt（非公開証跡）.

Backend verification includes py_compile and actual API/trainer imports with
CUDA triggers stubbed; CUDA remains uninitialized. Frontend source review covers
schema defaults, JSON editor transport, preview/start, stale-result guards,
cancellation, failure presentation and saved receipts. Contract tests, type
check and isolated production build are recorded separately. The first build's
cross-volume Next module-resolution failure is retained; the same-volume build
passes with installed dependencies unchanged.

Main `1d98abfa4` records Anima fidelity/performance comparisons. Those measurements
do not establish MOSS quality, speed or VRAM. Official-model GPU quality,
performance, broad option combinations and browser operation remain pending.
No source models are promoted or server lifecycle actions performed by this port.

## Corrections found during acceptance

New-region conversion initially reused Anima's `parent_average` position policy;
MOSS now retains its `coarse_integer` RoPE contract. Conversion history initially
kept only region ID/width and could not replay a newly declared interval; recipes
now preserve start/end bounds while topology stores canonical ID/width entries.
Residual compact topologies now account for fine convolution halo as well as
hybrid topologies. Shared step optimizer-name remapping is retained alongside
MOSS operator mappings. Exact continuation tests exercise the corrected path.

Test setup corrections are also retained in the receipt: the reference fixture
needed four blocks with matching directory/native-class metadata, absent source
metadata needed an empty mapping, and streaming RePaint comparisons needed a
fixed ancestral seed. Main's shared test imports use a dedicated Anima fixture;
the worktree's existing operator architecture capability list is unchanged.

Final regression: 343 passed. Latest distinct outcomes across the current
worktree modules/classes: 507 passed, including 33 new MOSS compact cases.
Frontend: 44 contracts passed, type-check exit 0, isolated build exit 0.
New probe cleanup proposal: 3,992 payload files / 7,048,976,023 logical bytes;
7,137 source/configuration/log files protected. No new deletion occurred.
