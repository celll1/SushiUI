# MOSS standard RingBuffer parameter ages

Ordinary AdamW8bit_RingBuffer now uses each parameter's own gradient-bearing update
age for bias correction, matching its fused seam. Previously step() forced
state.step to the global step_count and used that global counter in both FP32
math and the packed-kernel argument. Fresh/reset owners, sparse gradients and
an all-idle step therefore disagreed with ordinary AdamW and the fused path.

New standard states initialize at age0. A parameter with grad=None does not age;
an allocated zero gradient still counts as an update. Ordinary step() advances
an existing owner age or, for an unaged legacy record, falls back to the previous
global count. Fused calls keep their existing per-owner seam. When a checkpoint
contains a known global step_count, loading anchors missing ages on nonempty
standard records immediately, so a first idle period cannot inflate the fallback.
Existing ages are retained as recorded; unknown past history is not reconstructed.
New/empty records are not aged by loading. The global counter still counts
ordinary step() calls, and Schedule-Free averaging clocks/math are unchanged.

A related named-load bug dropped optimizer-level metadata whenever every active
moment was fresh, notably refiner_only width migration. The common loader now
uses the same metadata-preserving path for empty and nonempty accepted mappings.
A resumed global clock can remain nonzero while every new refiner owner starts
at age1. This does not import old moments into the resized branch.

Independent FP64 equations cover FP32/FP64 late owners, reset moments, sparse
updates, serialized/legacy resumes, all-idle calls and zero-valued gradients.
Legacy initial-idle tests compare resumed ages and weights. Direct empty named
restores verify a preserved global clock alongside fresh age1 owners. The
packed-kernel seam uses CPU parameters and a mathematical recording stand-in to
verify standard/fused age arguments; it does not run CUDA quantized kernels.

Real CPU MOSS acceptance uses the installed standard RingBuffer implementation
with nonquantized storage substituted by the existing CPU factory. Native and
calibrated external codecs cover grow6->8/truncate6->4 and all six directed
joint/refiner_only/base_only transitions while changing topology. Every target
and ordinary-replay update checks actual weights and moments against independent
FP64 equations and checks the exact parameter age/global-call increment. Existing
oracles compare parked histories, independent LR, frozen weights, complete model
and EMA replay. This is actual CPU arithmetic/training evidence, distinct from
physical CUDA or packed optimizer update acceptance.

The pre-fix oracle failed13 cases. A first correction exposed two more issues:
legacy owners with a first idle period needed load-time anchoring (2 failures),
and real MOSS refiner_only all-empty restoration lost the global metadata
(8 failures). The final machine receipt（非公開証跡）
retains those logs/XML and the corrected evidence without counting repeats.

No API fields/defaults or frontend source changed. Existing optimizer/refiner
controls are reused; no frontend semantic type-check, build or browser run is
claimed. The census is regenerated at410 top-level defaults /450 rows. Backend
syntax checks and real API/trainer/Control imports use CUDA trigger stubs and
assert CUDA stays uninitialized. No server, package, owner run or main source
is changed. Main was read at `f88332a61`; no additional runtime port is needed.

Official-model/GPU quality, speed/VRAM, physical paging/offload, packed update
math and cross-optimizer age/storage mapping remain separate acceptance.
The known-global legacy fallback is compatibility behavior, not a repair of
already incorrect historical ages. Source/config/input/log evidence is retained;
new probe payload cleanup is proposed only after all jobs exit and still needs
owner authorization plus a fresh dry run.
## Final CPU evidence

**372 distinct cases plus13 subtests passed**:46 owner-age / legacy / actual
MOSS cases in79.10 seconds,4 direct empty named-state cases in0.31 seconds,
and a disjoint322-case shared regression in251.88 seconds. One existing
CUDA-only uint8 roundtrip case is skipped; it is not accepted as physical
validation. The shared suite covers ordinary/fused bias correction, fresh
parameters, host-state symbolic placement, named/fused groups, MOSS
Schedule-Free/RAdam/compact continuation, width/EMA/API and census
reproducibility. All new cases pass without initializing CUDA.

Static review of the unchanged CUDA wrapper/kernel confirms that its step
argument is forwarded into bias correction, not used as a transfer-stream
ordering clock. This source review and the recording seam do not establish
physical quantized numerical or paging acceptance.

The final wording/census reproducibility check also passes; it repeats a shared
case and is excluded from the distinct total. Main remains read-only at the
recorded revision; its observed frontend dependency hash change was untouched.

After terminal validation, the fresh dry run proposes2,584 synthetic payload
files /1,838,525,646 logical bytes and protects3,495 configuration/source/input/
log/report files. No deletion is performed. The main checkout retains the
ignored ledger and `local/moss-rb-age-20261021/cleanup-proposal.json`; deleting
these new probes requires owner authorization and another fresh dry run.
