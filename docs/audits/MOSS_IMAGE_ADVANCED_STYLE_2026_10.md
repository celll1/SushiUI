# MOSS advanced Style Transfer

## Plan and numerical contract

Implement all three previously refused style options using the existing item
transport. Defaults for newly visible UI controls live in
STYLE_TRANSFER_UI_DEFAULTS; update OpenAPI before consumer wiring.

RoPE offset is a signed int32 shift on both h/w axes in each current joint
grid's token units. Re-rotate the capture's post-RoPE positive image Q/K before
attention and storage; leave caption rows, Value and NAG-negative rows alone.
Use native FP32 frequency bands and global rotate-half layout at every fine/
coarse/replay visit. Zero must preserve the current implementation exactly.

Late release r=0 disables fading. Otherwise local progress p=index/max(N-1,1)
uses factor f=1 before r, then (1-p)/(1-r), reaching exact zero at p=1.
r=1 holds through nonterminal steps and drops at terminal; a one-step path has
p=0. Strengths/value recipes remain their original settings. Scale image Q/K
AdaIN and append log(f) to reference attention logits so release changes
reference attention mass continuously; multiplying Key alone is insufficient.
Zero-fade refs are removed; the current-state attention forward equals the forward without them.

For stack, reference statistics are fade-weighted, Q/K AdaIN strength is
max(f_i*a_i), Key strength normalization is max(1,sum(f_i)), and each appended
block has log(f_i) bias. For common_concept, fade-weighted Q/K/V/strength
consensus has mass m=sum(f_i^2)/sum(f_i) and AdaIN strength m times weighted
mean(a_i). Frequency priority transitions continuously in request order with
weights f_i*product_{j<i}(1-f_j); all-full refs retain the existing first-ref
frequency rule. All f_i=1 uses the old shared combiner verbatim. Preserve
native masks and NAG-negative exclusions in additive-mask form when fading.

Style Guidance lambda<=0/None keeps classic CFG-coupled behavior (MOSS public
values are finite nonnegative). Any prepared reference opting into a positive lambda selects an unstyled
positive C0 for prompt CFG and SNR adaptation for the whole request, including
after that reference fades or leaves its window. This keeps the SNR baseline
from jumping while other classic refs remain active. Entirely inactive styles
still use the native path without extra forwards. Let C_i and S_i denote styled
positive and SLG-skipped predictions for ordered prefixes of active refs.
Consecutive equal guidance modes can share one prefix evaluation. Compute
native unstyled CFG/SLG first, then each prefix marginal:
- main delta C_i-C_prev, or S_i-S_prev for existing per-image CFG==1 SLG;
- SLG delta (C_i-S_i)-(C_prev-S_prev).
Explicit lambda weights both deltas; classic refs use per-image CFG for the
main delta and one for SLG. Captures are shared across prefix evaluations.
This defines nonlinear multi-reference attribution explicitly in request order,
works at CFG0/1, and preserves NAG, Control, actual solver-stage sigma and final
clipping. When every lambda is disabled retain the old fast path bitwise.

Receipt records effective fades/offsets, ordered prefix groups, gains, target
and capture counts. Active positive/prefix/unstyled calls remain exact and
bypass reuse caches. Cancellation/error scopes must empty all stores.
CPU gates include independent phase/attention/guidance oracles, endpoint/drop
continuity, batch independence, every sampler, CFG/SNR/SLG/NAG, masks/partial
paths, U-Net/ConvRot/swapped codecs/refiner/Control/Guide, API/PNG/UI transport,
legacy exact-off regressions, explicit imports, type-check/build and commits.
Official-weight GPU/visual acceptance, learned reference training and main
native-IO migration remain separate outstanding integration work.


## Final acceptance (2026-10-19)

**986 CPU cases passed; 32 GPU-dependent cases skipped.** Thirteen internal
unittest subtests also passed and are not added to that case count. The
178 advanced-style cases overlap the full eleven-module suite. A separate
48-condition historical comparison passed with bitwise latent equality,
equal model evaluation counts and unchanged parameters. Exact IDs, source/
log hashes and historical rows are in
the receipt（非公開証跡）.

| Surface | Accepted CPU scope | Remaining |
|---|---|---|
| Offset | Independent FP64 NumPy spatial-phase oracle, positive capture Q/K before attention, unchanged caption/Value/NAG-negative rows; signed integer validation | Official-weight GPU/visual offset behavior |
| Release | Twenty onset/single-step/terminal cases, independent softmax/log-mass oracles, both combiners and exact reference-removal endpoints; vanishing-reference errors decrease to below 3e-5 | Official image quality and precision/kernel cross-product |
| Independent guidance | Independent NumPy CFG0/CFG1/SLG marginal formula; 32 actual-model Euler/prefix comparisons across both combiners, NAG/SLG and mixed classic/explicit gains, including exact-one boundaries; shared captures and prefix grouping counts | Official full-model latency/VRAM and visual tuning |
| SNR | Positive style gains leave per-image unstyled SNR/CFG scales unchanged; last explicit ref fading out preserves that same request-level SNR baseline while classic refs remain | Other combinations of window schedules and precisions |
| Samplers | All twelve IDs × three grids × two combiners with offsets, different release starts, different gains, deterministic replay and exact terminal removal from the active set | Official-weight quality/speed ranking |
| Composition | Four image operations × parent-hybrid/packed bases with LoRA/Control/Guide and resident/streaming parity within one pixel byte; partial masks, caches, native/bf16 query chunks, swapped-codec summary batches and local refiner | CPU transfer stand-ins do not prove physical DMA; official-weight GPU acceptance |
| Cleanup / batch | Second-prefix failure and cancellation clear every store/context, preserve parameters and replay exactly; per-image seed replay matches batch output within one byte | Physical transfer failure cases |
| Public contract | All four real ASGI/PNG paths preserve advanced values and expose SSOT defaults; malformed values return 400; late/offset/gain defaults retain classic behavior | Owner live REST/UI interaction |
| Frontend | Three MOSS NumberInput controls use served defaults; offset is integer in API/loop types. Full existing style recipes and per-entry loop-image flags survive edit/reorder/delete for duplicate artifact paths | Browser interaction not performed |

### Exact unit-CFG branch

The prototype compared a FP32 scale tensor to one. The input `1+1e-8`
rounds to exactly one in FP32, selecting the wrong SLG delta. The mixed-image
native CFG/SLG path had the same mask trap. Both now form the boolean branch
mask from the original Python scale values before FP32 conversion. A concrete
probe changed from about `3.60000014` (expected `2.6`) to `2.60000014`, with
maximum absolute error `2.384185791015625e-7`. This deliberate boundary fix is
covered by independent pure and actual-model tests.

### Stable SNR during release

Choosing unstyled SNR only while an explicit-gain ref remained active caused a
mode switch when the last such ref disappeared and classic refs remained.
The request now opts into unstyled prompt/SNR once any prepared ref has a
positive explicit gain. That policy survives release and window exit. If no
styles remain active, the native positive path already is unstyled and incurs
no extra style/base calls. Two real-model tests with NAG/SLG compare fades
1e-2, 1e-4, 1e-6 and zero: SNR and scales remain equal and prediction error
converges below 3e-5. All-gain-disabled requests keep the classic fast path.

### Existing behavior and loop transport

The historical comparison loads the four style/guidance/runtime source
modules from `2068eb58` into request-local module scopes and restores the
current modules after each comparison. Twelve samplers × two combine modes ×
NAG off/on use CFG3 and SLG0.2 on tiny FP32 models. All 48 outputs are bitwise
equal with matching call counts and untouched parameters. This is not an
old/new official-weight or precision/quality comparison, and it deliberately
does not preserve the incorrect near-one branch.

Loop state previously kept `useLoopImage` in a map keyed by `model_path`, so
two `__style_transfer__` refs overwrote each other's source-image policy.
Its explicit field list also discarded existing frequency/Value recipe
fields. The selector now receives the complete entry with an existing
per-entry round-trip flag; restoration removes that marker and restores the
loop field. Five executable Node cases cover duplicate paths, edits, reorder,
delete, new-entry defaults and the full recipe round trip. TypeScript now
matches the already-public transfer-type/frequency/Value fields and integer
RoPE offset. New numeric controls retain blank drafts through NumberInput and
read defaults only from the served STYLE_TRANSFER_UI_DEFAULTS.

### Verification boundaries

Eight changed Python files passed explicit `-m py_compile`; ten production
modules passed real imports with CUDA initialization triggers stubbed. All
successful backend runs assert CUDA remains uninitialized. OpenAPI parses and
SSOT/default/integer-type checks pass. The training census re-generates
unchanged: 407 top-level members, 447 rows, seven pending/refused native
reference/vision options. These generation controls do not enable learned
reference-image training.

Common Node contracts passed 12 cases; MOSS training/style contracts passed
67 (62 existing plus five style/loop cases), for 79 total. Final isolated
type-check and production build both exited 0 at
`<PRIVATE_PATH>`.
The five changed frontend source/test files match that snapshot by SHA256.
Two source/API frontend-contract cases pass after the final UI changes and
overlap the 986-case suite. No browser operation was performed.

The initial phase-oracle failures were NumPy method-call mistakes, corrected
before acceptance. A stale Ming source-string assertion was updated for the
new defaults-ready disable condition. Earlier 294-, 984- and focused runs
overlap the final suite and are not added to its count. Regenerable caches
from this task's own completed isolated checks were removed only after
absolute-path/reparse validation; reports/logs and serving outputs were kept.
No server was operated, dependency installed, compiler setting relaxed, GPU
job/query performed, main source modified or official model weights edited.

All three advanced style options now have a consumer and bounded CPU proof.
Owner main native-IO migration, learned image/vision conditioning/training,
remaining integration-table combinations and official-weight GPU/quality/
VRAM/live-UI acceptance remain active work; the full goal is not complete.
