# MOSS host-gradient optimizer warmstart

New Full training can now import the existing plain/clean shared AdamW or
Adafactor moment seed while using conventional host-gradient Block Swap. The
old blanket blocks_to_swap refusal is replaced by the existing streaming policy.
H2D-only, fused/grouped streaming, Schedule-Free and other optimizer algorithms
remain outside this warmstart contract. No API field or default was added;
OpenAPI and the existing training form describe the expanded execution path.

At application time, live blocks_to_swap, H2D and group attributes take
precedence over stale config values. Streamed initialization requires the real
HostGradientConductor, conventional backward, an open lifecycle and CPU-owned
trainable masters. Missing, fake or closed conductors fail before seed reading
or optimizer/model mutation, including when config incorrectly claims zero
swapped blocks. Existing seed SHA, algorithm/options, initial parameter hashes,
codec/topology/refiner binding, fresh IO and transactional load rules stay intact.
Normal resume still takes precedence and does not reopen a missing seed file.

Six source fixtures cover AdamW/Adafactor with plain flat, plain hybrid plus an
inherited refiner, and native clean-head conversion. FP32 CPU initial-state checks
compare every seeded owner, verify all unmatched/IO owners remain fresh and
preserve model weights, group LR, RNG and scheduler. Actual Full training runs
with live Qwen, fresh EMA, MNT2/GAS3 and full-frame or partition execution compare
all model/Qwen/VAE tensors, optimizer moments and EMA against resident execution.
Each streamed run resumes a checkpoint with pending gradients after the seed is
deleted and reproduces its uninterrupted model/state/EMA result. The target run
is fresh; this does not migrate source run position, source RNG/scheduler/EMA or
source pending gradients across codec conversion.

All six source forms also pass public create/read/edit/YAML preflight through
isolated ASGI/database fixtures. Policy tests retain unsupported-path refusals.
Runtime tests reject missing/fake/closed conductors without changing weights or
state. Existing resident precision/hash, fresh-refiner active/parked history,
initializer scope, streaming API and training census tests remain accepted.

CPU transfer streams/events and physical device moves are substituted by the
existing CPU harness. The actual factory, optimizer, host-weight autograd,
conductor lifecycle, trainer and serialization paths run. This proves CPU
arithmetic/ownership/continuation, not physical GPU transfers, paging, speed or
memory use. Other host precision, new-refiner offload cross-products, official
quality and browser interaction remain unaccepted.

The six-case positive preflight red run fails the former resident-only rule;
four negative controls pass. The first expanded run passes14 cases and fails14
fixture expectations: trained conductors are removed during cleanup, native clean
sources have fewer layers than the fixed swap count, and a plain-codec training
helper cannot read a clean-only declaration. The corrected fixtures retain the
conductor reference, derive a valid count from source depth and use a codec-
independent shared train path. Those fixture failures are retained as diagnostics,
not counted as additional production defects. The final expanded suite passes52
cases. The machine receipt（非公開証跡） retains
red/intermediate/final evidence and hashes.

The UI change is explanatory text; no submit/default/cancellation/error path is
changed. Source review,49 Node contracts, strict isolated semantic type-check and
full production build pass with normal lint/type gates. No browser execution is
claimed. Backend py_compile and real API/trainer/Control imports run with CUDA
trigger stubs and assert CUDA remains uninitialized. Main was inspected read-only
at f88332a61; no new U-Net port was needed. Servers, packages and owner GPU runs
are unchanged.

## Final acceptance and cleanup

**146 distinct CPU cases passed, with no skips**:52 new host-warmstart cases
in78.95 seconds and94 disjoint resident/refiner/API/census regressions in85.30
seconds. Exploratory, red and repeated cases are excluded. The final census
reproducibility check also passes after the FP32 scope wording update and is not
counted as another test. Syntax checks and real imports leave CUDA uninitialized.

All49 frontend contracts pass. Strict semantic TypeScript reports zero errors
and exit0; the isolated production build, including lint/type gates, exits0.
The changed frontend source hash matches the accepted build snapshot. Existing
warnings concern trainer scheduler wrappers and deprecated APIs; no source check
is disabled and no packages or running services are changed.

All job handles are terminal before fresh cleanup. Under the existing explicit
owner cleanup instruction,1458 synthetic weight/isolated build payloads totaling
4,779,435,228 logical bytes were removed after path/metadata/hash validation.
Protected source/config/input/log/report files and the dependency junction are
retained; the ignored shared ledger and local proposal/result manifests preserve
full paths and measurements. The machine receipt records final protected and
remaining-byte counts. No installed model, source checkout, serving build or
shared dependency/cache is deleted.
