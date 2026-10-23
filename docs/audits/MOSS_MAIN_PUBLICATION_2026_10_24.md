# MOSS performance/shared attention main publication — 2026-10-24

The owner authorized merging the completed performance/shared sparse branch into
latest main without stopping run185, and deleting the approximately3.93GiB
previously proposed probe outputs while preserving settings/source/log/images.

## Main compatibility and verification

Pre-publication main is `99e1957f9`; it is an ancestor of the branch's numerical
source `1c7d48c71` with zero main-only commits and zero conflicts. The seven
existing branch commits contain timing, shared sparse policy/site declarations,
request-owned ConvRot QKV fusion, plans and the measured GPU audit. The final
publication also adds the matched Flash/Sol explanation and this CPU/cleanup
record. Publication uses ff-only: any intervening main divergence fails instead
of overwriting a parallel commit. The owner's dirty `frontend/.package_hash`
is preserved and hash-checked. No server is started, stopped or restarted.

All37 changed Python files compile. Real routes/BaseTrainer imports pass with
narrow CUDA initialization stubs and CUDA uninitialized. The union of the
previous regression suites passes **208 tests,7 skipped**, covering shared
policy, existing H3/Sol/Iris/Anima/MOSS routes, timing and QKV lifetimes. The skips
are six physical CUDA gates (not rerun while production owns the GPU) and one
opt-in CPU Inductor gate. Frontend contracts65 pass; type-check0 diagnostics;
isolated production build exit0. Source/UI review preserves default-off settings,
metadata and queue replay, protected components and reversible request scope.
The build reuses installed dependencies and does not touch the serving `.next`.

The sanitized publication receipt（非公開証跡）
binds these results to code and local manifest hashes. The previous
[GPU/performance audit](MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md) retains
the actual physical evidence; no GPU test was run for this publication.

Anima training's active module objects remain loaded. Shared sparse policy is
disabled by default, requires explicit inference sites and refuses autograd;
projection fusion is inference-only. The existing worker and original YAML,
parameter/sample hashes and generated-image hashes are checked across main
publication. Before the operation run185 was step41706; during
cleanup it remained running through step41725. It is
neither stopped nor resumed by this task. Final main SHA and post-publication
step/PID/config/image proof are recorded in the ignored local publication receipt.

## Authorized cleanup

A fresh dry run enumerated only four previously proposed roots, skipped links,
hashed every retained file, recorded expected deletion metadata and checked
active production/process paths. Re-verification created more disposable outputs
inside the same roots; the measured deletion is **4.440GiB** rather than the
older3.93GiB estimate. The dry-run result was reported before execution.

| Candidate ID | Deleted files | Logical GiB removed |
|---|---:|---:|
| moss-generation-performance-cpu | 2530 | 2.646 |
| moss-generation-performance-frontend | 25 | 1.477 |
| moss-shared-sparse-build | 4 | 0.309 |
| moss-shared-sparse-gpu-cache | 96 | 0.008 |

Total2655 completed fixture weights/generated binary/cache
files were removed by literal file paths after size/time/hash/root rechecks.
No recursive directory deletion was used. **8709 retained
files have unchanged SHA-256**, including source snapshots, configurations,
logs/reports and generated images;7 links were not followed
or removed. All original GPU PNGs, canonical production checkpoints/optimizer,
unmerged source/worktrees and shared dependencies remain protected. Final
frontend build/type logs and report were also copied into protected evidence.
Per-file paths and free-space snapshots stay in ignored local manifests; only
sanitized counts/hashes ship here. Inventory is refreshed after removal.

## FlashAttention-2 versus Sol and remaining gates

The [matched comparison](MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md#flashattention-2-versus-sol-matching-the-comparison)
corrects the mixed first/subsequent numbers. Subsequent12-step Flash11.818s and
Sol11.252s slightly favor Sol; first50-step fusion+hot is44.255s versus43.655s.
Warm50-step Sol was not measured, so warm Flash37.193s cannot establish a ranking.
Routing/correction and protected text rows can offset sparse savings, while
non-attention work limits whole-generation acceleration. Mechanism-based
explanation is distinguished from measured bottleneck attribution.

The [20-architecture implementation census](../guides/SHARED_SPARSE_ATTENTION.md)
owns shared/individual component reasons. The bounded implementation, profiling,
main integration and authorized cleanup are complete. Separate gates remain:
warm50-step repeated Flash/Sol comparison and broader prompt quality; other
official architecture checkpoints and browser operation; compatible installed
SLA top-k; learned VSA gates; actual MOSS Inductor execution (all44 blocks fell
back in the measured run). No speed/quality default is promoted from this matrix.
The live backend was not restarted; newly merged route/default code becomes
active on the next normal restart. This is not a reason to interrupt run185.

## Post-publication acceptance

Main was fast-forwarded to `1d5f6223d`. The actual main checkout then
compiled all37 changed Python files and imported routes/
BaseTrainer successfully with CUDA uninitialized. Run185 advanced after that
publication from step41766 to **41784**, finite
loss0.069304436, using the same9380/23384 worker PIDs. Original YAML,
API params/sample, all saved GPU PNG hashes and the owner's dirty package hash
match the protected pre-publication snapshot. The sanitized receipt now retains
this proof. Any subsequent closeout commit changes documentation only.

A read-only request to the live generation-default schema still lacks the new
sparse field, confirming that the already-running backend has not reloaded the
merged routes/defaults. Feature activation awaits a future normal restart;
run185 remains uninterrupted by this task.
