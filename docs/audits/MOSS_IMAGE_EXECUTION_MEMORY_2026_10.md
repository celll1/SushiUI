# MOSS checkpoint placement and execution memory

This ports main `3268b084b1aef7460d171aa6aea4e2c190fd8157` to the MOSS
branch, retaining its Anima/Qwen/Ming updates and shared dispatcher contracts.
It also ports follow-up `f3cba52e9022fd1e0ec01795126042e623298ad3`: exact-bucket
offload measurements remain usable without inventing a non-offloaded base.
Merge resolution preserves MOSS runtime latent validation, its asynchronous
checkpoint pool documentation and its existing UI controls.

| Surface | Implementation | Acceptance boundary |
|---|---|---|
| Checkpoint placement | Shared `prefix` / `token_grid`; larger declared nested grids first, deterministic ties | MOSS native/residual/parent output and gradient comparisons on CPU |
| Swap and partition | Mandatory swapped blocks remain checkpointed; temporary partition counts restore original count and retain policy | CPU masks and existing partition regressions |
| Public configuration | Defaults SSOT, OpenAPI, request, YAML, worker, UI, non-prefix continuation recipe | Four-method API/config; isolated frontend checks |
| Execution memory | Separate full/region predictor instances; region dimensions describe largest halo-expanded aligned input; full canvas and owner/topology/codec/policy bind scope | CPU geometry and shared synthetic telemetry; real GPU pending |
| Calibration | Sequential region scopes disable cross-bucket fitting and cumulative-traffic peak reconstruction | Shared dispatcher regression; physical DMA and VRAM pending |
| Metrics | Inherited peak/predicted memory, offload transfer volume and host waits | No extra CUDA synchronization introduced |

MOSS partitions checkpoint each tile and stitch full-canvas outputs before the
final loss; their checkpoint inputs, conditioner and optional full-canvas
refiner/global features can remain live across tile replays. Scalar region
geometry is a calibration coordinate, not an upper bound or a claim that only
one tile's tensors exist. Scope separates the full canvas, partition count,
codec, topology, checkpoint mode and update owners. Changing references/prompt
length and other per-batch payloads can still change memory within a scope.
GPU calibration, cold-start fit, throughput and VRAM are not accepted by CPU
geometry tests. The reactive OOM ladder remains necessary.

The non-prefix policy binds MOSS continuation through its runtime recipe; the
historical prefix leaves prior recipes unchanged. This changes recomputation
placement, not model parameters, optimizer names, native depth, loss or VAE IO.

Main's later Anima benchmark audit is retained at revision 4a5e95de7 as historical upstream evidence; its GPU measurements and production startup state are not MOSS acceptance.

## Acceptance

Final-production-source coverage is **261 primary cases plus 356 subtests**:
22 boundary/independent-partition cases, 160 checkpoint/VE/Ming/Anima regressions,
71 passing dispatcher cases and the corrected eight fixed-batch cases. XML case
identities prove all eight dispatcher failures were covered by the final rerun.
The last change was a test-only fixed-threshold assertion, with no production
change after the 22/160/71 results. Repeated tests are not added to these totals.

Initial broad execution was exploratory: 402 passed / 28 failed, plus 356 passed
subtests. Four failures were a duplicate API fixture count expectation; 24 were
old assertions that offload must create a base cache. The next dispatcher run
passed71 and failed8 only on the newly added default-cache assertion. Fixed-batch
escalation uses a non-default threshold and must not populate that cache. The
final eight cases assert this exclusion and all pass. Numerical continuation
checks were already successful before those cache assertions. Tolerances and
production kernels were not changed to make the tests pass. The earlier broad
report is retained and is not described as an all-green final-source suite.

Changed Python compiled and actual API/trainer/pipeline modules imported under
CUDA trigger stubs, with CUDA initialization asserted false. Frontend contract
checks passed **139 cases**; source review covered API types, served defaults,
submit/preset persistence and the MOSS selector's visibility. Isolated type-check
and production build exited **0**. No browser, live server or GPU acceptance was
performed. The census contains **410 defaults / 450 rows**. The
machine receipt（非公開証跡） records XML/log and
source hashes, exact coverage and pending gates. All five owned, ended fixture
roots were reparse-checked and removed; logs/XML/build reports remain available.
