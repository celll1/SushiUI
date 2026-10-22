# MOSS floating materialization

Baseline `27dad4e16`, branch `codex/moss-image`. CPU-only implementation and acceptance. No production model conversion, server lifecycle change or dependency installation.

## Contract

A new run-scoped isolated venv worker exposes start/status/cancel through REST, CLI and the training monitor. Canonical defaults live in param_defaults.py; OpenAPI describes the request, source boundary and fresh-state requirement. Native-IO and materialization starts share a lock, check each other's worker state and block run mutation/inference export until verified child exit. PID plus creation time supports backend reconnection and avoids inferring completion from a dead launcher.

The converter loads/validates the original components on CPU and writes a separate model with shard-bounded output buffers. Every packed DiT and bundled Qwen projection is decoded through the eager ConvRot inverse to FP32. Other tensors retain stored bytes/dtypes; structural/U-Net/refiner/codec declarations are preserved. External Qwen remains external. Source files and component-locator hashes are checked before and after conversion; a fresh output directory is required. Cancellation checks occur between source hashing, model loading and projection-writing units. Publication follows successful source verification; failures clean only this conversion's staging/output files.

The result changes optimized BF16 kernel math to decoded Linear math. A `convrot-decoded-fp32-v1` lineage receipt records original execution, exact source hashes, converted paths and fresh-run requirement. This is a new base for mutable Full/FP32 ReLoRA ownership, not an exact optimized-function continuation. Source checkpoint/optimizer remain available. No optimizer, gradients, EMA, scheduler, RNG or data position are migrated. Bundled Qwen decoded execution declarations are removed after its packed projections become floating. Receipt lineage survives later Full saves and is exposed by normal generation metadata.

FP8 and Schedule-Free sources are refused. GPU/official-weight quality and unlisted precision/codec/optimizer migration products remain separate acceptance work.

## Verification

CPU checks cover independently decoded tensor values, unchanged nonpacked tensors, preserved source hashes, Native/Parent-hybrid, all optimized modes, single/sharded output, production generation, actual mutable Full/ReLoRA updates and pending MNT2/GAS3/EMA continuation. Bundled packed Qwen/visual components and reference-conditioned generation, actual ASGI/venv worker completion, process recovery, cancellation, stale identity, mutation exclusion and malformed request/default parity are also exercised. Final counts and any corrections are recorded after all jobs terminate.

Frontend source review covers fetched defaults, request parsing, mount/stale-response sequencing, uncertain submission, error retry, cancellation identity, liveness-based busy guards and monitor action exclusion. Contracts/type/build and browser results are reported separately.

## Results

Receipt（非公開証跡）: final single run 85 passed (58 new, 27 existing), exit 0, one existing pytest import warning. Earlier runs exposed two fixture errors: the PUT mutation request omitted packed Full materialization permission, and a schema URL used materialize instead of materialization. Both were corrected before the complete passing run. All changed Python compiled; actual API/schema/job/model/adapter/CLI/audit-tool imports passed with CUDA uninitialized.

Frontend contracts: 149 passed. Isolated type-check exit 0 with zero diagnostics; production build exit 0. No compiler/lint relaxation, dependency installation or serving .next changes. Browser was not run. Real CUDA/official-size quality and performance remain unverified.

Synthetic weights/build outputs are owner-authorized cleanup candidates after acceptance. Settings, source/baseline snapshots, logs/XML, trace, checkpoint headers and optimizer scalar/non-tensor metadata are preserved in the ignored main-checkout archive and registered roots. Deliberate non-tensor publication fixtures remain raw protected inputs. Final deletion and hash-retention counts are recorded after fresh checks.

## Retention result

Removed 2,455 authorized synthetic/build payload files (7,990,155,926 logical bytes). All 2,031 protected paths survived; 2,030 regular-file hashes remained identical. Registered roots retain 24,635,724 logical bytes, plus the ignored archive. Preserved 2,095 tensor headers and 213 optimizer metadata records with zero read errors; deliberate non-tensor publication fixtures remain raw protected inputs. Source/baseline snapshots, settings, logs/XML, build trace and lifecycle scripts remain under ignored main-checkout `local/moss-materialization-20261021`. Both ledger roots are cleaned. No production model weights or other owners' artifacts were removed.
