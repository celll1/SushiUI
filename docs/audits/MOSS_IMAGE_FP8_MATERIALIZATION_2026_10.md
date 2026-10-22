# MOSS FP8 Full materialization

Baseline `4b9782dab`, branch `codex/moss-image`. CPU only; no production model conversion, server lifecycle change or dependency installation.

## Implementation

The existing source-preserving materialization API/CLI/UI now accepts frozen FP8 Full complements (E4M3FN/E5M2). ConvRot packed targets and FP8 Full ownership are inventoried separately; orphan/incomplete FP8 scales and conflicting target sets refuse. The normal component loader verifies exact code, scale, bias and function hashes, native shape and ownership before output staging. FP8 frozen projections decode to FP32; their stored decoded weights remain exact. Other tensors and component references retain the existing conversion contract. Bundled ConvRot Qwen may materialize in the same operation.

FP8 outputs use quantized-decoded-fp32-v2 lineage with the original FP8 Full encoding and base-function record. ConvRot-only outputs and old v1 receipts retain their format. FP8 resume-scale payloads and execution declarations are removed after decoding; saved FP8 policies remain in lineage. Pure FP8 conversion preserves the source INT8-materialization flag instead of inventing INT8 history. The output is a new base for fresh Full/FP32 ReLoRA training, with no optimizer/run-state migration.

Schedule-Free training-y/evaluation-x selection is a separate unimplemented transition and remains refused. Physical GPU, official-size quality/performance, other precision/codec products and browser operation remain unaccepted.

## Verification

CPU acceptance covers both FP8 kinds, Native/Parent-hybrid, single/sharded files, unchanged decoded/other tensors, original checkpoint retention, prediction parity, production PNG lineage, actual mutable Full/ReLoRA updates and pending MNT2/GAS3/EMA continuation. Corruption fixtures retain valid component locators and require an FP8-specific error, so unrelated path validation cannot satisfy their oracle. Mixed packed Qwen/reference generation, actual ASGI/isolated venv worker completion and existing ConvRot/API/FP8 Full regressions are included. Results are recorded after all jobs terminate.

Frontend review covers the broadened source description and unchanged fetched defaults, input/request construction, stale/uncertain async handling, cancellation identity and liveness guards. Contract/type/build/browser outcomes are reported separately.

## Results

Receipt（非公開証跡）: 150 distinct CPU cases passed, comprising a complete 146-case acceptance run plus four additional BF16 cases (31 new, 119 existing). All changed Python compiled; actual API/job/model/audit-tool imports passed. CUDA remained uninitialized. FP8 corruption fixtures were strengthened with copied component locators and an FP8-specific error assertion before the complete run.

Frontend contracts: 149 passed. Isolated type-check exit 0 with zero diagnostics; production build exit 0. No dependency installation, compiler/lint relaxation or serving-output changes. Source review and browser results are separate; browser was not run.

Synthetic probe/build weights are owner-authorized deletion candidates after these terminal checks. Settings, source/baseline snapshots, logs/XML, trace, tensor headers and optimizer scalar/non-tensor metadata remain preserved in the ignored archive/registered roots. Final measured deletion and hash-retention results follow after fresh path/link/hash/process checks.

## Retention result

Removed 2,289 authorized synthetic/build payload files (6,494,675,641 logical bytes). All 2,345 protected paths survived; 2,344 regular-file hashes remained identical. Registered roots retain 21,694,921 logical bytes, plus the ignored archive. Preserved 1,762 tensor headers and 380 optimizer metadata records with zero read errors. Settings/source/baseline snapshots, logs/XML, trace, raw publication fixtures and lifecycle scripts remain in ignored main-checkout `local/moss-fp8-materialization-20261021` and the registered roots. Both ledger entries are cleaned; no production model or other owner's artifacts were removed.
