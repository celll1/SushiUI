# Frozen-refiner decoder adapter binding migration

Source-bound MOSS LoRA/LoHa/LoKr/floating DoRA and native Control, including
outpaint Control, can now transfer to a proven decoder-only target while keeping
their learned tensor payloads and the frozen refiner state unchanged.

## Contract

The existing CPU REST/CLI first re-proves the complete decoder pair: codec
class/config, encoder and normalization, shared model tensor inventory/bytes,
identity-buffer rebinding and the model conversion receipt. It validates the
original adapter through its actual architecture loader. If the adapter declares
`moss_frozen_refiner`, its manifest/weight binding must match the source model.
The target's loaded refiner declaration is computed independently and its exact
state SHA-256 must equal the source binding before its new manifest SHA-256 is
installed in the copied adapter metadata.

The receipt records source and target bindings with `weights: unchanged`.
The target adapter is loaded and validated again before publication. Readback
verifies every tensor byte and metadata field; source/target snapshots are
checked and the new directory is published atomically. Legacy adapters without
the optional binding retain their previous behavior. There are no new parameters
or API defaults. OpenAPI and the existing UI explain the expanded source scope.

This remains weights-only transfer. Optimizer/runtime state, conditioner caches
and ReLoRA resume companions do not migrate. Cumulative ReLoRA inference deltas
remain cumulative and their recorded merge count stays intact; a new run may
initialize its factors with the exported rank/alpha. Its new merge history and
optimizer begin fresh. Ordinary resume is supported from that new run's own
checkpoint and no longer requires the initialization artifact.

## Verification

Final CPU evidence: **32 new conversion cases + 6 actual training/fresh-run
continuation cases + 49 existing regression cases = 87 unique passing cases**.
See the CPU receipt（非公開証跡）.

New CPU tests exercise six adapter/Control variants against native,
Parent-hybrid and resized-refiner sources; sharded files; actual VAE decoder
updates and independently verified target exports. Nonzero refiner heads and
learned Parent fine inputs ensure predictions use the retained branch. The
original adapter cannot load on the changed target without migration. Converted
headers match the target declaration, refiner state SHA-256 stays equal, all
adapter tensor bytes match, and raw model predictions agree within existing
FP32 transfer tolerances (atol 1e-6, rtol 1e-5). No decoder image-quality claim
is made by that prediction comparison.

Actual FP32 LoRA/ReLoRA/Control training is followed by migration, generation,
new-run initialization and another two updates. Native and Parent-hybrid cases
cover cumulative ReLoRA merges and EMA. The initializer is renamed out of view
while restoring the first new-run checkpoint; resumed weights, optimizer moments,
EMA and update counts match uninterrupted training. Frozen refiner tensors stay
exactly unchanged. The original ReLoRA companion remains with its original run;
none is copied as a target-run continuation artifact.

Negative tests reject bad refiner hashes/JSON and altered target refiner tensors
or manifests before publication. Stage cancellation preserves all inputs and
removes owned temporary output. REST job completion/conflict/cancel/schema,
standalone CPU CLI and repeated decoder migration are exercised. The second
migration records its prior binding receipt and preserves the same learned bytes.
Existing decoder adapter tests cover legacy, target/plain/clean codec layouts,
Parent/Qwen/global payloads, ConvRot/FP8 source functions, concurrent input
mutation and output corruption. These are regression evidence, not an assertion
that every such product with a frozen refiner has been tested.

The first Control rejection assertion expected the refiner error, but existing
codec guards reject the original Control earlier. The fixture now accepts the
specific valid guard errors. The first fresh-run fixture read an optimizer
counter before train() creates it; it now checks constructor resume/history state
and verifies two fresh updates after training. Failed logs are retained. Numeric
tolerances and product guards were not relaxed to obtain passing results.

Changed Python files are compiled and real API/trainer modules imported using
CUDA initialization stubs; runners assert CUDA stays uninitialized. Source review
covers defaults/types, status polling, stale responses, request/cancel errors,
unknown ownership, output paths and the fresh-run boundary. Common UI contracts: **63 passed**. Decoder UI contracts: **31 passed**.
Semantic type-check: **zero diagnostics**. Isolated production build: **exit 0**. Installed dependencies are reused. Browser interaction and
physical GPU/official-weight quality/memory/speed remain pending. No server was
started or restarted.

## Probe lifecycle

All synthetic/build roots are registered to
`codex-moss-frozen-refiner-rebind-20261021` before creation. The main checkout's
ignored shared ledger and `local/moss-frozen-refiner-rebind-20261021/` retain
configuration, source, inputs, logs, JUnit and embedded checkpoint/optimizer
metadata. Only authorized synthetic tensor/build candidates are selected for
cleanup; fresh path/link/stat/hash/process checks guard individual-file removal
and retained regular-file hashes are checked afterward.

Cleanup completed for 1,289 owned synthetic/build files: **888,490,322 bytes**.
All 1,922 retained paths exist and 1,921 retained regular-file SHA-256 hashes
match. Six roots retain 10,528,843 bytes of inputs/configuration/source/logs;
the ignored archive also preserves 999 safetensor headers and 142 optimizer
metadata records. No source, configuration, logs or official weights were removed.
