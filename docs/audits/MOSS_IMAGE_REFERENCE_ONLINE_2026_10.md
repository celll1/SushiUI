# MOSS native references with online collection

Static dataset entries retain their explicit ordered Qwen image references.
Downloaded targets have no references: the collector supplies a target and tags,
not a reference/target pair. No downloaded target becomes its own reference.

| Surface | Implemented behavior | Boundary |
|---|---|---|
| Owned sources | Native-reference online items are bound by verified journal constructors to content-addressed media. Every reference consumer rechecks ownership, content and absence of explicit/implicit references. | Arbitrary online flags cannot bypass static pairing checks. |
| Geometry | Ordinary no-bucket/bucket runs now journal deterministic source geometry, captions and final epoch batches; existing crop and concept journals bind references through the same owned constructors. | Existing alignment, on-the-fly latent and Control preprocessor/outpaint requirements apply. |
| Continuation | Post/content identities key latent buffers independently of the output directory. Runtime recipes declare unpaired online semantics; complete epoch counts include recorded base/injected prefixes and forecast future base batches. | Keep `.moss-online` with checkpoints. Recorded epochs replay; future unrecorded collection is fresh. |
| Training | LoRA, Full, ordinary FP32 ReLoRA and native Control; live reference encoding or frozen-Qwen swap, CPU prefetch and disk cache. Selected native visual updates/EMA, concept ordering and resolution curriculum compose. | Trainable Qwen requires live encoding. Online `rebase_remaining` remains refused. |

## Verification

**472 unique CPU cases passed**: 78 new cases and 394 regression cases; no failures, errors or skips. Backend py_compile and guarded real imports, OpenAPI parsing and census compile/real load all succeeded. The census retains 409 top-level defaults / 449 rows, including four standalone VE fields pending/refused.

The new CPU suite passes all **78 cases**: ordinary/bucket/crop four-method
continuation; frozen swap/prefetch/cache modes; native mutable vision with EMA;
concept exposures; epoch-derived totals and ordinary resolution curriculum;
owned-media/geometry/count rejection; actual API/YAML-to-worker dispatch.
Training comparisons include model, optimizer and selected EMA tensors after
pending MNT2/GAS3 continuation into a copied output directory, with model/optimizer/selected EMA tolerance `atol=rtol=2e-6`.

The frontend has **236 passing contract tests**, isolated type-check **exit 0**
and production build **exit 0**. Source review covers types, API contracts,
unchanged defaults and operation/cancellation/error paths. Only the native-reference
help text changes; no new API fields or defaults are introduced. Browser interaction
remains unverified. Backend compilation and real imports use CUDA guards and assert
that CUDA is uninitialized. Tests use tiny native modules and mocked collection /
condition processors; installed model weights and the live service are not exercised.

See CPU receipts（非公開証跡） and the updated
[training option table](../reference/validation/moss_training_options_2026-10.md).
No official-weight GPU, live online service or browser quality acceptance is claimed.
Native Hybrid teacher initialization is now covered by [its audit](MOSS_IMAGE_HYBRID_INITIALIZATION_2026_10.md). External VE routing and remaining feature combinations
continue toward the full MOSS integration goal.
The initial broad regression exhausted C-drive temporary storage and failed before
an accepted report could be written. Its own completed-run temporary directory
(87.61 GiB) was removed; the full regression was rerun with an explicit new D-drive
`--basetemp`. The failed infrastructure run is excluded from accepted counts.