# MOSS frozen external VE assets in primary checkpoints

Update: inherited frozen SigLIP2 reference losses, buffers, continuation and previews are now covered by the [reference follow-up](MOSS_IMAGE_EXTERNAL_REFERENCE_2026_10.md).

MOSS Full, LoRA/ReLoRA and Control checkpoints now retain an inherited frozen
SigLIP2 asset. Generation automatically resolves that asset from the model or
active adapters/Control. This does not enable external-VE reference training:
its public path/update/LR/routing fields remain refused, and inherited external
assets currently permit text-only training. The full MOSS goal is incomplete.

| Surface | Implemented | Boundary |
|---|---|---|
| Namespace | Strict separation of `text_encoder.__moss_external_vision__.` from Qwen Full weights, factor dictionaries and Control state | Declared payload, floating finite tensors, exact canonical state digest, SigLIP2 keys/shapes/header, processor/config/checksum and target width must agree. Orphan metadata/tensors refuse. |
| Full | VE metadata and tensors in normal/sharded primary checkpoints; Qwen Full and VE load independently; VAE/Qwen locators retain existing rules | The VE is self-contained; other components still require locators unless their existing bundle options are used. |
| LoRA/ReLoRA | Frozen asset accompanies normal factors and cumulative ReLoRA exports; resume strips only validated VE tensors before exact factor-scope checks | Exact merged-base companions and normal optimizer/runtime sidecars remain required. A VE-only trainable run is not enabled. |
| Control | Primary save/load, native Control plus language adapters, and direct codec re-save retain the VE | Direct codec re-save requires the source primary file while the separate VE is not materialized in that Control object. Missing/changed sources refuse; training writers carry the owned VE directly. |
| Ownership/continuation | Frozen asset identity joins the run recipe; adoption checks the saved source, and failed checkpoint loads restore prior VE ownership | No external VE optimizer ownership or mutable-VE continuation is claimed. Native Qwen visual training remains a distinct route. |
| RNG | Lazy training hydration and geometry validation preserve CPU RNG; source/processor/state restoration is local-only | This is serialized CPU ownership evidence, not GPU memory/throughput acceptance. |
| Generation selection | One compatible full asset from active adapters/Control, otherwise the model; one matching-lineage descendant can supersede the model's asset; conflicting active states or incompatible resident selection refuse | Factors and Control residuals retain their strengths/windows. The full VE is fixed for the entire generation. Zero-strength/disabled adapters contribute no selected VE. |
| Source changes | Loaded model record, lazy training load, post-selection hydration and Control copy revalidate the expected asset | A missing/replaced declared model asset cannot silently fall back to native Qwen. |
| API/UI/defaults | Existing generation fields, automatic receipts, and model/active-artifact default guidance; LoRA strength and component flags move to the SSOT without numerical changes | No new generation/training parameter. MOSS factor parsing and Pydantic defaults use the same SSOT values; training external-VE controls remain unavailable. |

## CPU evidence

Actual four-method runs cover ordinary updates and MNT2/GAS3 pending-boundary
continuation, removal of the original VE and then the base's VE payload,
checkpoint/runtime/optimizer sidecar relocation, native/merged ReLoRA export,
strict reload and automatic reference generation. Model and optimizer tensors
use independent baseline/resumed comparisons at `atol=rtol=1e-6`.

Qwen Full plus VE is tested in single/sharded files. Qwen-only LoRA/LoHa/LoKr/
DoRA assets retain adapter-window conditioning. Corruption, width, owner
rollback, active conflicts, disabled files, source replacement and Control
re-save tests keep strict assertions. Earlier fixture-only omissions of
optimizer sidecars and constructor accumulation settings were corrected; failed
reports are excluded. A pre-existing preset source test was updated to assert
the shipped shared adapter/Control and low-rank method gates, without changing
the training UI logic or dropping its roundtrip/exclusion checks.

**466 unique CPU cases passed** (462 regression cases plus four additional
public-API primary-artifact cases), with no failures/errors/skips in accepted
reports. The latter uses actual Full/LoRA/ReLoRA/Control checkpoints through
API parsing, executor, automatic VE selection, generation and PNG persistence.
Backend sources and the earlier test-module prefix are unchanged between reports.
**260 MOSS/learning-rate and 12 shared frontend contracts passed**; isolated
type-check/build both returned zero. Accepted reports and exact source hashes are recorded in
`data/moss_external_assets_cpu_2026-10.json`. The guarded runner compiles changed
Python and performs real API/trainer imports, then asserts CUDA remains
uninitialized. No server lifecycle operation, GPU query, download or dependency
installation occurs. Frontend contracts, isolated type-check/build and source
review are recorded separately; browser and official-weight GPU quality remain
unperformed. Remaining work includes external reference/loss/cache/preview
execution, VE gradients/optimizer/EMA ownership, mutable-VE strict continuation
and the corresponding public training API/UI.
