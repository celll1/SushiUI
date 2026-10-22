# Iris reference-adapter generation budget CPU audit (2026-10-11)

## Implementation

For requests with ordered image prefixes, the Iris pipeline reads selected adapter
headers before promoting native Vision. Reference adapters must declare one common
image-prefix recipe; its saved token budget is used for generation. Header lookup
does not materialize adapter tensors. Entries with both components disabled and
legacy adapters without this declaration do not select a budget. Unresolved paths
retain the later shared adapter refusal; corrupt headers use lora_load_failed.

Native promotion records that Vision was sourced from the native package. Later
budget changes make an encoder view borrowing the exact same decoder, Vision and
parent, rather than loading weights again or mutating earlier views. A subsequent
prefix request without a reference adapter uses the central automatic budget,
clamped to the selected Qwen context capacity. Compatible text-encoder overrides
retain this native provenance. Learned Vision bundles retain their immutable
budget and refuse a mismatched adapter budget before owner publication.

Recipe construction and cancellation checks precede publication of replacement
owner fields. Native metadata-budget failures do not install Vision or adapters.
The generation session now receives the actual request's image-prefix mode:
text-only requests check native caption/tokenizer compatibility, while requests
using images also enforce the full recipe and frozen Vision identity. Unused
Vision/budget differences therefore do not refuse valid text-only generation.
Resume checks remain fully strict and are not weakened by this request mode.

No API parameter/default or frontend contract is added. Existing loras JSON and
ref_images multipart fields carry the selection and references. Public reference
LoRA training admission is still pending; this completes the custom-budget
inference wiring needed before that admission can be enabled.

## Implementation table

| Surface | Implemented and bounded CPU evidence | Remaining acceptance |
| --- | --- | --- |
| Exported reference LoRA budget in generation | Actual learned mixed transformer/text LoRA, budget 8, native source or learned Vision bundle, all four multipart operations, exact learned-prefix encoding oracle within 2e-5 relative/2e-6 absolute tolerance and gallery publication. | Official weights/GPU; all six families/component combinations through HTTP; stacking, Control/style/U-net/accelerator combinations. |
| Native Vision reuse and automatic reset | Native/E4M3/E5M2 decoder bytes/object, Vision object and CPU RNG retained across automatic -> 8 -> 12 -> automatic views. Compatible TE override retains native budget provenance. | Physical official-weight RAM/GPU and other override/source-error cases. |
| Conflicting recipes, immutable bundle, context capacity and cancellation | Failures precede owner mutation; HTTP conflict/bundle refusal is 422 iris_reference_invalid with no gallery row. Corrupt adapter header is 400 lora_load_failed with no owner promotion/gallery row. | All malformed declarations, cancellation after publication and process interruption. |
| Text-only request with a different bundle budget | Actual API succeeds and learned text encoding matches; the same selection with image prefixes refuses before encoding/gallery. | All unused-Vision differences and stacked adapters. |
| Header-only negotiation | A header-only stub rejects tensor materialization; normal, disabled, legacy and missing paths are exercised. | Network-mounted file performance and file replacement races. |

Source Vision on first native promotion is still privately loaded using the
selective-source implementation. Budget views borrow it, so they are not a second
Vision/decoder allocation. The persistent owner reflects the latest view; callers
must remain serialized under the existing generation coordinator.

## Verification and scope

Final related regression: **92 passed in 43.30 seconds**, including 23 new budget
cases and reference_adapter_artifacts, reference_source,
reference_generation_loading and reference_generation_api. All changed backend
files passed py_compile and API-first real imports. CUDA initialized: false.
The only warning is the existing anyio pytest assertion rewrite warning from
API-first imports. The first 17 budget cases passed, followed by
90 related passes. Two added request-mode cases initially failed while constructing
the fixture: the existing exporter correctly forbids changing a loaded bundle's
recipe. Those cases now build a valid budget-12 bundle from a native base rather
than editing an immutable loaded bundle. No exporter guard was removed.

All changed backend files are checked with repository-venv py_compile and API-first
real imports using CUDA trigger stubs. No frontend/server command was run. Existing
frontend static-review receipts still apply; owner build/type-check/browser and
public reference LoRA training/sample/latest/semantic-state acceptance remain
pending. Main is untouched. Training census counts and public capability flags
are unchanged. This supersedes only the custom-budget inference pending gate in
the reference-adapter artifact audit; the larger integration goal remains open.
