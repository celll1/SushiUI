# MOSS external SigLIP2 reference generation

Update: primary-artifact retention and automatic selection are now implemented in the [frozen asset follow-up](MOSS_IMAGE_EXTERNAL_ASSETS_2026_10.md). The table below records the earlier resident-selection milestone.

The existing generation `vision_encoder_path` and resident component selector
now select an external SigLIP2 conditioner for MOSS. Selecting None restores
native Qwen reference conditioning. External VE training remains refused until
optimizer ownership, primary checkpoints and strict continuation are integrated.
The overall MOSS integration goal remains incomplete.

| Surface | Implemented | Boundary |
|---|---|---|
| Selection | Existing multipart field or resident Vision Encoder component; verified SigLIP2 geometry and no feature truncation against active Qwen width; explicit clear | Unknown dimensions cannot switch. Matching cached processor or portable processor metadata is required; no network fallback. |
| Sources | Raw VE safetensors or explicitly selected embedded MOSS VE single/sharded payload; source/state/processor/target-width checks | Production LoRA/ReLoRA/Full/Control writers do not yet emit this VE payload. Automatic selection from their primary artifacts remains pending. |
| Resident reuse | Raw file and selected shard size/mtime stamps, plus target width; changed sources reload after releasing the old VE | Stamps are an ordinary file-update cache, not protection against deliberate same-size/same-mtime replacement. Fresh loads validate canonical weights. |
| Generation | txt2img, img2img, inpaint, outpaint; positive-only reference prefixes, multiple references, CFG/NAG text-only negative roles, complete token budget, independent Qwen adapter-state profiles | Native-reference-trained artifacts refuse a different external processor/conditioner. No claim of pretrained external-reference quality. |
| Composition | Actual floating/packed Qwen text adapter windows, native Control, FP32 vision with BF16 text/DiT | Other structure/style/offload cross-products and official-weight GPU acceptance remain unverified. |
| Lifecycle | CPU residency restored after success, cancellation, encoder failure and token-budget refusal; zero-strength edits report unexecuted references | Resident VE remains selected across requests. Text-only requests consume no VE and emit no VE identity. |
| Metadata | `moss_image_actual.external_references` binds ordered reference RGB identities, source lineage, canonical state, processor, token budget and execution flag; existing VE name/hash fields use canonical VE state hash | PNG/share metadata uses display names rather than local paths. Replaying requires the reference images and selecting the recorded VE asset. Outpaint now propagates VE name/hash from its internal work dictionary. |
| UI/API | Component visibility and switch/clear, four panel descriptions, existing multipart transport and OpenAPI descriptions | No new parameter/default. Training UI and training external-VE flags remain unchanged/refused. Browser interaction remains unperformed. |

## Verification

CPU verification runs actual production pipelines, native Qwen windowed adapters,
Control and the four multipart FastAPI endpoints through ASGI with their real
executor and PNG persistence. Only progress-preview and the GPU coordinator slot
are fixture-isolated; no serving process or real training coordinator is touched.
CUDA is asserted uninitialized before/after the tests. The tests use explicit
owned D-drive temp roots. No server lifecycle operation, GPU query, model download
or dependency install is performed.

**181 CPU cases passed**, including all four real multipart endpoints.
**260 MOSS/learning-rate frontend contracts and 12 shared contracts passed**;
there were no failures or skips in accepted reports. Source/report hashes,
API coverage and frontend results are recorded in `data/moss_external_generation_cpu_2026-10.json`. Earlier
fixture-only PNG argument/component-key failures and the discovered outpaint
metadata regression are excluded from accepted reports. The final tests retain
the failing metadata assertion rather than weakening it.

Frontend source review covers component snapshot revision filtering, compatible
candidate filtering, async switch errors, clearing legacy request paths only
after a successful switch, generation panels/queue/loop transport, reference
upload and gallery receipt display. Existing defaults remain schema-owned.
The isolated type-check and production build both returned zero; browser
operation and official-weight reference quality remain unaccepted.
