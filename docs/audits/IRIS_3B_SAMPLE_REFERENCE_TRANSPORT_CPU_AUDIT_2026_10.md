# Iris ordered sample reference transport (2026-10-11)

> Current public Full reference/Vision admission supersedes historical refusal notes below; see [the public Full audit](IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md). Other-method, generation and GPU gates remain open.

## Implemented surface

OpenAPI now declares reference_image_paths as a nullable ordered string array
on create/edit and live sample prompts, separate from singular diagnostic
reference_image_path. Request validators preserve all legacy string fields and
refuse arrays/numbers on those fields; only the prefix field accepts arrays,
whose elements must be nonempty strings. Create/edit require Iris,
full_finetune and use_reference_images when the prefix list is active. Current
public reference/Vision flag admission remains refused, so this transport does
not yet expose a usable new public reference training feature.

[training_sample_images.py](../../backend/api/training_sample_images.py)
persists each temp upload in run-owned sample_inputs with content-addressed names
and atomic replacement, preserves order/duplicates, copies caller arrays and
retains ordinary existing paths. Missing ordered uploads fail saving rather
than silently drop conditioning. Legacy missing singular diagnostic uploads
keep their warning/empty behavior. Scratch files are cleaned after failures.
Create/edit turn invalid ordered uploads into400; malformed JSON values receive
normal request validation errors. No new default is introduced; sample prompt
defaults remain in param_defaults.py.

The live endpoint validates reference-conditioned Iris Full selection before
copying assets, preserves revision conflict handling and writes resolved owned
paths to YAML, database and file RPC. Missing live uploads leave the saved YAML
and desired revision unchanged. Per-image publication is atomic; unsuccessful
multi-image updates may leave unreferenced content-addressed assets, but do not
replace the active prompt configuration.

## Bounded evidence

[iris_3b_sample_reference_transport_test.py](../../backend/tests/iris_3b_sample_reference_transport_test.py)
uses actual ASGI create/params/edit/live endpoints, SQLite records, temporary
images, generated YAML and live file RPC. Only public training admission is
substituted by the existing reference fixture; no source/encoder/sampler/math
substitute is used. Created assets survive temp cleanup, ordered edit and live
uploads persist, missing uploads leave prior config intact, and returned owned
paths reach real Full shared step-zero/scheduled Qwen/RGB previews and PNG
metadata. A live-process inventory stub admits the route without spawning or
controlling any server/trainer process. This proves transport/internal lifecycle,
not ordinary public flag admission or a real subprocess live-update receipt.

Initial combined verification passed170 cases in23.20 seconds with CUDA
uninitialized. Final verification passed **174 cases in24.95 seconds**, including real live temp
upload ownership after temp deletion and failed live upload preservation of YAML
and revision. API/backend/test compilation and real imports passed with CUDA
uninitialized. Existing anyio/Pydantic .dict() warnings were emitted, plus a
SWIG teardown deprecation; no new functional failures were observed.

## Frontend static review

SamplePrompt now carries optional string[]/null prefix paths, and preview
metadata types carry their JSON string/hash representation. Training create/
edit requests and live prompt edits preserve these fields through existing
object spreads. LiveSampleSettings acknowledges existing ordered paths without
adding an unadmitted control; its length condition is boolean to avoid rendering
zero for empty arrays. Initial pending controls remain hidden. API error/revision
handling, in-flight request behavior and loading/dirty state are unchanged.
Owner build/type-check/browser acceptance is pending; none was run by an agent.

## Remaining work

Public reference-conditioned Full constructor/API admission, dataset/content and
interrupted-window continuation acceptance, ordered upload/reorder controls in
training/live UI and prefix generation transport/model selection remain required.
External Vision path/routing and LoRA/ReLoRA/Control Vision ownership are still
open. Official-weight GPU memory/quality/compositions and owner UI acceptance
remain open. The complete integration goal remains active.
