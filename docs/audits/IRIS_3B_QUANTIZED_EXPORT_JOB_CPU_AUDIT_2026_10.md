# Iris loaded quantized export job CPU audit (2026-10-12)

The shared GET/POST `/api/v1/models/export-quantized` job now exports loaded
Iris state through the strict Iris native writer. This supersedes the earlier
UI export job pending notes in the design and implementation plan.

Inventory recognizes ordinary INT8, ConvRot INT8, FP8 E4M3 and FP8 E5M2.
The checkpoint retains trunk, enabled pixel state, topology and owned learned
Qwen decoder/reference bundles. External Qwen assets remain at declared local
paths. Packed decoder tensors unsupported by the strict bundle writer remain
an explicit failure; this job does not silently discard or dequantize them.
Iris has no VAE and generic sibling linking is unused.

Publication stages on the destination volume, links new files without overwrite,
and publishes the loadable file/index last. Failure removes only files published
by this attempt. Existing destination or index, source-tree destinations and
overwrite requests are rejected. The shared model lock, mutation coordinator and
public generation/training busy guard are retained. A decoder/Vision replacement
while the job waits fails before writing. The shared API has no cancellation
endpoint; polling cleanup and stale model response guards do not cancel a job.

Validation used the repository virtualenv and CPU CUDA-init stubs:

- 135 Python tests plus 12 subtests passed, including 13 new job cases and
  existing generic export, Iris quantization and real tiny-Qwen artifact suites.
- Actual ASGI GET/POST job requests round-trip four formats in native/residual
  layouts with exact packed bytes. Learned decoder and reference Vision state
  survive real loader round-trips. Forced sharding reloads the native index.
- Injected publication failure removes staged/published files; existing files
  remain untouched. Component replacement and public busy refusal are exercised.
- Changed backend files pass py_compile and real API imports; CUDA remains
  uninitialized. Five Node tests execute the actual TSX callback/count expressions
  for Iris/Ming/generic requests and current/stale API errors.

Frontend static review covers optional E5M2 types, count/display, hidden sibling
and overwrite controls, destination submission, loading/error/polling and model
identity guards. OpenAPI records inventory and native publication semantics.
Owner frontend build/type-check/browser and official-weight GPU export acceptance
remain pending. The owner's active training run was left untouched.
