# Iris saved-summary inspection (2026-10-12)

The existing `POST /api/v1/models/rewiring/inspect` now returns nullable
`iris_partition_global`. It reports saved rank/token geometry, logical parameters,
serialized storage bytes and whether the output projection is packed. Inspection
uses configuration, metadata and tensor headers; it does not load tensor values.
Packed scale positivity, weight finiteness and marker contents remain loader checks.

Single files and shard indices, including missing single-file sibling fallback,
are supported. Metadata/geometry, dtype, missing/extra tensors, packed scale
geometry, shard declarations, missing mappings and directory escapes are rejected.
No API defaults changed. OpenAPI defines the response and a checked count example.

The training editor displays saved summary details. Its existing inspection request
feeds the training panel, which warns about differing dimensions. The explicit
“Use saved summary settings” button enables region/summary training and applies
saved dimensions, removing the corresponding legacy Qwen aliases. It leaves the
user's DiT ownership choice intact. Model changes clear inspection state; cancelled
old requests cannot publish their results. The parent also checks source path and
training method. Inspection errors follow the existing editor error path; an absent
or failed inspection does not fabricate summary settings. Server admission remains
authoritative. Selecting a model does not silently rewrite training configuration.

## CPU evidence

- `iris_3b_global_inspection_test.py`: **25 passed in 7.22s**. FP32/BF16 and
  INT8/ConvRot/FP8 E4M3/E5M2, each single/sharded; no-summary case; seven malformed
  tensor/declaration cases; four malformed indices; actual ASGI endpoint response.
  A header-only `safe_open` proxy forbids `get_tensor`; loader and `load_file` are
  also forbidden during inspection. CUDA stays uninitialized.
- In the preceding combined run, existing `dit_rewiring_inspect_test.py` and
  `iris_3b_global_packed_base_test.py`: **32 passed**. That run totaled 53 passes
  and four failures because the newly added index test treated the save function's
  string result as a Path. The fixture was corrected and all 25 new tests rerun.
- The first endpoint test used incompatible installed Starlette/httpx TestClient
  versions. It was replaced with the repository's ASGITransport pattern; no
  dependency changes were made.
- Changed backend files pass `py_compile` and real API-first imports with CUDA
  triggers stubbed. OpenAPI parses and the example count/storage calculation agrees.
- Changed frontend files pass TypeScript syntax parsing. Static review covered
  API types, existing defaults, explicit action, source changes, cancellation,
  error propagation and method gating. **Owner build/type-check/browser acceptance
  remain pending.** No server was started or restarted.

Main was read-only at `7d24f2933e2fbfeb6c39ce16bd625a2d5564e375` with its preexisting
untracked `cache/`. This change does not establish new official-weight GPU,
training-worker or generation quality acceptance.
