# Caption field selection — 2026-11-02

The training-field selector could hide `caption` while offering tool provenance
and aesthetic classification strings. Both failures were in backend field
discovery; the frontend displayed the supplied category.

## Cause and repair

- The caption-types endpoint grouped by category, format and source field, then
  took category and format from the first group. An empty caption classified as
  metadata could therefore hide all populated rows of the same field.
- The summary now merges category across groups: an eligible training group
  keeps the field trainable. Format follows the count-weighted majority of
  training rows; ties are natural language. Existing total counts and weighted
  match rates retain their all-row meaning.
- Name-based metadata detection now covers `caption_provenance`, `aesthetic`,
  `image`, `split_merge`, and `manual_correction` namespaces. The summary also
  applies this rule to previously indexed rows without a destructive rewrite
  or a full dataset scan. It checks both caption type and source path.
- Training and random-caption preview share primary selection. Metadata and
  blank values are excluded; automatic order is tags, natural language,
  caption, then other training fields. An explicitly selected type never
  falls back to an unselected type. Missing selected content produces an empty
  training caption; preview returns 404 when no eligible content exists.
- Snapshot schema 3 prevents reuse of caches containing the older fallback
  selection. Auxiliary captions and audio lyrics retain their separate paths.
- The frontend preserves existing selections, warns about unavailable fields,
  discards late responses after a dataset switch/unmount, and exposes load
  failures with Retry. Its radio group is scoped to the dataset.

## Verification

- CPU regression: **96 passed**, covering mixed empty/populated fields,
  weighted format aggregation, old metadata rows, explicit selection,
  missing fields, training snapshots, preview parity, cache revisions,
  scanner reconciliation, sidecar editing, and compact-caption compatibility.
- Frontend contracts: **143 passed**, including real component handlers for
  caption selection, unavailable selection retention, stale responses, errors,
  retry, and unmount.
- Changed backend source files passed `py_compile` and real imports. CUDA
  initialization was stubbed and remained false. OpenAPI YAML parsed.
- Final isolated frontend type-check passed with zero diagnostics; the
  production build passed with exit code 0. The serving `.next` was untouched.
- A read-only connection to the production dataset index confirmed the
  corrected candidate set and an explicit caption selection against its source
  row. Counts, item identity and content hash are retained only in ignored local
  evidence. No real dataset image was opened.
- Source review followed the dataset editor's selection/save flow, request
  types, error and stale-state handling. Live browser acceptance after backend
  deployment remains pending; no live-server success is claimed.

## Deployment boundary

The owner requested no restart, and run185 was active during verification.
No server restart, training stop/start, dataset-config save, production DB
write, source-sidecar edit, GPU generation or optimizer change was performed.
The code will be available after a later backend restart; the running worker
keeps its existing loaded code and in-memory dataset.

Verification used installed dependencies. Isolated build output is tracked in
the ignored probe ledger and proposed for cleanup after verification; nothing
was deleted. The owner's pre-existing frontend package hash change is preserved.
