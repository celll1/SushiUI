# Iris Control saved-summary settings (2026-10-12)

Control's training panel now inspects the selected Iris checkpoint headers,
shows saved summary dimensions, offers retry after inspection failure, and
requires explicit application of the saved settings. Path/method checks and
cancelled-response guards prevent stale results from another selection.
Applying settings removes legacy summary aliases, enables summary reuse and
copies saved dimensions. It preserves region flags (including legacy aliases)
and DiT ownership; no API defaults changed. Missing summaries cannot be newly
enabled in Control, while an already enabled invalid setting can be disabled.
Frozen dimensions cannot be edited; the explicit action corrects a mismatch.

## Public runner correction

The first public test run passed full-frame Control but rejected both region
Control cases. Iris's checkpoint-depth validation received no training method,
so it applied the Full/LoRA train_unet requirement. The runner now records the
resolved network method before Iris preflights. This preserves the intended
Control exception without weakening Full/LoRA admission. Standard Control's
independent copied branch remains trainable; the saved RGB base summaries are
frozen and excluded from the optimizer.

## Evidence and limits

- Four public request → YAML → process → actual runner cases cover Standard /
  LLLite × full-frame / region, train_unet=false and saved rank3/tokens2.
  Each performs an actual CPU update and checks unchanged base summary bytes,
  no base-summary gradients and optimizer exclusion.
- Two public request and raw-YAML cases retain Full/LoRA's train_unet refusal.
- Existing missing-summary and mismatched-rank refusals, Control lifecycles and
  header-only inspection tests remain covered by scoped regression runs.
- TSX syntax parsing and static review cover API response types, central defaults,
  model/method changes, cancellation, retry, explicit settings and ownership.
- Backend compilation, real API-first imports, exact OpenAPI field description
  equality and untouched CUDA are checked separately.

The corrected public / Control runner / region regression run passed **107 tests
in 110.42s**. The initial run also passed **64 existing Control lifecycle / header
inspection tests**; its two public region failures led to the runner correction
above. The checkpoint-prefix run passed **39 existing tests**. The final new-test
run passed **6 tests in 5.36s**, after correcting refusal-test setup to exercise
both request validation and raw-YAML admission. Across these runs, six new and
206 distinct existing tests passed. These small CPU
fixtures do not establish official-weight GPU quality/performance, every topology
or packed/reference combination. Owner frontend build/type-check/browser
acceptance remains pending. No live server was started or restarted.
