# MOSS native reference dataset-selection rebase

2026-10-20, `codex/moss-image`, base `3fcccc134`. CPU/static acceptance.

## Implementation table

| Surface | Implemented | Boundary |
|---|---|---|
| Public contract | Existing `resume_dataset_change_policy=rebase_remaining` works with native Qwen references; POST/PUT/YAML and the existing UI selection remain available. UI explains ordered paths, decoded RGB and metadata-only PNG changes. | Requires a checkpoint saved in this mode, its ordinary training state/optimizer and its batch ledger. Old static-reference runtime recipes do not silently upgrade. |
| Reference identity | The provider hashes ordered canonical reference paths plus native decoded RGB receipts into the shared optional `REFERENCE_IDENTITY` field. The ledger includes it in dataset/history and batch-resolution hashes. | Target pixels and captions retain the shared ledger semantics. This adds reference conditioning identity, not a new target-image hash policy. |
| Selection changes | Shared ledger add/remove/reselect logic preserves completed-prefix records and schedules only remaining obligations. Retained/reselected reference changes in recorded ledger history refuse. | History follows the shared active-epoch ledger; new epochs retain the existing shared planning semantics. Online collection and resolution curriculum retain their shared rebase refusals. |
| Runtime compatibility | Rebase-enabled runs declare `moss-native-reference-ledger-v1` source ownership instead of a global selected-dataset hash; the processor and all remaining runtime policies still match exactly. | Existing/strict reference runs preserve their prior global source-manifest recipe. A dataset change never bypasses ordinary model/optimizer/runtime ownership checks. |
| Epoch reload | Fresh item dictionaries regain verified reference identity after dataset reload. References are checked against the per-run bindings before further processing. Per-run configuration clears stale private identities. | Pairing/content changes within a run still refuse; no target-image reference fallback. |
| Shared paths | LoRA/Full/FP32 ReLoRA/Control; live, frozen swap, bounded CPU prefetch and pre-encoded cache paths; selected MNT/GAS/EMA and mutable visual ownership. | CPU tiny native modules only. Broader combinations and physical GPU/browser acceptance remain pending. |

## Verification

**196 unique CPU cases passed**, including **57 new reference-rebase cases**; no failures/skips. **236 frontend contracts passed**. Isolated type-check and production build both returned **0**. OpenAPI parsing and census compile/real load succeeded; the updated census covers **409 top-level defaults / 449 rows**, with four standalone VE fields pending/refused.


See machine-readable evidence（非公開証跡） and
[all training-option assessments](../reference/validation/moss_training_options_2026-10.md).
Tests exercise actual training/optimizer restoration and batch-ledger selection
changes, check completed-prefix/no-replay obligations, reject retained/readded RGB
or ordered-pairing changes, accept PNG metadata-only changes and validate actual
epoch reload plus old-runtime refusal. Existing reference/cache/buffer paths and
the architecture-neutral ledger have regression coverage. Backend compilation and
real imports use the repo venv with CUDA entry points guarded; initialization is
asserted false. No GPU query, server lifecycle action or dependency installation.

UI source review covers the existing policy selector/default/restore/request flow,
the mode-specific help text and normal cancellation/error handling. Frontend
contracts, isolated type-check/build and browser acceptance are separate results;
live browser interaction has not been performed.

## Remaining goal work

Native-reference online collection is now covered by the [online audit](MOSS_IMAGE_REFERENCE_ONLINE_2026_10.md); online dataset rebase remains refused. Downloaded
items must not implicitly become their own reference images. External VE routing,
teacher initialization, broader feature combinations and official-weight GPU
quality/performance remain work toward the full MOSS goal.
