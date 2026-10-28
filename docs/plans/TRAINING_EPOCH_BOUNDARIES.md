# Training epoch boundaries

## Plan

- Preserve run185 and all sampler/optimizer/epoch-budget state while correcting monitor presentation.
- Distinguish dataset-local epoch (the configured epoch budget) from a cumulative display epoch across explicitly logged dataset resets. Do not count an ordinary resume as a new epoch.
- Read bounded initialization log prefixes for legacy reset evidence, cache completed prefixes, and combine them with all metric epoch/session ranges. Never expose log contents or local paths.
- Return completed boundaries only; preserve repeated local epoch numbers across dataset segments and exact reset steps. Remove duplicate catalogue/first-update resume markers.
- Render epoch and resume lines at their true step with separate visible strokes/labels when they coincide; share this rendering across charts.
- Add CPU regressions for reset, normal resume, rollback and incomplete epochs; run backend compile/import and frontend contracts/type/build. No GPU or production lifecycle operations.
- Backend publication requires a future authorized restart; do not stop the live run merely to publish a presentation change. Record that deployment boundary honestly.

## Acceptance

Current run evidence: local dataset epoch is 1 after a confirmed reset at step139399, not a completed traversal of all new data. The monitor must distinguish that meaning from the prior dataset segment. Counts and training schedule must remain unchanged.

## Implementation

Shared CPU timeline reconstruction, optional API metadata, segment-aware frontend merging and shared SVG markers are implemented. Verification and deployment boundary are recorded in [the audit](../audits/TRAINING_EPOCH_BOUNDARIES_2026_10_28.md). Production publication is intentionally pending a future authorized backend restart; run185 stays running.
