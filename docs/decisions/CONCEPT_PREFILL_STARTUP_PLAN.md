# Concept preview and initial prefill CPU optimization plan

Baseline: `089611e5ff6825ab9c7caf71f1a1f0ef19e96465`. Work in the separate `codex/concept-prefill-startup` branch/worktree. Production run185 remains running; no lifecycle POST, server restart, new GPU job or production setting change is authorized in this stage.

## Evidence and candidates

The accepted full production restart took 444.017 seconds. Inclusive spans include concept count preview 225.880 seconds, text prefill 19.836 seconds and latent prefill 91.468 seconds. Two count previews restore the checkpoint seed correctly; do not bypass state admission or invent a saved seed from unvalidated metadata.

1. Profile the current count path on CPU. Share the existing classification/scheduling owners, reusing classification only inside one fixed-geometry, fixed-seed count preview. Keep dynamic geometry, replay, packing and architecture-specific counts on their exact existing paths. Avoid redundant fixed-multiplier RNG construction and duplicate deterministic multiplier draws if measurements support it. Preserve complete execution plans, labels/digests/checkpoint state, source identity and global RNG.
2. Review initial text/latent prefill residency against the already shared coincident-refill policy. Where both shared swap prefills run consecutively, coordinate one main-model/optimizer parking scope rather than restoring them between encoders. Preserve encoder order, scalar encode calls, posterior sampling, exception/cancel cleanup and original optimizer devices. Keep single-prefill and native paths unchanged. CPU evidence proves transfer ownership/order; physical GPU speed/VRAM still requires acceptance.
3. Inspect remaining cache-key, image decode, per-item encoding and transfer work. Document deferred batching/parallel decode/producer-identity candidates with semantic risks; do not change sampling, trainable encoder behavior or cache validity to manufacture a faster result.

## Validation and boundaries

- Commit this plan before source edits. Use the main repo venv and CUDA-stubbed real imports plus py_compile for every changed backend module. No system Python, package installation or subagents.
- Compare counts against the committed previous planner across seeds, epochs, multiplier modes/ranges, duplicate identities, background/tails, natural-language aliases, native batch signatures, replay/packing cursors and dynamic geometry. Assert full execution-plan/state and RNG parity separately.
- Exercise actual trainer wiring and the initial/refill residency owners on CPU, including successful encoding, cancellation and exceptions, fused optimizers, host-resident states, trained/frozen encoders and text-only/latent-only cases. Retain CPU AdamW state/update equivalence evidence.
- Register probe/build roots before creation. Retain configs/source/logs/images and failure history. Separately delete only the owner-authorized prior 7.98 GiB numerical reference after a fresh exact dry run and preservation hashes.
- Benchmark alternating old/new CPU passes with declared fixture, scope and medians. Do not extrapolate CPU count timings or symbolic transfer counts into production restart speed or GPU memory savings.
- Publish shared-versus-native ownership, measurements, residual risks and a finite grouped GPU queue. Future acceptance should compare original Hybrid U-Net/CNN weights/moments and general-only agent-read images, complete startup/prefill time, allocator/driver VRAM, inputs/posteriors/RNG/updates, cancellation/release and final original-data production restoration including CNN epsilon 1e-10. No GPU execution or main merge in this CPU stage.

## CPU stage completed

The exact classification/multiplier improvements and coordinated initial residency are implemented and CPU-verified. Measurements, parity, production continuity and cleanup evidence are in the [CPU audit](../audits/CONCEPT_PREFILL_STARTUP_2026_10_25.md). Shared/native ownership and further opportunities are in the [implementation guide](../guides/CONCEPT_PREFILL_STARTUP.md); the separately authorized physical acceptance is tracked in the [GPU queue](CONCEPT_PREFILL_GPU_QUEUE.md).

## Follow-up GPU stage

The owner separately authorized one grouped pause window, original-setting recovery and safe latest-main integration. Seven physical cases plus one conditional old/old repeat passed, with the invalid text disk-cache probe corrected under the existing concept guard. Main integration and original full-production restoration passed through finite step 73006, 942 named states / 0 fresh and unchanged settings including persisted CNN epsilon 1e-10. Measurements, numerical limits and the 325.797-second first actual update are in the [GPU audit](../audits/CONCEPT_PREFILL_GPU_2026_10_25.md).
