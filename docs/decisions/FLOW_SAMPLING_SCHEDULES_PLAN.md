# FLUX.2 / Z-Image sampling schedules — 2026-10-28

Base: main3faf08e84. Product work starts only after this plan is committed in
the requested separate managed worktree. Run185 remains running during CPU work.

## Scope and ownership

1. Correct FLUX.2 preview mu to the pinned BFL piecewise formula. Generation and
   training previews call one architecture-owned helper, counting packed target
   tokens only. Pass the official explicit 1..1/N sigma grid in every generation
   and preview route; retain the upstream use_flow_sigmas exception.
2. Correct Z-Image Euler terminal-zero duplication by passing that explicit base
   grid. Keep the released Turbo fixed shift3/dynamic-off and model calibration.
   Generation and preview call one architecture-owned schedule entry point.
3. Share validated step/grid construction and config-preserving scheduler cloning
   in core/inference. Keep FLUX empirical mu and Z calibration outside that generic
   layer: Anima fixed shift, Qwen terminal, MOSS snapping and inverse-time models
   must not inherit a new schedule accidentally.
4. Preserve complete scheduler configuration in Z loading and training preview,
   and isolate preview/request scheduler state from the source/training instance.
   Handle advertised Z Euler-a/Heun by capability rather than class-name strings.
   A bounded Heun adapter may map an audited Euler boundary grid into the native
   repeated predictor/corrector layout; preserve its step implementation and
   reject incompatible options explicitly. Verify edit suffix indexing and state.
5. Remove superseded private duplicate formulas/fallbacks where there are no
   supported callers. Update meaningful tests/probes that bind those seams.
   No API fields/defaults, loss, training sigma distribution or optimizer change.

## CPU gates (run185 stays running)

- Pinned upstream formula/grid oracles over token/step boundaries and static /
  dynamic / terminal / exponential-linear / stochastic scheduler configs.
- Actual generation-loop and preview dispatch tests, full config round-trip,
  source immutability on success/error/cancel, edit start/strength and Heun layout.
- Native and swapped codec target-token counts, no reference/coarse token leakage.
- Focused and related existing CPU suites with CUDA unavailable; changed backend
  py_compile and real imports under CUDA trigger stubs; API/defaults unchanged.
- Frontend type/build verification with installed dependencies when practical;
  keep the serving frontend/.next and owner's .package_hash bytes untouched.

## One GPU window

Prepare executable bounded probes before any stop. Model inventory currently has
no FLUX.2/Z-Image official weights; an owner path question is pending. Without
those weights use tiny real architectures and synthetic conditioning/inputs, and
state that official-weight visual quality remains unaccepted. Do not download
large new models or select a user model drive silently.

Batch both models' old/new/reference schedule and velocity loops, edits, seeded
stochastic route and Heun as supported; test finite tensors, reference agreement,
time/peak allocated/reserved VRAM, one training update plus preview and another
update with original scheduler/RNG/modes restored, cancellation and release.
Use generated synthetic images, not unadmitted real dataset images. Never run
CUDA-specific tests while run185 owns the GPU. Preserve all failed attempts.

If stop is necessary: fresh original full-data params/sample/YAML/source snapshot,
one graceful stop, protect the matching weights/942 named optimizer states and
CNN eps1e-10/194 FP32 group contract. Keep that one stop window while fixing and
retesting; no validation matrix expansion. Commit candidate, reconcile concurrent
main safely and preserve owner changes, publish via one dedicated restart only
if needed, verify contracts, resume the original full run once. Verify actual
step>=protected+2, finite loss, 942 restored/0fresh, correct source and original
settings (including sampling shift3/save5000/HF keep1), first_optimizer_update.
Long waits use phase-based ETA handoff only if explicitly authorized; no fixed
five-minute polling. An accepted/unknown start is never blindly repeated.

## Deliverables

Plan commit; implementation/specification with shared-vs-native reasons; CPU/GPU
sanitized receipts and explicit acceptance boundaries; exact production recovery
proof; docs/feature map updates; commits and safe integration into latest main.
Register/refresh ignored probe inventory before artifacts. No artifact deletion
without separate authorization. No subagents (Astra repository rule).

## Execution status

Implementation, CPU142/frontend89/type-check and bounded fixed10 GPU cases are complete. Original full-data run185 recovery remains pending after main publication. See the [audit](../audits/FLOW_SAMPLING_SCHEDULES_2026_10_28.md) for failures and precision/official-weight limits.
