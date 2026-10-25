# Training system audit and acceptance protocol

## Scope and production boundary

Audit the complete training lifecycle for the 19 registered architecture handlers,
plus standalone VAE-decoder, tagger, style and captioner training. Begin from
`292cf16c5`. Keep the existing production run running during inspection,
implementation and CPU checks. Production currently uses CNN optimizer epsilon
1e-10; a future resume must preserve this setting and every unrelated parameter,
sample setting, dataset policy and optimizer moment.

Cover API/defaults/OpenAPI/YAML/UI persistence and admission; dataset scans,
concept planning, bucketing, latent/text/host caches; native conditioning,
objectives, loss and gradients; optimizer/precision, accumulation and MNT;
adapters, EMA, ReLoRA and Control; checkpoint/offload/OOM paths; sampling,
atomic save, named optimizer/runtime continuation, cancellation and telemetry.

## Evidence and implementation method

1. Reconcile registry, declared method/feature contracts, real consumers and
   existing tests. Inventory all central training defaults. A token reference
   is not proof of consumption or support, and a declaration is not GPU acceptance.
2. Publish a reproducible architecture/method/feature census and ownership map.
   Record refusal reasons and specialized native paths; do not enable options
   merely because a generic implementation exists.
3. Inspect startup and per-update CPU costs: repeated metadata or parameter
   walks, concept/bucket construction, dispatch, host/device synchronization,
   logging and checkpoint work. Use synthetic CPU fixtures before changing
   execution; preserve ordering, RNG, gradients, numerical behavior and resume ABI.
4. Make bounded, evidence-backed fixes and refactor shared policy at its existing
   owner. Keep tensor geometry, objective, modality and artifact details in native
   ports when their semantics differ. Document shared versus individual ownership
   and the reason for each retained distinction.
5. Review suspected dead code against dynamic registries, getattr/import paths,
   CLI entry points, tests and extension hooks. Delete only proven obsolete code;
   static non-reference alone is insufficient. Remove stale scaffold descriptions.
6. Test changed boundaries and representative shared consumers. Run py_compile
   and real CUDA-stubbed imports for backend edits, asserting CUDA remains
   uninitialized. Review frontend contracts/defaults/state/error/cancel paths;
   run installed type/build tooling if frontend sources change. Install nothing.
7. Record findings, measured CPU costs, fixes, limitations, source SHAs and test
   evidence in a maintained audit. Refresh the shared probe inventory before
   large artifacts, after batches and before handoff. Preserve evidence and
   source; propose measured cleanup instead of deleting without permission.

## Grouped GPU gate

Prepare a finite case list with affected architectures/modes, identical starting
weights and RNG/data, reference/candidate comparison, speed/VRAM, forward/loss,
gradients/actual updates, save/reload/named continuation and release checks.
Avoid an unbounded architecture-by-option matrix. Previously accepted cases
remain historical evidence, not acceptance of new compositions. General-only
metadata/path admission must precede any agent-operated real image read.

Do not interrupt production for documentation-only fixes or purely CPU costs.
Only after CPU gates pass and concrete GPU-required changes are ready, use one
coordinated stop window for the grouped cases. Capture a fresh source/config/
sample/optimizer protection manifest and actual boundary; never reuse a prior
resume request. Resume the original production weights and optimizer with the
current epsilon and unchanged unrelated settings, then verify finite actual
updates and complete named state restoration. Do not claim recovery from an
accepted start or an initialization counter. No additional automation is created
by this protocol.

## Delivery and integration

Commit this protocol before implementation. Deliver architecture and lifecycle
coverage tables, resolved and unresolved findings, shared/native ownership
reasons, reproducible CPU evidence and a separate bounded GPU queue. Commit
changes with the agent trailer. Check the latest concurrent main before any
integration, preserve owner changes and use a non-destructive integration path.
Report CPU/source/GPU/UI evidence separately and do not imply exhaustive
physical GPU acceptance of every option/model.
