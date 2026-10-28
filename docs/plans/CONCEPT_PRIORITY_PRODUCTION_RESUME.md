# Audit and activate concept priority for a changed production dataset

Status: audited, merged and production finite updates verified, 2026-10-28. The initial plan was committed before product edits.

The owner authorized resuming run185 after adding dataset items, enabling exposure
priority and natural-language matching in its saved YAML, and setting only this
run's training sample shift to 1.0. Preserve CNN epsilon1e-10, all other data/settings,
source weights and named optimizer moments. Do not edit the original checkpoint.

1. Audit current main, stopped state and current DB metadata. Check exact admission
   and real-data classification without opening any real images. Store private paths,
   captions and original/effective config evidence only in ignored local output.
2. Fix the simultaneous changed-dataset/concept-config guard: under existing policy,
   a proven image-set change may start a fresh epoch only at a safe optimizer seam.
   Preserve strict and unchanged-dataset refusal, reject pending gradients/runtime,
   online journals, ledger and packed migration. Keep step/moments/history/seed.
3. Add focused CPU regression and shared-trainer fresh-epoch tests. Compile and
   really import changed modules without initializing CUDA. Prior physical GPU
   equivalence evidence remains bounded and is not a quality claim.
4. Safely integrate verified changes into current main, keeping owner edits. Persist
   least_mean, script_aware, automatic canonical-name discovery and NL matching;
   sample.anima_timestep_shift=1.0. Preserve all other semantic YAML values.
5. Send start once only after admission gates. Verify current full dataset fingerprint,
   new epoch, 942 named moments/0 fresh, CNN eps1e-10/194FP32, finite real updates,
   actual exposure ordering/NL membership and initialization/iteration load. Do not
   restart a live run for repeated probes. Training shift/distribution stay unchanged.
6. Commit sanitized audit/spec results. Retain scripts/logs/config/sources/images;
   no additional artifact deletion is authorized. No backend restart is required for
   a freshly spawned worker reading the merged source and free-form YAML endpoint.

Shared admission stays in BaseTrainer with existing fingerprint/optimizer ownership;
no Anima-only bypass or checkpoint metadata rewrite. MOSS immutable journal owners
keep their own continuation proof and are excluded from the new mid-epoch transition.

Real metadata audit found a script-aware collision between automatically discovered
canonical names differing by dash/space. Keep its ambiguity refusal; do not merge
identities. For this production activation choose indexed word matching plus automatic
discovery, which retains case/width/underscore normalization. The physical GPU and
CPU evidence still apply within their documented scopes. Record priority stage timing
and mode in production logs without raw captions or dataset paths in tracked docs.

Final results: [production audit](../audits/CONCEPT_PRIORITY_PRODUCTION_RESUME_2026_10_28.md).
