# MOSS online collector RNG isolation

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `93994ecd`.

MOSS image collectors now receive a private Python RNG derived from the verified run seed and a versioned domain. Weighted path and query selection use that stream. They no longer consume the training thread's Python RNG when the background worker runs. The optional internal collector dependency preserves the module-RNG default for other architectures; it is not a new REST parameter or user-selected default.

| Surface | Implemented behavior | CPU acceptance / boundary |
|---|---|---|
| Query sampling | Independent weighted path/query draws; deterministic per-seed stream | Independent weighted/query oracle for four seeds; exhaustion, replacement and cycle reset; legacy default stream preserved |
| Real worker | Production `_worker`, page handling, post processing, bucket assignment, compressed buffer, drain and metrics | Threaded tests replace only client/monitor dependencies and shorten idle waits; each training step forces new worker draws and requires the global Python RNG to remain unchanged |
| Three RNG streams | Collection does not advance Python, NumPy or Torch training RNG | Explicit before/after state comparisons during repeated real-worker collection |
| Four training methods | LoRA, Full, conditional FP32 ReLoRA and native Control with packed parent-hybrid models, live Qwen, MNT2/GAS3 | Real-worker warmup/normal curriculum, REPA, generated/outpaint conditions, saved artifact generation and pending-gradient continuation |
| Drawn seed | A saved seed replaces the newly drawn seed before collector construction; the strict signature follows the verified restored seed | Seed=-1 actual continuation; the test checks the collector's initial state against the restored owner seed; an explicitly changed configured seed still refuses |
| Compatibility proof | Collector RNG format is bound in the MOSS runtime recipe and crop journal policy | Missing legacy RNG recipe or journal proof refuses exact continuation; cropped and ordinary noncrop MOSS paths exercise the contract |
| Generation / API | Existing request options and defaults; no new endpoint/field | Trained artifacts reload through production CPU generation; ordinary generation weights do not rely on collector state |

Older MOSS online checkpoints without the private-RNG contract require a fresh run for this exact continuation contract. Other architecture collectors retain their existing default unless they opt into the internal RNG dependency. MOSS online collection without crops gains isolated query sampling and the versioned recipe, while its existing volatile batch-splice behavior remains unchanged.

Recorded epochs use their saved inputs and schedules. The collector stream/buffer is intentionally not restored for unrecorded future inputs; those collect fresh queries/images after resume and cannot promise equivalence to an uninterrupted run's future network arrivals. Live network/API behavior, external service availability, every collector knob and arbitrary option cross-product remain unaccepted. New model integration uses tiny production CPU models/codecs/optimizers in FP32 with frozen packed weights and explicit materialization where required. No CUDA context, official weights, real network or backend/frontend server is used. GPU quality/VRAM/speed and owner semantic frontend build/browser acceptance remain pending. The full MOSS objective remains active.

Exploratory seed=-1 testing found a separate strict-resume defect: optimizer runtime restored the saved run seed after the batch signature was initially constructed, but only concept runs refreshed that signature. MOSS nonconcept drawn-seed signatures now follow the verified restored seed before strict comparison; configured-seed validation and concept handling remain intact.

Final validation: **243 CPU cases passed with no skips** across seven modules, including all **26 new RNG/real-worker/seed-continuation cases**, existing online/curriculum/concept replay, shared seed shufflers, mocked HTTP client and packed learning-rate continuation. Explicit `-m py_compile`, real API/trainer/handler/collector/new-test imports, unchanged SSOT, all 15 crop/curriculum plus 31 online schema defaults/nullable omissions and CUDA-uninitialized assertions passed. RNG fields remain internal rather than REST parameters. Frontend code is unchanged; owner semantic build/browser acceptance is unperformed. The census remains 406 defaults / 446 rows, 49 shared-unexhausted and eight pending/refused, with seed and online assessments updated. Failed exploratory logs are excluded from the final accepted receipt.

The earlier [online curriculum audit](MOSS_IMAGE_ONLINE_CURRICULUM_2026_10.md) retains its historical cutoff. This audit supersedes its identified global query-RNG sharing gap within the tested transport-mocked real-worker scope. Source/log hashes are recorded in the receipt（非公開証跡）.

Frontend code is unchanged. Static review checked the existing request types and create/edit error-detail fallback in `TrainingConfig`, plus failed-run status handling and existing log/monitor operations. No new REST field, default-arrival state, asynchronous frontend operation or cancellation path is introduced. Owner semantic build/type-check and mounted browser acceptance remain separate.

Main was inspected read-only at `4ca8280e`; shared rewiring/training/Anima paths had no additional uncommitted changes, and there is no newer shared U-Net implementation to port in this milestone.

Broad client regression exposed an older mock-processor fixture that accidentally appeared to be native Fovea: arbitrary MagicMock attributes were truthy and its source-pixel cap became a MagicMock instead of a number. The shared nonnative AutoProcessor fixture now explicitly declares `is_native_fovea_processor=False` and no pixel cap. Existing tensor/no-file assertions are unchanged; no tagger production code is modified.

Follow-up (2026-10-19): nonzero MOSS online whole-caption dropout now has a separate source/epoch/run stream. Active changed caption/prefix semantics bind runtime and journal policies; unaffected defaults retain the prior contract. Candidate limits count actual returned posts rather than page-size estimates. See [the caption/options audit](MOSS_IMAGE_ONLINE_CAPTION_2026_10.md). Earlier verification counts and boundaries above remain historical.
