# MOSS priority sampling with epoch crops

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `47da4380`.

MOSS priority sampling now keeps each selected image's epoch crop plan in both the priority and ordinary batches. The generic priority path rebuilt ordinary buckets and the shared crop setup skipped priority runs; this previously required an explicit MOSS refusal. This follow-up connects the two mechanisms instead of dropping the crop.

| Surface | Implemented behavior | Evidence / remaining gate |
|---|---|---|
| Priority order | First matching entry owns an image; entry order and repetition multiplier are preserved | Independent entry-boundary/partial-batch count oracle; actual encoded-image order |
| Crop metadata | Priority and ordinary images keep their CropSpec, original metadata and paired references | Independent VAE crop-pixel oracle and exact latent replay through the shared encode path |
| Physical buckets | Each batch groups compatible crop dimensions; unfittable crop buckets are excluded | Fixed synthetic grouping/count oracle and native/packed parent-hybrid actual training |
| Step planning | Plan every epoch's batch count with separate entry/bucket groups, ordinary buckets and multiplier | Explicit step limits stay authoritative; epoch-derived totals use exact counts rather than the ordinary crop estimate |
| Run contract | Effective priority entries/multiplier/timing are parsed once per run and bind active crop continuation | Changed/legacy policy must refuse before an update; raw configured settings cannot silently override effective train arguments |
| Control API | MOSS Control now preserves `priority_training` in generated YAML | Public create/edit/params/YAML checks; other Control architectures keep their existing emission boundary |
| Control without crop | Ordinary priority-path items preserve their paired reference images | Real condition-tensor checks, pending continuation, and a marked reference policy that rejects legacy state |
| UI / defaults | Existing priority controls remain; MOSS crop help and OpenAPI describe supported priority repetition | No API defaults change; owner frontend build/browser remains pending |

Exact priority-crop planning performs O(epoch count × selected image count) deterministic planner evaluations, with per-epoch progress callbacks and stop checks at each epoch and every 2,048 items. It holds grouped counts rather than all future image/crop plans. CropSpec RNG is isolated from the training RNG. Entries are frozen for the run, including legacy YAML priority sources. Unsupported multiplier/timing values fail before training; existing blank/no-match entries do not create fake priority batches.

CPU training covers LoRA, Full, FP32 ReLoRA and native Control, native floating and packed parent-hybrid checkpoints, live Qwen, MNT/accumulation and pending-gradient continuation. This is not official-weight GPU convergence or quality acceptance. Online injection and resolution curriculum remain future crop integration work; dataset rebase, swapped-codec/REPA/auxiliary-loss combinations and GPU memory/speed/quality are unaccepted here. The complete MOSS parity objective remains active.

Accepted counts, source hashes and log hashes are in the CPU receipt（非公開証跡）. Exploratory failed logs are excluded from final acceptance.

The default-only census remains **406 top-level defaults / 446 rows**: `priority_training` is an existing derived request/config object outside that finite default vocabulary, so its accepted behavior is recorded in the implementation table above rather than counted as a new default. The eleven crop-control assessments now include priority composition; 55 shared-unexhausted and eight pending/refused default rows remain.

Validation: **150 CPU regression cases passed**, followed by **17 final priority cases** (nine overlap; eight additional cases cover epoch completion, changed/legacy effective policy, RNG/progress, legacy-file freezing and stop). **103 Node contracts passed**. Changed Python passed explicit `-m py_compile`; real API/trainer imports completed with CUDA initialization false. All training defaults are unchanged and the 12 crop OpenAPI defaults match. Static UI review covered priority state restoration/request construction, crop help, Control YAML/API types and existing error/cancellation paths. Owner build and mounted-browser acceptance remain pending.
