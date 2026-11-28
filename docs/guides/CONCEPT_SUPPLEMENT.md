# Concept supplement

`concept_supplement` tops up concepts of `concept_batch_order.category`
that have fewer than `target_count` dataset images with
Danbooru posts. It exists because fine-tuning overwrites concepts the base model
knew but the run's dataset covers thinly. It requires `concept_batch_order`, is
off by default, and changes nothing for runs that do not enable it.

Implementation: `backend/core/training/concept_supplement.py`. Defaults:
`TRAINING_DEFAULTS["concept_supplement"]` in `backend/api/param_defaults.py`.

## Selection

- Dataset counts follow the concept planner's tag path: `tag_data` categories,
  else the shared tag-group resolver over a tags-format caption.
- Candidates are concepts with `min_dataset_count <= count < target_count` that
  Danbooru lists with at least `min_source_posts` posts. `min_dataset_count` 0
  also selects listed concepts the dataset does not contain. They are ranked by
  Danbooru post count as a stand-in for base-model familiarity.
  `manual_concepts` are always selected first, regardless of either threshold.
- `concept_batch_order.include/exclude` and `exclude_concepts` apply.
  `max_concepts` caps the list.
- The tag listing is fetched once per (category, `min_source_posts`) and stored
  in the journal. An empty listing is not stored, because the client cannot
  tell it apart from a failed request; that build selects only manual concepts.
- Categories follow `concept_batch_order.category`. Concept ordering accepts every
  canonical tag category; the supplement supports the ones Danbooru has
  (character, artist, copyright, general, meta) and refuses model, rating and
  quality.

## Builder

- A builder appends one JSON line per accepted post to
  `<output_dir>/concept_supplement/entries.jsonl`, the authoritative record. The
  per-concept summary (`journal.json`) is rewritten when a concept finishes, and
  the source tag listing (`popularity.json`) once per listing, so writes stay
  small as the journal grows. The builder drops a line cut short by a crash when it
  starts; other readers stop before an incomplete line and leave the file alone.
- It runs in the training process when `build_during_training` is true, or in
  the backend through `POST /training/runs/{run_id}/concept-supplement/build`.
  Either way it uses network and disk only. A heartbeat lock allows one builder
  per run, and `.../stop` ends it after the current download.
- Accepted posts must meet all of these:
  - rating in `ratings`
  - none of `exclude_tags`
  - a jpg/png/webp original with an md5
  - md5, post id or pixiv id not matching a dataset file name, or an earlier entry
- A post counts toward every selected concept it is tagged with. Solo is not
  required.
- Per-concept states:

  | State | Meaning |
  |---|---|
  | `reached` | Dataset plus supplement reached `target_count` |
  | `exhausted` | Source pages ran out first |
  | `partial` | Stopped mid-concept |
  | `cache_full` | `max_cache_gb` was reached (recorded by builds before cache eviction) |
  | `unresolved` | Tag lookup failed or the tag is unknown |
  | `rare` | Fewer than `min_source_posts` posts |

  `exhausted`, `rare` and `unresolved` concepts are skipped by later passes with the
  same `target_count`; `reached` is checked again as entries retire.
- The builder honours the shared download-speed cooldown, `api_interval` (at
  least 1.4 s) and `dl_speed_kbps`.
- It keeps running: supplement downloads wait while `pending_limit` entries are
  unconsumed by training; at `max_cache_gb` the files of the earliest retired
  entries are deleted (`evicted.jsonl`), and it waits when none can be; after a
  pass over the concepts it waits for retirements to reopen them.

## Training

Supplement entries stream through training: each is trained once with the
exposures of a planned item, then retired and replaced. Design record:
`docs/plans/CONCEPT_SUPPLEMENT_STREAM_DESIGN_2026-11.md`.

- Supplement entries are one extra dataset with id `concept_supplement`, but they
  never enter an epoch's planned (cached) batches or the count preview. Only
  refresh-pool entries present when the epoch started do, for the refresh pass.
  The dataset fingerprint leaves the supplement out, so collecting never forces a
  replan.
- Cache files live in `<danbooru_cache_dir>/concept_supplement`, which may be shared
  across runs, or by default `<output_dir>/concept_supplement/cache`. A missing or
  size-mismatched file is re-downloaded and md5-verified unless the entry is
  retired. An entry that cannot be restored is skipped.
- Captions are built from the stored post fields. The rating tag and the tag
  cap follow `danbooru_aug_include_rating_tag` and `danbooru_aug_max_caption_tags`.
  A quality tag is added only with `quality_tag_mode: score` (Danbooru score with
  `quality_tag_thresholds`; `off` by default). Shuffle, dropout, category order
  and the other caption processing follow `concept_supplement.caption_processing`,
  in the dataset `caption_processing` format without `caption_types`; empty
  means the dataset default. Each exposure draws shuffle and dropout again. Each
  item carries its journal position (`_concept_supplement_seq`).

### Streaming rounds

A round takes the oldest unconsumed entries and places them in the
`insert_horizon_batches` after the cursor:

1. Budget: with L local and S supplement samples already in that range, the
   round adds at most `floor(stream_share / (1 - stream_share) × L) − S` samples.
   An entry costs its exposures: the multiplier draw for a concept, one for a
   background item.
2. Exposures get evenly spread target positions, with every base exposure before
   the multiplier exposures. Each exposure takes the first vacancy at or after
   its target in a batch of a matching bucket that does not already hold the
   image. Base exposures use the image's bucket; multiplier exposures may use
   any of their exposure resolutions.
3. The rest become new batches of their bucket, inserted at their targets.

Rounds run at the epoch's plan, at a restart's cursor, and during training at
the start of every encoder window before the text and latent buffers refill.
The last needs text and latent encoding `swap_onthefly` and bucketing; crop
plans, MOSS online concepts and reference-image batch splits do not stream
during training. Every round is recorded in the plan state (`append`, version 2:
`pool_entries`, `start`, `rounds`). Concept targets, the epoch step count,
epoch-based `total_steps` and the LR schedule follow the inserted batches. The
consumed position is written to `concept_supplement/stream.json`.

### Restarts

With `resume_dataset_change_policy: existing` and an unchanged local dataset, a
restart restores the epoch's plan from the startup cache, replays the recorded
rounds, checks the result against the checkpoint's plan state, resumes at the
saved cursor and runs a round there. A local dataset change restarts the epoch
under the existing policy and streaming continues from the saved consumed
position.

### Retirement

At every checkpoint, entries whose exposures all lie before the saved position
are appended to `concept_supplement/retired.jsonl` with the step. A concept
counts its dataset images plus entries not yet retired toward `target_count`,
so retired entries are replaced by unused posts. Startup loads the refresh pool
and the entries from the saved epoch's start; retired ones are not
re-downloaded. Resuming an older checkpoint than the latest may need files that
were deleted after it.

## Refresh pool

With `concept_batch_order.refresh_mode: on`, the builder also collects
`refresh_posts_per_concept` posts for each listed concept already at
`target_count`, interleaved so that refresh-pool entries stay within
`refresh_download_share` of collected entries. Pool entries carry
`role: "refresh"`; at training they are marked `_concept_refresh_only`, kept
out of concept classification, focus and background batches, and used only by
the refresh pass (see `docs/plans/CONCEPT_REFRESH_DESIGN_2026-11.md`), before
any dataset exposure is moved.
