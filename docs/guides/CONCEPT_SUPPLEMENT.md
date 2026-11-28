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
  | `cache_full` | `max_cache_gb` was reached |
  | `unresolved` | Tag lookup failed or the tag is unknown |
  | `rare` | Fewer than `min_source_posts` posts |

  `reached` and `exhausted` concepts are skipped by later builds with the same
  `target_count`.
- The builder honours the shared download-speed cooldown, `api_interval` (at
  least 1.4 s) and `dl_speed_kbps`.

## Training

- At start, the journal entries present become one extra dataset with id
  `concept_supplement`.
- Cache files live in `<danbooru_cache_dir>/concept_supplement`, which may be shared
  across runs, or by default `<output_dir>/concept_supplement/cache`. They are disposable: a missing or
  size-mismatched file is re-downloaded and md5-verified. An entry that cannot
  be restored is skipped.
- Captions are built at that point from the stored post fields with the current
  `danbooru_aug_*` caption settings. They are then reprocessed per epoch like a
  cached dataset.
- Each item carries its journal position (`_concept_supplement_seq`). Entries
  added while training runs join the running epoch (below) or the next start.

### Entries added during training

With text and latent encoding both `swap_onthefly` and bucketing on, the trainer
checks the journal at the start of every encoder window, before both buffers
refill. New entries get a bucket, captions for the current epoch and the same
exposures a planned item gets: the multiplier draw, varied resolutions, and
per-exposure caption and timestep draws. They are inserted as a round (below)
right after the current batch. The round is recorded in the plan state, the
dataset fingerprint and concept targets are updated, and epoch-based
`total_steps` and the LR schedule follow the inserted batches. Other encoding
modes, crop plans, MOSS online concepts and reference-image batch splits keep
new entries for the next start.

### Restarts mid-epoch

An epoch's concept plan is built from the journal prefix present when the epoch
started (`append.base_entries` in the plan state). With
`resume_dataset_change_policy: existing`, a restart in the same epoch whose
datasets differ only by later journal entries:

1. rebuilds the plan from that prefix, so the startup plan cache and the count
   preview cache can hit;
2. replays the recorded rounds, from earlier restarts and from training;
3. checks the result against the checkpoint's plan state, then resumes at the
   saved cursor;
4. inserts the newer entries as new batches at or after the cursor, and records
   the round (`upto`, `cursor`, `items`, `samples`, `batches`).

A concept's inserted batches follow its first run of batches after the
cursor. A concept with no batch left in the epoch goes to a seeded position in
the remaining range, as do background items. A concept absent from the plan
qualifies when the new entries alone reach `min_items_per_concept`. Exposures
follow the multiplier rules; with tail packing, each concept's inserted block
is packed. Refresh-pool entries are not inserted, and the refresh pass uses the
prefix only. Epoch-based `total_steps` grows by the inserted batches. The next
epoch is planned from all entries.

Any other dataset change, other resume policies, crop plans and MOSS online
concepts fall back to the previous behavior: the fingerprint changes and
`resume_dataset_change_policy` applies. The same fallback applies to the first
restart from a checkpoint saved before this mechanism existed.

## Refresh pool

With `concept_batch_order.refresh_mode: on`, the builder also collects
`refresh_posts_per_concept` posts for each listed concept already at
`target_count`, interleaved so that refresh-pool entries stay within
`refresh_download_share` of collected entries. Pool entries carry
`role: "refresh"`; at training they are marked `_concept_refresh_only`, kept
out of concept classification, focus and background batches, and used only by
the refresh pass (see `docs/plans/CONCEPT_REFRESH_DESIGN_2026-11.md`), before
any dataset exposure is moved.
