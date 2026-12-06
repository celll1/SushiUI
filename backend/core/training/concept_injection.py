"""Tag-matched images injected into a running epoch, outside the batch order.

docs/plans/CONCEPT_INJECTION_DESIGN_2026-12.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from api.param_defaults import CONCEPT_INJECTION_DEFAULTS
from core.training.priority_training import PriorityEntry, match_item_to_entry
from core.training.tag_group_utils import normalize_tag_for_matching

DANBOORU_MODES = ("off", "fill", "mix")
SELECTIONS = ("least_exposed", "random")
ENCODING_MODES = ("swap_onthefly", "onthefly_gpu")
# Seconds between status writes that only carry progress (state changes are written at once).
STATUS_INTERVAL = 30.0
# Ledger position (concept_supplement inject.jsonl) of an injected Danbooru post.
INJECTION_SEQ = "_concept_injection_seq"


@dataclass(frozen=True)
class InjectionMatch:
    tags: tuple[str, ...] = ()
    exclude_tags: tuple[str, ...] = ()
    caption_contains: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Mapping) -> "InjectionMatch":
        tags = tuple(t.strip() for t in data.get("tags") or () if t and t.strip())
        caption = (data.get("caption_contains") or "").strip() or None
        if bool(tags) == bool(caption):
            raise ValueError("An injection match needs either tags or caption_contains")
        return cls(tags, tuple(t.strip() for t in data.get("exclude_tags") or () if t and t.strip()), caption)

    def _entry(self) -> PriorityEntry:
        return PriorityEntry(tags=list(self.tags)) if self.tags else PriorityEntry(caption_contains=self.caption_contains)

    def matches(self, item: Mapping) -> bool:
        if not match_item_to_entry(item, self._entry()):
            return False
        if not self.exclude_tags:
            return True
        keys = item_tag_keys(item)
        return not any(normalize_tag_for_matching(tag) in keys for tag in self.exclude_tags)


def item_tag_keys(item: Mapping) -> set[str]:
    tag_data = item.get("tag_data")
    if tag_data and item.get("is_tags_format", True):
        try:
            parsed = json.loads(tag_data) if isinstance(tag_data, str) else tag_data
            return {normalize_tag_for_matching(entry["tag"]) for entry in parsed}
        except (ValueError, KeyError, TypeError):
            pass
    caption = item.get("raw_caption", item.get("caption", "")) or ""
    return {normalize_tag_for_matching(part) for part in caption.split(",") if part.strip()}


def validate_request(request: Mapping) -> dict:
    """Normalized request with defaults; raises ValueError on an invalid field."""
    d = CONCEPT_INJECTION_DEFAULTS
    out = {key: request.get(key, d[key]) for key in ("count", "repeats", "danbooru", "danbooru_share", "selection")}
    out["match"] = InjectionMatch.from_dict(request.get("match") or {}).__dict__.copy()
    out["match"]["tags"], out["match"]["exclude_tags"] = list(out["match"]["tags"]), list(out["match"]["exclude_tags"])
    if type(out["count"]) is not int or not 1 <= out["count"] <= d["max_count"]:
        raise ValueError(f"count must be an integer in [1, {d['max_count']}]")
    if out["repeats"] is not None and (type(out["repeats"]) is not int or not 1 <= out["repeats"] <= d["max_repeats"]):
        raise ValueError(f"repeats must be null or an integer in [1, {d['max_repeats']}]")
    if out["danbooru"] not in DANBOORU_MODES:
        raise ValueError(f"danbooru must be one of {', '.join(DANBOORU_MODES)}")
    share = out["danbooru_share"]
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 <= share <= 1:
        raise ValueError("danbooru_share must be a number in [0, 1]")
    if out["selection"] not in SELECTIONS:
        raise ValueError(f"selection must be one of {', '.join(SELECTIONS)}")
    if out["danbooru"] != "off" and out["match"]["caption_contains"]:
        raise ValueError("Danbooru top-up needs tags; caption_contains matches datasets only")
    return out


def run_refusal(train_config: Mapping) -> Optional[str]:
    """Why this run cannot take injections, or None."""
    concept = train_config.get("concept_batch_order") or {}
    if not concept.get("enabled"):
        return "Concept injection requires concept_batch_order"
    for key in ("text_encoding_mode", "latent_encoding_mode"):
        mode = train_config.get(key, "swap_onthefly")
        if mode not in ENCODING_MODES:
            return f"Concept injection supports {key} {' / '.join(ENCODING_MODES)}, not {mode}"
    if int(train_config.get("gradient_accumulation_steps", 1) or 1) != 1:
        return "Concept injection requires gradient_accumulation_steps 1"
    return None


def source_settings(train_config: Mapping) -> dict:
    """Danbooru source settings from the run's concept_supplement block, enabled or not."""
    from core.training import concept_supplement
    concept = {**(train_config.get("concept_batch_order") or {}), "enabled": True}
    if concept.get("category") not in concept_supplement.SOURCE_CATEGORIES:
        concept["category"] = "character"
    return concept_supplement.settings({**train_config, "concept_batch_order": concept,
                                        "concept_supplement": {**(train_config.get("concept_supplement") or {}),
                                                               "enabled": True}})


def _like(tag: str) -> str:
    # LIKE's "_" matches one character, so spaces and underscores both match.
    escaped = tag.strip().lower().replace("\\", "\\\\").replace("%", "\\%")
    return "%" + "".join("_" if ch in " _" else ch for ch in escaped) + "%"


def preview_counts(db, dataset_ids: Iterable[int], match: InjectionMatch) -> dict:
    """Estimated matches per dataset from the stored tag captions (the trainer's count is authoritative)."""
    from sqlalchemy import func
    from database.models import DatasetCaption, DatasetItem

    per_dataset = {}
    for dataset_id in dataset_ids:
        query = (db.query(DatasetCaption.item_id, DatasetCaption.content, DatasetCaption.tag_data,
                          DatasetCaption.is_tags_format)
                 .join(DatasetItem, DatasetCaption.item_id == DatasetItem.id)
                 .filter(DatasetItem.dataset_id == dataset_id))
        if match.tags:
            query = query.filter(DatasetCaption.caption_type == "tags")
            for tag in match.tags:
                query = query.filter(func.lower(DatasetCaption.content).like(_like(tag), escape="\\"))
        else:
            needle = match.caption_contains.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            query = query.filter(func.lower(DatasetCaption.content).like(f"%{needle}%", escape="\\"))
        items = set()
        for item_id, content, tag_data, is_tags in query.yield_per(2000):
            if item_id not in items and match.matches(
                    {"tag_data": tag_data, "is_tags_format": bool(is_tags), "raw_caption": content or ""}):
                items.add(item_id)
        per_dataset[int(dataset_id)] = len(items)
    return {"per_dataset": per_dataset, "total": sum(per_dataset.values())}


class InjectionRunner:
    """Trainer-side injections of one training session.

    Requests are matched and selected on a worker thread; at an encoder seam the ready ones
    fill vacancies of the coming batches, the rest are inserted into the epoch execution list
    right after the current batch. Inserted batches never enter the concept plan, so plan
    positions (resume cursor, stream rounds, retirement) count execution indices minus the
    inserted batches before them.
    """

    def __init__(self, trainer, datasets, batch_size: int, seed: int, *, lookahead: int = 256,
                 refusal: Optional[str] = None):
        import threading
        from collections import deque
        from core.training.concept_supplement import DATASET_ID
        self.trainer = trainer
        self.output_dir = trainer.output_dir
        self.run_id = getattr(trainer, "run_id", None)
        self.batch_size = int(batch_size)
        self.lookahead = max(1, int(lookahead))
        self.seed = int(seed)
        self.refusal = refusal
        self.datasets = [ds for ds in datasets if str(ds.unique_id) != DATASET_ID]
        # Danbooru posts train under the supplement's identity, as the stream's would.
        self.post_dataset = next((ds for ds in datasets if str(ds.unique_id) == DATASET_ID), None)
        self.source_cfg: Optional[dict] = None
        self.dataset_keys: Optional[set] = None
        self.ledger_seq: Optional[int] = None
        # Ledger seq -> exposures of the post not trained yet; its file is evictable at 0.
        self.copies_left: dict[int, int] = {}
        self.lock = threading.Lock()
        self.work = deque()
        self.ready = deque()
        self.records: dict[str, dict] = {}
        self.inserted: list[int] = []
        # id(execution-list batch) -> {"batch", "kind": "fill" | "new", "members": [(member, request_id)]}
        self.pending: dict[int, dict] = {}
        self.counter = 0
        self.steps_done = 0
        self.entry_step: Optional[int] = None
        self._wake = threading.Event()
        # Statuses go to the run DB from their own thread: a state change is written at once,
        # progress alone at most every STATUS_INTERVAL seconds, so training never waits on the DB.
        self._dirty: set[str] = set()
        self._flush = threading.Event()
        threading.Thread(target=self._write_statuses, name="concept-injection-status", daemon=True).start()
        self.downloads = deque()
        self._download_wake = threading.Event()
        if refusal is None:
            threading.Thread(target=self._run, name="concept-injection", daemon=True).start()
            threading.Thread(target=self._run_downloads, name="concept-injection-danbooru", daemon=True).start()

    # ---- plan positions -------------------------------------------------------------
    def inserted_through(self, exec_index: int) -> int:
        from bisect import bisect_right
        return bisect_right(self.inserted, int(exec_index))

    def is_inserted(self, exec_index: int) -> bool:
        from bisect import bisect_left
        i = bisect_left(self.inserted, int(exec_index))
        return i < len(self.inserted) and self.inserted[i] == int(exec_index)

    def trained_steps(self, global_step: int) -> int:
        """Optimizer steps spent on injected batches, a running one included."""
        running = int(global_step) - self.entry_step if self.entry_step is not None else 0
        return self.steps_done + running

    def _leave_batch(self, global_step: int) -> None:
        self.steps_done = self.trained_steps(global_step)
        self.entry_step = None

    def start_epoch(self, global_step: int) -> None:
        """The previous epoch ran every batch it held, including its last inserted ones."""
        self._leave_batch(global_step)
        for batch_id in list(self.pending):
            self._account(batch_id)
        self.inserted = []

    def _account(self, batch_id: int) -> None:
        entry = self.pending.pop(batch_id, None)
        if entry is None:
            return
        from collections import Counter
        from core.training.concept_supplement import mark_injections
        finished = []
        for member, _ in entry["members"]:
            seq = member[0].get(INJECTION_SEQ)
            if seq is not None:
                self.copies_left[seq] = self.copies_left.get(seq, 1) - 1
                if self.copies_left[seq] <= 0:
                    finished.append(seq)
                    self.copies_left.pop(seq)
        mark_injections(self.output_dir, finished, "done")
        for rid, samples in Counter(r for _, r in entry["members"]).items():
            record = self.records[rid]
            trained = record.get("trained_samples", 0) + samples
            done = trained >= record.get("injected_samples", 0)
            self._status(rid, trained_samples=trained, **({"state": "done"} if done else {}))

    # ---- status ---------------------------------------------------------------------
    def _status(self, rid: str, **fields) -> None:
        with self.lock:
            record = self.records.setdefault(rid, {"request_id": rid, "run_id": self.run_id})
            changed = "state" in fields and fields["state"] != record.get("state")
            record.update(fields)
            self._dirty.add(rid)
        if changed:
            self._flush.set()

    def _write_statuses(self) -> None:
        from core.training import concept_injection_rpc as rpc
        while True:
            self._flush.wait(STATUS_INTERVAL)
            self._flush.clear()
            with self.lock:
                batch = {rid: dict(self.records[rid]) for rid in self._dirty}
                self._dirty.clear()
            if not batch or self.run_id is None:
                continue
            try:
                rpc.write_statuses(self.run_id, batch)
            except Exception as exc:  # noqa: BLE001 - status never stops training; retried next round
                print(f"[ConceptInjection] Status write failed, retrying: {exc}")
                with self.lock:
                    self._dirty.update(batch)

    # ---- intake ---------------------------------------------------------------------
    def poll(self, batches, batch_idx: int, global_step: int) -> None:
        """At a batch head: account the batch that just finished, then claim new requests."""
        from core.training.concept_injection_rpc import claim_all
        self._leave_batch(global_step)
        if batch_idx > 0:
            self._account(id(batches[batch_idx - 1]))
        if self.is_inserted(batch_idx):
            self.entry_step = int(global_step)
        for claimed in claim_all(self.output_dir, self.run_id):
            rid = claimed.get("request_id", "?")
            if self.refusal is not None:
                self._status(rid, state="rejected", reason=self.refusal, request=claimed.get("request"))
                continue
            try:
                request = validate_request(claimed.get("request") or {})
            except ValueError as exc:
                self._status(rid, state="rejected", reason=str(exc), request=claimed.get("request"))
                continue
            self._status(rid, state="accepted", request=request, trained_samples=0)
            with self.lock:
                self.work.append((rid, request))
            self._wake.set()

    def _run(self) -> None:
        while True:
            self._wake.wait()
            with self.lock:
                job = self.work.popleft() if self.work else None
                if not self.work:
                    self._wake.clear()
            if job is None:
                continue
            rid, request = job
            try:
                ranked, chosen, wanted = self._plan_sources(rid, request)
                if wanted:
                    # Downloads run on their own thread, so requests the datasets cover need not wait.
                    self._status(rid, state="collecting", dataset_images=len(chosen))
                    with self.lock:
                        self.downloads.append((rid, request, ranked, chosen, wanted))
                    self._download_wake.set()
                else:
                    self._ready(rid, request, ranked, chosen, [], None)
            except Exception as exc:  # noqa: BLE001 - a bad request must not stop training
                self._status(rid, state="rejected", reason=f"{type(exc).__name__}: {exc}")

    def _ranked(self, rid: str, request: dict) -> list:
        """Dataset matches in the order they are taken."""
        import random
        from core.training.sample_occurrence import stable_seed
        match = InjectionMatch.from_dict(request["match"])
        unfittable = getattr(self.trainer, "_unfittable_buckets", set())
        candidates = [(item, ds) for ds in self.datasets for item in ds.items
                      if not item.get("_concept_refresh_only")
                      and (item.get("bucket_width") or item.get("width"),
                           item.get("bucket_height") or item.get("height")) not in unfittable
                      and match.matches(item)]
        rng = random.Random(stable_seed("concept-injection", self.seed, rid))
        rng.shuffle(candidates)
        if request["selection"] == "least_exposed":
            tracker = getattr(self.trainer, "_concept_exposure", None)
            if tracker is not None and tracker.item_history_start_step is not None:
                from core.training.concept_priority import history_item_key
                counts = tracker.item_counts
                candidates.sort(key=lambda pair: counts.get(history_item_key(*pair), 0))
        return candidates

    def _run_downloads(self) -> None:
        while True:
            self._download_wake.wait()
            with self.lock:
                job = self.downloads.popleft() if self.downloads else None
                if not self.downloads:
                    self._download_wake.clear()
            if job is None:
                continue
            rid, request, ranked, chosen, wanted = job
            try:
                posts, note = self._download(rid, request, wanted)
                self._ready(rid, request, ranked, chosen, posts, note)
            except Exception as exc:  # noqa: BLE001 - a bad request must not stop training
                self._status(rid, state="rejected", reason=f"{type(exc).__name__}: {exc}")

    def _plan_sources(self, rid: str, request: dict):
        """Ranked dataset matches, the dataset part taken and the number wanted from Danbooru.

        ``fill`` downloads the dataset shortfall; ``mix`` reserves danbooru_share of count for
        Danbooru and either source covers what the other lacks.
        """
        ranked = self._ranked(rid, request)
        count, mode = request["count"], request["danbooru"]
        reserved = round(count * request["danbooru_share"]) if mode == "mix" else 0
        chosen = ranked[:count - reserved]
        wanted = count - len(chosen) if mode != "off" else 0
        return ranked, chosen, wanted

    def _download(self, rid: str, request: dict, wanted: int):
        try:
            return self._danbooru(rid, request, wanted)
        except Exception as exc:  # noqa: BLE001 - the dataset part still goes in
            return [], f"Danbooru top-up failed: {type(exc).__name__}: {exc}"

    def _ready(self, rid, request, ranked, chosen, posts, note, *, push=True):
        count = request["count"]
        if len(posts) < count - len(chosen):
            chosen = ranked[:count - len(posts)]
        self._status(rid, state="ready", dataset_images=len(chosen), danbooru_images=len(posts),
                     shortfall=count - len(chosen) - len(posts), **({"reason": note} if note else {}))
        if push:
            with self.lock:
                self.ready.append((rid, chosen, posts))
        return chosen, posts

    def _compose(self, rid: str, request: dict):
        """Dataset pairs and Danbooru raw items of a request, collected on the calling thread."""
        ranked, chosen, wanted = self._plan_sources(rid, request)
        posts, note = [], None
        if wanted:
            self._status(rid, state="collecting", dataset_images=len(chosen))
            posts, note = self._download(rid, request, wanted)
        return self._ready(rid, request, ranked, chosen, posts, note, push=False)

    def _source(self):
        if self.source_cfg is None:
            self.source_cfg = source_settings(self.trainer.config)
        return self.source_cfg

    def _dataset_keys(self) -> set:
        from core.training.concept_supplement import file_keys
        if self.dataset_keys is None:
            self.dataset_keys = {key for ds in self.datasets for item in ds.items
                                 for key in file_keys(item.get("image_path", ""))}
        return self.dataset_keys

    def _danbooru(self, rid: str, request: dict, wanted: int):
        """Up to ``wanted`` Danbooru posts matching the request, through the shared supplement cache.

        Posts in the datasets or the supplement journal are skipped; a cached file is reused
        when its md5 matches. Returns (raw items, note).
        """
        import hashlib
        import time
        from core.tagger.download_speed_monitor import get_speed_monitor
        from core.training import concept_supplement as cs
        cfg = self._source()
        match = InjectionMatch.from_dict(request["match"])
        source = cs.make_source(cfg)
        files = cs.cache_dir(self.output_dir, cfg)
        files.mkdir(parents=True, exist_ok=True)
        journal = cs.load_journal(self.output_dir)["entries"]
        evicted = cs.load_evicted(self.output_dir)
        taken = set(self._dataset_keys())
        for entry in journal:
            taken |= cs.post_keys(entry)
        live_ids = {entry["id"] for seq, entry in enumerate(journal) if seq not in evicted}
        journal_bytes = sum(int(entry.get("bytes", 0)) for seq, entry in enumerate(journal) if seq not in evicted)
        cap = int(cfg["max_cache_gb"] * 1024 ** 3)
        excluded = {t.replace(" ", "_") for t in cfg["exclude_tags"]}
        caption = cs._tag_options(cfg, self.trainer.config)
        monitor = get_speed_monitor()
        # Anonymous Danbooru searches take two tags; the rest of the match is checked here.
        query = " ".join(cs.DanbooruSource.query(tag) for tag in match.tags[:2])
        if self.ledger_seq is None:
            self.ledger_seq = len(cs.load_injections(self.output_dir))
        raws = []
        for page in range(1, cfg["max_pages_per_concept"] + 1):
            posts = source.client.fetch_posts(query, page=page)
            if not posts:
                break
            for post in posts:
                if len(raws) >= wanted:
                    return raws, None
                ext = (post.get("file_ext") or "").lower()
                tags = (post.get("tag_string") or "").split()
                if (ext not in cs._ALLOWED_EXT or post.get("rating") not in cfg["ratings"]
                        or not post.get("file_url") or not post.get("md5") or set(tags) & excluded
                        or cs.post_keys(post) & taken or not post.get("image_width")
                        or not match.matches({"tag_data": [{"tag": t} for t in tags], "is_tags_format": True})):
                    continue
                entry = {"id": int(post["id"]), "md5": str(post["md5"]).lower(), "ext": ext,
                         "file_url": post["file_url"], "width": int(post["image_width"]),
                         "height": int(post["image_height"]), "rating": post.get("rating"),
                         "pixiv_id": int(post["pixiv_id"]) if post.get("pixiv_id") else None}
                path = files / f"{entry['id']}.{ext}"
                data = path.read_bytes() if path.exists() else None
                if data is None or hashlib.md5(data).hexdigest() != entry["md5"]:
                    while monitor.is_in_cooldown():
                        time.sleep(5.0)
                    usage = journal_bytes + cs.injection_bytes(self.output_dir)
                    if usage >= cap:
                        usage -= cs.evict_injections(self.output_dir, cfg, usage - cap + 1, keep_ids=live_ids)
                    if usage >= cap:
                        return raws, "The shared Danbooru cache is at max_cache_gb"
                    data = source.download(entry)
                    if data is None:
                        continue
                    path.write_bytes(data)
                entry.update(rid=rid, bytes=len(data), post={k: post.get(k) for k in cs._POST_FIELDS},
                             added_at=cs._now())
                cs.append_injection(self.output_dir, entry)
                taken |= cs.post_keys(post)
                raws.append({**cs.post_raw_item(entry, path, caption), INJECTION_SEQ: self.ledger_seq})
                self.ledger_seq += 1
        return raws, (None if len(raws) >= wanted else "Danbooru has no more matching posts")

    # ---- insertion ------------------------------------------------------------------
    def take_ready(self) -> list:
        with self.lock:
            ready = list(self.ready)
            self.ready.clear()
        return ready

    def _occurrences(self, rid: str, pairs, epoch: int, *, repeats=None, resolutions=None):
        """One exposure per pair; a repeat (``repeats[i] >= 1``) draws its resolution like a planned
        multiplier exposure does, from its own random stream."""
        from core.training.sample_occurrence import make_occurrence, stable_seed
        from core.training.concept_batch_order import _item_id
        out = []
        for i, pair in enumerate(pairs):
            k = repeats[i] if repeats is not None else 0
            bucket = (resolutions.choose(pair, stable_seed(self.seed, epoch, *_item_id(pair), rid, k,
                                                           "inject-resolution-v1"))
                      if resolutions is not None and k >= 1 else None)
            out.append(make_occurrence(pair, epoch=epoch, seed=self.seed, segment=f"inject:{rid}",
                                       index=self.counter, kind="inject", bucket=bucket))
            self.counter += 1
        return out

    def form_batches(self, members: list) -> list:
        """Same-bucket batches of ``batch_size`` (a smaller last batch per bucket)."""
        from core.training.concept_support import concept_batch_key
        groups: dict = {}
        for member in members:
            groups.setdefault(concept_batch_key(member[0][0]), []).append(member)
        batches = []
        for group in groups.values():
            batches.extend(group[i:i + self.batch_size] for i in range(0, len(group), self.batch_size))
        return batches

    def _tally(self, tally: dict, rid: str, *, vacancy: int = 0, new: int = 0) -> None:
        counts = tally.setdefault(rid, [0, 0])
        counts[0] += vacancy
        counts[1] += new

    def _write_tally(self, tally: dict) -> None:
        for rid, (vacancy, new) in tally.items():
            record = self.records[rid]
            self._status(rid, vacancy_samples=record.get("vacancy_samples", 0) + vacancy,
                         new_batches=record.get("new_batches", 0) + new)

    def _target(self, batches, batch_idx: int, offset: int) -> int:
        """Execution index ``offset`` planned batches after the current one (the epoch end at most)."""
        idx, seen = batch_idx + 1, 0
        while idx < len(batches) and seen < offset:
            seen += not self.is_inserted(idx)
            idx += 1
        return idx

    def _offset(self, batch_idx: int, idx: int) -> int:
        return idx - batch_idx - 1 - (self.inserted_through(idx - 1) - self.inserted_through(batch_idx))

    def _place(self, batches, batch_idx: int, tagged: list, tally: dict) -> int:
        """Place ``(member, request_id, offset)`` triples, each group of one offset at its target.

        Later offsets go first so an insertion never moves an earlier target. Returns the number
        of new batches.
        """
        groups: dict = {}
        for member, rid, offset in tagged:
            groups.setdefault(offset, []).append((member, rid))
        added = 0
        for offset in sorted(groups, reverse=True):
            added += self._place_at(batches, self._target(batches, batch_idx, offset), groups[offset], tally)
        return added

    def _place_at(self, batches, at: int, tagged: list, tally: dict) -> int:
        """Put ``(member, request_id)`` pairs, in arrival order, into vacancies of the window starting at
        ``at``, the rest into new same-bucket batches inserted at ``at``.

        A planned batch is never mutated: its execution-list element becomes a copy holding the
        injected members too.
        """
        from core.training.concept_support import concept_batch_key
        from core.training.sample_occurrence import source_identity

        def source(member):
            return str(member[1].unique_id), str(source_identity(member[0]))

        slots: dict = {}
        for idx in range(at, min(len(batches), at + self.lookahead)):
            batch = batches[idx]
            if batch and len(batch) < self.batch_size:
                slots.setdefault(concept_batch_key(batch[0][0]), []).append(idx)
        rest = []
        for member, rid in tagged:
            placed = False
            for idx in slots.get(concept_batch_key(member[0]), ()):
                batch = batches[idx]
                if len(batch) >= self.batch_size or source(member) in {source(m) for m in batch}:
                    continue
                entry = self.pending.get(id(batch))
                if entry is None:
                    batch = list(batch)
                    batches[idx] = batch
                    entry = self.pending[id(batch)] = {"batch": batch, "kind": "fill", "members": []}
                batch.append(member)
                if entry["kind"] == "fill":
                    self._tally(tally, rid, vacancy=1)
                elif rid not in {r for _, r in entry["members"]}:
                    self._tally(tally, rid, new=1)
                entry["members"].append((member, rid))
                placed = True
                break
            if not placed:
                rest.append((member, rid))
        new_batches = []
        for group in self.form_batches(rest):
            batch = [member for member, _ in group]
            self.pending[id(batch)] = {"batch": batch, "kind": "new", "members": list(group)}
            for rid in dict.fromkeys(r for _, r in group):
                self._tally(tally, rid, new=1)
            new_batches.append(batch)
        self._splice(batches, at, new_batches)
        return len(new_batches)

    def _post_pairs(self, raws: list, epoch: int, prepare) -> list:
        """Training pairs of downloaded posts; ``prepare`` buckets and classifies them and drops the unfittable."""
        if not raws:
            return []
        from core.training import concept_supplement as cs
        from core.training.train_runner import _process_cached_items
        config = cs.caption_config(self._source())
        items = _process_cached_items(raws, epoch, config)
        for raw, item in zip(raws, items):
            item["dataset_unique_id"] = cs.DATASET_ID
            item[INJECTION_SEQ] = raw[INJECTION_SEQ]
        if self.post_dataset is None:
            self.post_dataset = _PostDataset(config)
        kept = prepare([(item, self.post_dataset) for item in items])
        kept_seqs = {item[INJECTION_SEQ] for item, _ in kept}
        cs.mark_injections(self.output_dir, [raw[INJECTION_SEQ] for raw in raws
                                             if raw[INJECTION_SEQ] not in kept_seqs], "done")
        return kept

    def _repeats(self, request: dict, pair, epoch: int, concept) -> int:
        """The request's repeats, else the concept batch multiplier for concept members (others once)."""
        if request.get("repeats"):
            return int(request["repeats"])
        if concept is None or not concept.multiplied or not pair[0].get("_concept_exposure_groups"):
            return 1
        from core.training.concept_batch_order import _item_id, _segment_multiplicities
        return _segment_multiplicities([pair], concept, epoch, self.seed)[_item_id(pair)]

    def insert(self, batches, batch_idx: int, epoch: int, prepare=None, concept=None, prepare_items=None) -> int:
        """Place every ready request after the current batch; returns the number of new batches.

        Repeated exposures of an image go one encoder window apart: the k-th at ``k * lookahead``
        planned batches after the current one.
        """
        ready = self.take_ready()
        if not ready:
            return 0
        resolutions = None
        if concept is not None and getattr(concept, "varies_resolution", False):
            from core.training.exposure_resolution import for_config
            resolutions = for_config(concept)
        tagged = []
        for rid, pairs, raws in ready:
            note = {}
            try:
                posts = self._post_pairs(raws, epoch, prepare)
            except Exception as exc:  # noqa: BLE001 - a bad post must not stop training
                from core.training.concept_supplement import mark_injections
                mark_injections(self.output_dir, [raw[INJECTION_SEQ] for raw in raws], "done")
                posts, note = [], {"reason": f"Danbooru posts could not be prepared: {type(exc).__name__}: {exc}"}
            if posts and resolutions is not None:
                # Resolution choices read source sizes from the bucket records, which just grew.
                resolutions._sources = None
            if len(posts) < len(raws):
                record = self.records[rid]
                self._status(rid, danbooru_images=len(posts),
                             shortfall=record.get("shortfall", 0) + len(raws) - len(posts), **note)
            request = self.records[rid].get("request") or {}
            if prepare_items is not None and pairs:
                fitted = prepare_items(list(pairs))
                if len(fitted) < len(pairs):
                    record = self.records[rid]
                    self._status(rid, dataset_images=len(fitted),
                                 shortfall=record.get("shortfall", 0) + len(pairs) - len(fitted))
                pairs = fitted
            copies = []
            for pair in list(pairs) + posts:
                repeats = self._repeats(request, pair, epoch, concept)
                if INJECTION_SEQ in pair[0]:
                    self.copies_left[pair[0][INJECTION_SEQ]] = repeats
                copies.extend((pair, k) for k in range(repeats))
            copies.sort(key=lambda copy: copy[1])
            members = self._occurrences(rid, [pair for pair, _ in copies], epoch,
                                        repeats=[k for _, k in copies], resolutions=resolutions)
            tagged.extend((member, rid, k * self.lookahead) for member, (_, k) in zip(members, copies))
            self._status(rid, state="injected" if members else "done", injected_samples=len(members),
                         vacancy_samples=0, new_batches=0)
        tally: dict = {}
        added = self._place(batches, batch_idx, tagged, tally)
        self._write_tally(tally)
        return added

    def _splice(self, batches, at: int, new_batches: list) -> None:
        if not new_batches:
            return
        k = len(new_batches)
        batches[at:at] = new_batches
        self.inserted = sorted([i + k if i >= at else i for i in self.inserted] + list(range(at, at + k)))

    def rebuild_tail(self, batches, batch_idx: int, plan_tail: list) -> int:
        """A stream round rebuilt the tail from the plan; injected members not trained yet are placed
        again at the same distance in planned batches. Returns the change in the number of new batches."""
        tagged, before, tally = [], 0, {}
        for idx in range(batch_idx + 1, len(batches)):
            entry = self.pending.pop(id(batches[idx]), None)
            if entry is None:
                continue
            for rid in dict.fromkeys(r for _, r in entry["members"]):
                if entry["kind"] == "fill":
                    self._tally(tally, rid, vacancy=-sum(1 for _, r in entry["members"] if r == rid))
                else:
                    self._tally(tally, rid, new=-1)
            before += entry["kind"] == "new"
            offset = self._offset(batch_idx, idx)
            tagged.extend((member, rid, offset) for member, rid in entry["members"])
        self.inserted = [i for i in self.inserted if i <= batch_idx]
        batches[batch_idx + 1:] = plan_tail
        added = self._place(batches, batch_idx, tagged, tally)
        self._write_tally(tally)
        return added - before


class _PostDataset:
    """Stand-in dataset of Danbooru posts when the run has no concept supplement dataset."""

    def __init__(self, caption_config: dict):
        from core.training.concept_supplement import DATASET_ID
        self.unique_id = DATASET_ID
        self.dataset_name = "Concept injection"
        self.items: list = []
        self.caption_config = caption_config
