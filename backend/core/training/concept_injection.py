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
    out = {key: request.get(key, d[key]) for key in ("count", "danbooru", "danbooru_share", "selection")}
    out["match"] = InjectionMatch.from_dict(request.get("match") or {}).__dict__.copy()
    out["match"]["tags"], out["match"]["exclude_tags"] = list(out["match"]["tags"]), list(out["match"]["exclude_tags"])
    if type(out["count"]) is not int or not 1 <= out["count"] <= d["max_count"]:
        raise ValueError(f"count must be an integer in [1, {d['max_count']}]")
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
        if refusal is None:
            threading.Thread(target=self._run, name="concept-injection", daemon=True).start()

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
        for rid, samples in Counter(r for _, r in entry["members"]).items():
            record = self.records[rid]
            trained = record.get("trained_samples", 0) + samples
            done = trained >= record.get("injected_samples", 0)
            self._status(rid, trained_samples=trained, **({"state": "done"} if done else {}))

    # ---- status ---------------------------------------------------------------------
    def _status(self, rid: str, **fields) -> None:
        from core.training.concept_injection_rpc import write_status
        record = self.records.setdefault(rid, {"request_id": rid, "run_id": self.run_id})
        record.update(fields)
        write_status(self.output_dir, rid, record)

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
                pairs, shortfall = self._select(rid, request)
                self._status(rid, state="ready", dataset_images=len(pairs), danbooru_images=0, shortfall=shortfall)
                with self.lock:
                    self.ready.append((rid, pairs))
            except Exception as exc:  # noqa: BLE001 - a bad request must not stop training
                self._status(rid, state="rejected", reason=f"{type(exc).__name__}: {exc}")

    def _select(self, rid: str, request: dict):
        import random
        from core.training.sample_occurrence import stable_seed
        match = InjectionMatch.from_dict(request["match"])
        unfittable = getattr(self.trainer, "_unfittable_buckets", set())
        candidates = [(item, ds) for ds in self.datasets for item in ds.items
                      if not item.get("_concept_refresh_only")
                      and (item.get("bucket_width") or item.get("width"),
                           item.get("bucket_height") or item.get("height")) not in unfittable
                      and match.matches(item)]
        count = request["count"]
        wanted = count if request["danbooru"] != "mix" else count - round(count * request["danbooru_share"])
        rng = random.Random(stable_seed("concept-injection", self.seed, rid))
        rng.shuffle(candidates)
        if request["selection"] == "least_exposed":
            tracker = getattr(self.trainer, "_concept_exposure", None)
            if tracker is not None and tracker.item_history_start_step is not None:
                from core.training.concept_priority import history_item_key
                counts = tracker.item_counts
                candidates.sort(key=lambda pair: counts.get(history_item_key(*pair), 0))
        chosen = candidates[:wanted]
        return chosen, count - len(chosen)

    # ---- insertion ------------------------------------------------------------------
    def take_ready(self) -> list:
        with self.lock:
            ready = list(self.ready)
            self.ready.clear()
        return ready

    def _occurrences(self, rid: str, pairs, epoch: int):
        from core.training.sample_occurrence import make_occurrence
        out = []
        for pair in pairs:
            out.append(make_occurrence(pair, epoch=epoch, seed=self.seed, segment=f"inject:{rid}",
                                       index=self.counter, kind="inject"))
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

    def _place(self, batches, batch_idx: int, tagged: list, tally: dict) -> int:
        """Put ``(member, request_id)`` pairs, in arrival order, into vacancies of the batches of the
        next window, the rest into new same-bucket batches right after the current one.

        A planned batch is never mutated: its execution-list element becomes a copy holding the
        injected members too. Returns the number of new batches.
        """
        from core.training.concept_support import concept_batch_key
        from core.training.sample_occurrence import source_identity

        def source(member):
            return str(member[1].unique_id), str(source_identity(member[0]))

        slots: dict = {}
        for idx in range(batch_idx + 1, min(len(batches), batch_idx + 1 + self.lookahead)):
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
        self._splice(batches, batch_idx, new_batches)
        return len(new_batches)

    def insert(self, batches, batch_idx: int, epoch: int) -> int:
        """Place every ready request after the current batch; returns the number of new batches."""
        ready = self.take_ready()
        if not ready:
            return 0
        tagged = []
        for rid, pairs in ready:
            members = self._occurrences(rid, pairs, epoch)
            tagged.extend((member, rid) for member in members)
            self._status(rid, state="injected" if members else "done", injected_samples=len(members),
                         vacancy_samples=0, new_batches=0)
        tally: dict = {}
        added = self._place(batches, batch_idx, tagged, tally)
        self._write_tally(tally)
        return added

    def _splice(self, batches, batch_idx: int, new_batches: list) -> None:
        if not new_batches:
            return
        k = len(new_batches)
        batches[batch_idx + 1:batch_idx + 1] = new_batches
        self.inserted = sorted([i + k if i > batch_idx else i for i in self.inserted]
                               + list(range(batch_idx + 1, batch_idx + 1 + k)))

    def rebuild_tail(self, batches, batch_idx: int, plan_tail: list) -> int:
        """A stream round rebuilt the tail from the plan; injected members not trained yet are
        placed again. Returns the change in the number of new batches."""
        tagged, before, tally = [], 0, {}
        for batch in batches[batch_idx + 1:]:
            entry = self.pending.pop(id(batch), None)
            if entry is None:
                continue
            for rid in dict.fromkeys(r for _, r in entry["members"]):
                if entry["kind"] == "fill":
                    self._tally(tally, rid, vacancy=-sum(1 for _, r in entry["members"] if r == rid))
                else:
                    self._tally(tally, rid, new=-1)
            before += entry["kind"] == "new"
            tagged.extend(entry["members"])
        self.inserted = [i for i in self.inserted if i <= batch_idx]
        batches[batch_idx + 1:] = plan_tail
        added = self._place(batches, batch_idx, tagged, tally)
        self._write_tally(tally)
        return added - before
