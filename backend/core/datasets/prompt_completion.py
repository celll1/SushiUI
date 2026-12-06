"""Generation prompts drawn from a training run's datasets.

A tags caption of a dataset item, processed with its dataset's caption settings (category
order, shuffle, tag dropout; no whole-caption dropout). Tags typed in the prompt steer the
choice and are always kept, exactly as typed:

* each typed tag weighs by its rarity in the dataset (``log((N + 1) / (count + 1)) + 1``),
  so a character name outweighs ``1girl``;
* typed Character and Copyright tags must all appear in the item; when no item has them all,
  the least rare one is relaxed first;
* items are ranked by the summed weight of the typed tags they carry, and one of the best
  ``POOL`` is drawn with probability proportional to its score, so repeated calls vary.
"""
from __future__ import annotations

import json
import math
import random
import re
from typing import Iterable, Optional

from core.training.tag_group_utils import normalize_tag_for_matching

POOL = 20
MAX_CANDIDATES = 5000
REQUIRED_CATEGORIES = ("Character", "Copyright")
_WEIGHT = re.compile(r":\s*-?\d+(?:\.\d+)?\s*$")


def prompt_tokens(prompt: str) -> list[tuple[str, str]]:
    """``(as typed, matching key)`` of each comma-separated prompt token, weight syntax removed."""
    out, seen = [], set()
    for token in (prompt or "").split(","):
        text = token.strip()
        if not text:
            continue
        core = text
        while core and core[0] in "([{":
            core = core[1:]
        while core and core[-1] in ")]}" and not core.endswith("\\)"):
            core = core[:-1]
        key = normalize_tag_for_matching(_WEIGHT.sub("", core).strip())
        if key and key not in seen:
            seen.add(key)
            out.append((text, key))
    return out


def _like(tag: str) -> str:
    # LIKE's "_" matches one character, so spaces and underscores both match; "%" before a
    # parenthesis admits the escaped form stored captions use. The exact check follows.
    escaped = tag.strip().lower().replace("\\", "\\\\").replace("%", "\\%")
    return "%" + "".join("_" if ch in " _" else "%" + ch if ch in "()" else ch for ch in escaped) + "%"


def _tag_data(content: str, tag_data: Optional[str]) -> list[dict]:
    if tag_data:
        try:
            parsed = json.loads(tag_data)
            if isinstance(parsed, list) and parsed:
                return [entry for entry in parsed if isinstance(entry, dict) and entry.get("tag")]
        except (TypeError, ValueError):
            pass
    from core.training.tag_group_utils import get_tag_group_manager
    manager = get_tag_group_manager()
    return [{"tag": tag, "category": manager.get_tag_group(tag) or "Unknown"}
            for tag in (part.strip() for part in (content or "").split(",")) if tag]


def _category(key: str) -> str:
    from core.training.tag_group_utils import get_tag_group_manager
    return get_tag_group_manager().get_tag_group(key) or "General"


class _Dataset:
    def __init__(self, dataset):
        self.dataset = dataset
        stats = {}
        for tag, row in (dataset.tag_statistics or {}).items():
            count = int((row or {}).get("count", 0)) if isinstance(row, dict) else int(row or 0)
            key = normalize_tag_for_matching(tag)
            stats[key] = stats.get(key, 0) + count
        self.counts = stats
        self.total = max(int(dataset.total_items or 0), max(stats.values(), default=0))

    def weight(self, key: str) -> float:
        return math.log((self.total + 1) / (self.counts.get(key, 0) + 1)) + 1.0


def _candidates(db, entry: _Dataset, anchor: str):
    from database.models import DatasetCaption, DatasetItem
    from sqlalchemy import func
    rows = (db.query(DatasetCaption.item_id, DatasetCaption.content, DatasetCaption.tag_data, DatasetItem.image_path)
            .join(DatasetItem, DatasetCaption.item_id == DatasetItem.id)
            .filter(DatasetItem.dataset_id == entry.dataset.id, DatasetCaption.caption_type == "tags",
                    func.lower(DatasetCaption.content).like(_like(anchor), escape="\\"))
            .limit(MAX_CANDIDATES).all())
    out = []
    for item_id, content, tag_data, image_path in rows:
        data = _tag_data(content, tag_data)
        keys = {normalize_tag_for_matching(row["tag"]) for row in data}
        if anchor in keys:
            out.append((item_id, data, keys, image_path))
    return out


def _random_item(db, entries: list[_Dataset], rng: random.Random):
    from database.models import DatasetCaption, DatasetItem
    from sqlalchemy import func
    weights = [max(entry.total, 1) for entry in entries]
    for entry in rng.choices(entries, weights, k=len(entries)) + entries:
        row = (db.query(DatasetCaption.item_id, DatasetCaption.content, DatasetCaption.tag_data, DatasetItem.image_path)
               .join(DatasetItem, DatasetCaption.item_id == DatasetItem.id)
               .filter(DatasetItem.dataset_id == entry.dataset.id, DatasetCaption.caption_type == "tags",
                       func.trim(DatasetCaption.content) != "")
               .order_by(func.random()).first())
        if row is not None:
            item_id, content, tag_data, image_path = row
            return entry, item_id, _tag_data(content, tag_data), image_path
    return None


def _ranked(db, entries: list[_Dataset], tokens: list[tuple[str, str]]):
    """Scored candidates over all datasets and the required tags relaxed to find any."""
    keys = [key for _, key in tokens]
    required = [key for key in keys if _category(key) in REQUIRED_CATEGORIES]
    scored, relaxed = [], set()
    for entry in entries:
        present = [key for key in keys if entry.counts.get(key)]
        if not present:
            continue
        needed = sorted((key for key in required if key in present), key=entry.weight, reverse=True)
        anchor = needed[0] if needed else max(present, key=entry.weight)
        candidates = _candidates(db, entry, anchor)
        while needed and not any(set(needed) <= candidate_keys for _, _, candidate_keys, _ in candidates):
            relaxed.add(needed.pop())
        for item_id, data, candidate_keys, image_path in candidates:
            if not set(needed) <= candidate_keys:
                continue
            score = sum(entry.weight(key) for key in keys if key in candidate_keys)
            scored.append((score, entry, item_id, data, image_path))
    scored.sort(key=lambda row: row[0], reverse=True)
    return scored, sorted(relaxed)


def complete_prompt(db, dataset_ids: Iterable[int], prompt: str, *, rng: Optional[random.Random] = None) -> dict:
    """A processed caption of one dataset item, chosen and merged with the typed tags as described above."""
    from database.models import Dataset
    from core.training.caption_processor import get_default_caption_processing_config, process_caption_with_tag_data
    rng = rng or random.Random()
    entries = [_Dataset(dataset) for dataset in db.query(Dataset).filter(Dataset.id.in_(list(dataset_ids))).all()]
    if not entries:
        raise LookupError("The run has no datasets to draw a prompt from")
    tokens = prompt_tokens(prompt)
    scored, relaxed = _ranked(db, entries, tokens) if tokens else ([], [])
    if scored:
        pool = scored[:POOL]
        _, entry, item_id, data, image_path = rng.choices(pool, [row[0] for row in pool])[0]
    else:
        found = _random_item(db, entries, rng)
        if found is None:
            raise LookupError("The run's datasets have no tags captions")
        entry, item_id, data, image_path = found

    typed = {key: text for text, key in tokens}
    merged, matched = [], []
    for row in data:
        key = normalize_tag_for_matching(row["tag"])
        if key in typed:
            merged.append({**row, "tag": typed.pop(key)})
            matched.append(merged[-1]["tag"])
        else:
            merged.append(row)
    missing = list(typed.values())
    merged.extend({"tag": text, "category": _category(key)} for key, text in typed.items())
    config = {**(entry.dataset.caption_processing or get_default_caption_processing_config()),
              "caption_dropout_rate": 0.0}
    caption = process_caption_with_tag_data(
        merged, rng.randint(0, 1_000_000), image_path or str(item_id), config,
        protected_tags=frozenset(text for text, _ in tokens))
    return {"prompt": caption, "dataset_id": entry.dataset.id, "dataset_name": entry.dataset.name,
            "item_id": int(item_id), "matched_tags": matched, "missing_tags": missing,
            "relaxed_tags": [text for text, key in tokens if key in relaxed]}
