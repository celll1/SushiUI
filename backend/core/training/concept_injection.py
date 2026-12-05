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
