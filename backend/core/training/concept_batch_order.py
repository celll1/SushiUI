"""Deterministic concept-focused image batch order."""

from __future__ import annotations

from collections import ChainMap, Counter, defaultdict, deque
from collections.abc import Sized
from dataclasses import asdict, dataclass, is_dataclass, replace
from hashlib import sha256
import json
import math
import random
import re
from .concept_matching import caption_text, concept_name
from typing import Any

from api.param_defaults import TRAINING_DEFAULTS
from .sample_occurrence import CAPTION_RNG_VERSION, make_occurrence, stable_seed, source_identity
from .concept_support import concept_batch_key
from .exposure_resolution import for_config
from .concept_plan_progress import report as report_plan_progress, track as track_plan_progress
from .startup_timing import timed_startup


PLAN_VERSION = 1
# Canonical tag categories, lowercase; matched against tag_data categories and the shared resolver.
CONCEPT_CATEGORIES = ("character", "artist", "copyright", "general", "meta", "model", "rating", "quality")


def _digest(value: Any) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _name(value: str) -> str:
    return concept_name(value)


def _item_id(pair: tuple[dict, Any]) -> tuple[str, str]:
    item, dataset = pair
    return str(getattr(dataset, "unique_id", item.get("dataset_unique_id", ""))), str(source_identity(item))


def _bucket_key(item: dict) -> tuple:
    return concept_batch_key(item)


def _caption_patterns(config):
    """Compile once per plan; no process-wide cache of user captions or aliases."""
    return {
        name: tuple(re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)")
                    for alias in (name, *aliases) if (phrase := caption_text(alias)))
        for name, aliases in config.caption_aliases.items()
    } if config.match_natural_language else {}


@dataclass(frozen=True)
class ConceptOrderConfig:
    category: str
    min_items_per_concept: int
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    focus_batches: int
    local_swap_window: int
    background_placement: str
    background_interval: int
    replay_interval: int
    caption_aliases: dict[str, tuple[str, ...]]
    match_natural_language: bool
    batch_multiplier: int
    batch_multiplier_mode: str
    batch_multiplier_min: int
    batch_multiplier_max: int
    tail_packing_mode: str = TRAINING_DEFAULTS["concept_batch_order"]["tail_packing_mode"]
    tail_packing_window_batches: int = TRAINING_DEFAULTS["concept_batch_order"]["tail_packing_window_batches"]
    tail_packing_max_focus_boundaries: int | None = TRAINING_DEFAULTS["concept_batch_order"]["tail_packing_max_focus_boundaries"]
    tail_packing_resume_policy: str = TRAINING_DEFAULTS["concept_batch_order"]["tail_packing_resume_policy"]

    caption_match_mode: str = TRAINING_DEFAULTS["concept_batch_order"]["caption_match_mode"]
    caption_auto_discover: bool = TRAINING_DEFAULTS["concept_batch_order"]["caption_auto_discover"]
    exposure_priority: str = TRAINING_DEFAULTS["concept_batch_order"]["exposure_priority"]
    exposure_priority_share: float = TRAINING_DEFAULTS["concept_batch_order"]["exposure_priority_share"]
    exposure_resolution_mode: str = TRAINING_DEFAULTS["concept_batch_order"]["exposure_resolution_mode"]
    exposure_resolution_scale_min: float = TRAINING_DEFAULTS["concept_batch_order"]["exposure_resolution_scale_min"]
    exposure_resolution_scale_max: float = TRAINING_DEFAULTS["concept_batch_order"]["exposure_resolution_scale_max"]
    exposure_resolution_bias: str = TRAINING_DEFAULTS["concept_batch_order"]["exposure_resolution_bias"]
    exposure_resolution_extra_resolutions: tuple[int, ...] = tuple(
        TRAINING_DEFAULTS["concept_batch_order"]["exposure_resolution_extra_resolutions"])
    refresh_mode: str = TRAINING_DEFAULTS["concept_batch_order"]["refresh_mode"]
    refresh_gap_batches: int = TRAINING_DEFAULTS["concept_batch_order"]["refresh_gap_batches"]
    refresh_samples: int = TRAINING_DEFAULTS["concept_batch_order"]["refresh_samples"]
    refresh_window_batches: int = TRAINING_DEFAULTS["concept_batch_order"]["refresh_window_batches"]
    refresh_max_share: float = TRAINING_DEFAULTS["concept_batch_order"]["refresh_max_share"]

    @property
    def refreshed(self):
        return self.refresh_mode == "on"

    @property
    def varies_resolution(self):
        return self.exposure_resolution_mode == "vary"

    @property
    def packed(self):
        return self.tail_packing_mode == "bounded_window"

    @property
    def occurrences(self):
        return self.multiplied or self.packed or self.refreshed

    def source_config(self):
        return replace(self, tail_packing_mode="off")

    @property
    def multiplied(self):
        return (self.batch_multiplier > 1 if self.batch_multiplier_mode == "fixed"
                else self.batch_multiplier_max > 1)

    @property
    def plan_version(self):
        return 3 if self.packed else 2 if self.multiplied else PLAN_VERSION

    @classmethod
    def parse(cls, value: dict | None) -> ConceptOrderConfig | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("concept_batch_order must be an object")
        if value.get("enabled") is False:
            return None
        defaults = TRAINING_DEFAULTS["concept_batch_order"]
        unknown = set(value) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown concept_batch_order fields: {sorted(unknown)}")
        data = {**defaults, **value}
        if data["enabled"] is not True:
            return None
        if data["category"] not in CONCEPT_CATEGORIES:
            raise ValueError(f"concept_batch_order.category must be one of {', '.join(CONCEPT_CATEGORIES)}")
        if data["background_placement"] not in ("front", "spread"):
            raise ValueError("concept_batch_order.background_placement must be front or spread")
        for key, minimum in (("min_items_per_concept", 1), ("focus_batches", 0),
                             ("local_swap_window", 0), ("background_interval", 0),
                             ("replay_interval", 0)):
            if type(data[key]) is not int or data[key] < minimum:
                raise ValueError(f"concept_batch_order.{key} must be an integer >= {minimum}")
        if data["local_swap_window"] > 32 or data["focus_batches"] > 10000:
            raise ValueError("concept_batch_order focus/swap setting is too large")
        for key in ("batch_multiplier", "batch_multiplier_min", "batch_multiplier_max"):
            if type(data[key]) is not int or not 1 <= data[key] <= 64:
                raise ValueError(f"concept_batch_order.{key} must be an integer in [1, 64]")
        if data["batch_multiplier_mode"] not in ("fixed", "uniform_int"):
            raise ValueError("Invalid concept_batch_order batch_multiplier_mode")
        if data["batch_multiplier_min"] > data["batch_multiplier_max"]:
            raise ValueError("concept_batch_order multiplier min must not exceed max")
        if data["tail_packing_mode"] not in ("off", "bounded_window"):
            raise ValueError("Invalid concept_batch_order tail_packing_mode")
        if data["tail_packing_resume_policy"] not in ("epoch_boundary", "remaining"):
            raise ValueError("Invalid concept_batch_order tail_packing_resume_policy")
        for key, low in (("tail_packing_window_batches", 1), ("tail_packing_max_focus_boundaries", 0)):
            if key.endswith("boundaries") and data[key] is None:
                continue
            if type(data[key]) is not int or not low <= data[key] <= 4096:
                raise ValueError(f"concept_batch_order.{key} must be an integer in [{low}, 4096]")
        if data["caption_match_mode"] not in ("word", "script_aware"):
            raise ValueError("Invalid concept_batch_order caption_match_mode")
        if data["exposure_priority"] not in ("off", "least_total", "least_mean"):
            raise ValueError("Invalid concept_batch_order exposure_priority")
        share = data["exposure_priority_share"]
        if (isinstance(share, bool) or not isinstance(share, (int, float)) or not math.isfinite(share)
                or not 0 <= share <= 1):
            raise ValueError("concept_batch_order.exposure_priority_share must be a number in [0, 1]")
        for key in ("match_natural_language", "caption_auto_discover"):
            if type(data[key]) is not bool:
                raise ValueError(f"concept_batch_order.{key} must be a boolean")
        if (data["exposure_priority"] != "off" and data["tail_packing_mode"] != "off"
                and data["tail_packing_resume_policy"] == "remaining"):
            raise ValueError("Concept exposure priority cannot migrate remaining packed batches; use epoch_boundary")
        from .exposure_resolution import validate as validate_exposure_resolution
        validate_exposure_resolution(data["exposure_resolution_mode"], data["exposure_resolution_scale_min"],
                                     data["exposure_resolution_scale_max"], data["exposure_resolution_bias"],
                                     data["exposure_resolution_extra_resolutions"])
        if data["exposure_resolution_mode"] == "vary" and not (
                data["batch_multiplier"] > 1 if data["batch_multiplier_mode"] == "fixed"
                else data["batch_multiplier_max"] > 1):
            raise ValueError("concept_batch_order.exposure_resolution_mode=vary moves repeated multiplier "
                             "exposures; it requires a batch multiplier above 1")
        if data["refresh_mode"] not in ("off", "on"):
            raise ValueError("Invalid concept_batch_order refresh_mode")
        for key, low, high in (("refresh_gap_batches", 1, 10_000_000), ("refresh_samples", 1, 64),
                               ("refresh_window_batches", 1, 4096)):
            if type(data[key]) is not int or not low <= data[key] <= high:
                raise ValueError(f"concept_batch_order.{key} must be an integer in [{low}, {high}]")
        share = data["refresh_max_share"]
        if (isinstance(share, bool) or not isinstance(share, (int, float)) or not math.isfinite(share)
                or not 0 < share <= 1):
            raise ValueError("concept_batch_order.refresh_max_share must be a number in (0, 1]")
        if (data["refresh_mode"] == "on" and data["tail_packing_mode"] != "off"
                and data["tail_packing_resume_policy"] == "remaining"):
            raise ValueError("Concept refresh cannot pack remaining batches mid-epoch; use epoch_boundary")
        if not isinstance(data["include"], list) or not isinstance(data["exclude"], list):
            raise ValueError("concept_batch_order include/exclude must be lists")
        if not isinstance(data["caption_aliases"], dict):
            raise ValueError("concept_batch_order.caption_aliases must be an object")
        aliases = {}
        for key, names in data["caption_aliases"].items():
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                raise ValueError("concept_batch_order caption aliases must be string lists")
            normalized = _name(key)
            if not normalized or normalized in aliases:
                raise ValueError("Concept caption names must be nonempty and unique after normalization")
            aliases[normalized] = tuple(names)
        return cls(data["category"], data["min_items_per_concept"],
                   tuple(_name(x) for x in data["include"]),
                   tuple(_name(x) for x in data["exclude"]),
                   data["focus_batches"], data["local_swap_window"],
                   data["background_placement"], data["background_interval"],
                   data["replay_interval"], aliases, bool(data["match_natural_language"]),
                   data["batch_multiplier"], data["batch_multiplier_mode"],
                   data["batch_multiplier_min"], data["batch_multiplier_max"],
                   data["tail_packing_mode"], data["tail_packing_window_batches"],
                   data["tail_packing_max_focus_boundaries"], data["tail_packing_resume_policy"],
                   data["caption_match_mode"], data["caption_auto_discover"], data["exposure_priority"],
                   float(data["exposure_priority_share"]), data["exposure_resolution_mode"],
                   float(data["exposure_resolution_scale_min"]), float(data["exposure_resolution_scale_max"]),
                   data["exposure_resolution_bias"], tuple(sorted(data["exposure_resolution_extra_resolutions"])),
                   refresh_mode=data["refresh_mode"], refresh_gap_batches=data["refresh_gap_batches"],
                   refresh_samples=data["refresh_samples"], refresh_window_batches=data["refresh_window_batches"],
                   refresh_max_share=float(data["refresh_max_share"]))

    def fingerprint(self) -> str:
        data = asdict(self)
        data.pop("tail_packing_resume_policy")
        # Changes only the recorded epoch permutation, never the base plan.
        data.pop("exposure_priority_share")
        if not self.match_natural_language or self.caption_match_mode == "word":
            data.pop("caption_match_mode")
        if not self.match_natural_language or not self.caption_auto_discover:
            data.pop("caption_auto_discover")
        if self.exposure_priority == "off":
            data.pop("exposure_priority")
        if not self.varies_resolution:
            data = {key: value for key, value in data.items() if not key.startswith("exposure_resolution_")}
        elif not self.exposure_resolution_extra_resolutions:
            data.pop("exposure_resolution_extra_resolutions")
        if not self.packed:
            data = {key: value for key, value in data.items() if not key.startswith("tail_packing_")}
        if not self.refreshed:
            data = {key: value for key, value in data.items() if not key.startswith("refresh_")}
        if not self.multiplied:
            data = {key: value for key, value in data.items() if not key.startswith("batch_multiplier")}
        elif self.batch_multiplier_mode == "fixed":
            del data["batch_multiplier_min"], data["batch_multiplier_max"]
        else:
            del data["batch_multiplier"]
        return _digest(data)


@dataclass
class ConceptBatchPlan:
    batches: list[list[tuple[dict, Any]]]
    labels: list[str | tuple[str, ...] | None]
    replay: list[bool]
    classification_hash: str
    digest: str
    concept_count: int
    focus_items: int
    background_items: int
    partial_batches: int
    replay_batches: int
    missing_tag_data: int
    uncategorized_items: int
    missing_includes: tuple[str, ...]
    tail_packing: dict | None = None
    member_labels: list | None = None
    member_replay: list | None = None
    exposure_priority: dict | None = None
    refresh: dict | None = None
    append: dict | None = None

    def state(self, config: ConceptOrderConfig, seed: int, crop_fingerprint: str | None) -> dict:
        state = {"version": config.plan_version, "seed": seed,
                "config_hash": config.fingerprint(),
                "classification_hash": self.classification_hash,
                "crop_plan_fingerprint": crop_fingerprint,
                "batch_count": len(self.batches), "digest": self.digest}
        if config.occurrences:
            state["caption_rng_version"] = CAPTION_RNG_VERSION
            state["sample_count"] = sum(map(len, self.batches))
            state["multiplier_samples"] = sum(
                item.get("_sample_occurrence", {}).get("kind") == "multiplier"
                for batch in self.batches for item, _ in batch)
        if self.exposure_priority is not None:
            state["exposure_priority"] = {**self.exposure_priority,
                                          "permutation": list(self.exposure_priority["permutation"])}
        if self.tail_packing is not None:
            state["tail_packing"] = {**self.tail_packing, "source_state": {
                **self.tail_packing["source_state"], "crop_plan_fingerprint": crop_fingerprint}}
        if self.refresh is not None:
            state["refresh"] = self.refresh
        if self.append is not None:
            state["append"] = self.append
        return state


def _candidate_tags(item: dict, category: str, tag_manager: Any) -> tuple[set[str], bool, bool]:
    if not item.get("is_tags_format", False):
        return set(), False, False
    raw = item.get("tag_data")
    if raw:
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(data, list):
                result = {_name(t["tag"]) for t in data if
                          isinstance(t, dict) and str(t.get("category", "")).casefold() == category
                          and t.get("tag")}
                return result, False, False
        except (ValueError, TypeError, KeyError):
            pass
    raw_caption = item.get("raw_caption") or ""
    if not raw_caption:
        return set(), True, False
    if tag_manager is None:
        from core.training.tag_group_utils import get_tag_group_manager
        tag_manager = get_tag_group_manager()
    tags = [t.strip() for t in raw_caption.split(",") if t.strip()]
    result = {_name(t) for t in tags if
              str(tag_manager.get_tag_group(t) or "").casefold() == category}
    return result, True, not bool(result)


def _item_names(item, config, tag_manager, matcher, caption_patterns, row=None):
    tags, was_missing, was_uncategorized = row or _candidate_tags(item, config.category, tag_manager)
    tags = set(tags)
    if config.match_natural_language:
        captions = []
        if not item.get("is_tags_format", False):
            captions.append(item.get("raw_caption") or "")
        aux = (item.get("_captions_by_type") or {}).get("natural_language")
        if aux:
            captions.append(aux.get("content") or "")
        if matcher is not None:
            for caption in captions:
                tags.update(matcher.match(caption))
        else:
            normalized_captions = tuple(caption_text(caption) for caption in captions)
            for name, patterns in caption_patterns.items():
                if any(pattern.search(caption) for caption in normalized_captions for pattern in patterns):
                    tags.add(name)
    if config.include:
        tags.intersection_update(config.include)
    tags.difference_update(config.exclude)
    return tags, was_missing, was_uncategorized


def classify_late_items(items, config, eligible, seed):
    """Concept of items arriving after an epoch was planned; ``eligible`` holds that plan's concepts.

    A concept outside the plan qualifies when the late items alone reach
    ``min_items_per_concept``. Sets ``_concept_exposure_groups`` like the planner and
    returns ``[(pair, name or None)]``.
    """
    tag_manager = None
    if any(item.get("is_tags_format", False) and not item.get("tag_data") for item, _ in items):
        from core.training.tag_group_utils import get_tag_group_manager
        tag_manager = get_tag_group_manager()
    indexed = config.match_natural_language and (config.caption_auto_discover or config.caption_match_mode != "word")
    caption_patterns = {} if indexed else _caption_patterns(config)
    matcher = None
    if indexed:
        from .concept_matching import CaptionMatcher
        names = {name: () for name in sorted(eligible)}
        names.update(config.caption_aliases)
        matcher = CaptionMatcher(names, script_aware=config.caption_match_mode == "script_aware")
    names = [_item_names(pair[0], config, tag_manager, matcher, caption_patterns)[0] for pair in items]
    counts = Counter(name for row in names for name in row)
    eligible = set(eligible) | {name for name, count in counts.items() if count >= config.min_items_per_concept}
    result = []
    for pair, row in zip(items, names):
        choices = row & eligible
        pair[0]["_concept_exposure_groups"] = tuple(sorted(choices))
        name = min(choices, key=lambda n: _digest((seed, _item_id(pair), n))) if choices else None
        result.append((pair, name))
    return result


def _classification(items: list[tuple[dict, Any]], config: ConceptOrderConfig,
                    seed: int, *, fingerprint: bool = True) -> tuple[dict[str, list[tuple[dict, Any]]],
                                        list[tuple[dict, Any]], str, int, int, tuple[str, ...]]:
    tag_manager = None
    indexed = config.match_natural_language and (config.caption_auto_discover or config.caption_match_mode != "word")
    caption_patterns = {} if indexed else _caption_patterns(config)
    discovered = set(config.include) if config.caption_auto_discover else set()
    preclassified = {}
    if config.caption_auto_discover and config.match_natural_language:
        if any(item.get("is_tags_format", False) and not item.get("tag_data") for item, _ in items):
            from core.training.tag_group_utils import get_tag_group_manager
            tag_manager = get_tag_group_manager()
        for pair in track_plan_progress(items, "Discovering concepts"):
            row = _candidate_tags(pair[0], config.category, tag_manager)
            preclassified[_item_id(pair)] = row
            discovered.update(row[0])
            aux = (pair[0].get("_captions_by_type") or {}).get("tags")
            if aux and aux.get("is_tags_format", True):
                discovery_item = dict(is_tags_format=True, raw_caption=aux.get("content"), tag_data=aux.get("tag_data"))
                discovered.update(_candidate_tags(discovery_item, config.category, tag_manager)[0])
    matcher = None
    report_plan_progress("Preparing caption matcher and item order")
    if indexed:
        from .concept_matching import CaptionMatcher
        names = {name: () for name in sorted(discovered)}
        names.update(config.caption_aliases)
        matcher = CaptionMatcher(names, script_aware=config.caption_match_mode == "script_aware")
    names_by_id: dict[tuple[str, str], set[str]] = {}
    missing, uncategorized = 0, 0
    # Refresh-pool items are reachable only through the refresh pass.
    ordered = sorted((pair for pair in items if not pair[0].get("_concept_refresh_only")), key=_item_id)
    classification_digest = sha256()
    for pair in track_plan_progress(ordered, "Matching captions and tags"):
        item, _ = pair
        if not item.get("tag_data") and item.get("is_tags_format", False):
            if tag_manager is None:
                from core.training.tag_group_utils import get_tag_group_manager
                tag_manager = get_tag_group_manager()
        tags, was_missing, was_uncategorized = _item_names(
            item, config, tag_manager, matcher, caption_patterns,
            preclassified[_item_id(pair)] if preclassified else None)
        missing += int(was_missing)
        uncategorized += int(was_uncategorized)
        names_by_id[_item_id(pair)] = tags
        if fingerprint:
            classification_digest.update(json.dumps(
                (_item_id(pair), sorted(tags), item.get("raw_caption"),
                 item.get("tag_data"), item.get("_captions_by_type")),
                ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
            classification_digest.update(b"\n")
    report_plan_progress("Counting concept memberships")
    counts = Counter(name for names in names_by_id.values() for name in names)
    missing_includes = tuple(sorted(set(config.include) - set(counts)))
    eligible = {name for name, count in counts.items()
                if count >= config.min_items_per_concept}
    groups: dict[str, list[tuple[dict, Any]]] = defaultdict(list)
    background = []
    assigned = Counter()
    for pair in track_plan_progress(ordered, "Assigning items to concept groups"):
        choices = names_by_id[_item_id(pair)] & eligible
        pair[0]["_concept_exposure_groups"] = tuple(sorted(choices))
        if not choices:
            background.append(pair)
            continue
        name = min(choices, key=lambda n: (assigned[n], _digest((seed, _item_id(pair), n))))
        groups[name].append(pair)
        assigned[name] += 1
    return dict(groups), background, classification_digest.hexdigest(), missing, uncategorized, missing_includes


def _make_batches(items: list[tuple[dict, Any]], batch_size: int,
                  rng: random.Random) -> list[list[tuple[dict, Any]]]:
    buckets: dict[tuple[int, int, bool], list[tuple[dict, Any]]] = defaultdict(list)
    for pair in items:
        buckets[_bucket_key(pair[0])].append(pair)
    batches = []
    for key in sorted(buckets):
        members = buckets[key]
        rng.shuffle(members)
        batches.extend(members[i:i + batch_size] for i in range(0, len(members), batch_size))
    rng.shuffle(batches)
    return batches


def _batch_digest(batches: list[list[tuple[dict, Any]]],
                  labels: list[str | None], replay: list[bool]) -> str:
    digest = sha256()
    for batch, name, repeated in zip(track_plan_progress(batches, "Checking batch order", "batches"), labels, replay):
        members = []
        for pair in batch:
            item = pair[0]
            crop = item.get("_crop_spec")
            member = (_item_id(pair), _bucket_key(item), item.get("reference_images"),
                      asdict(crop) if is_dataclass(crop) else str(crop))
            if "_ming_supervision_identity" in item:
                member += (item["_ming_supervision_identity"],)
            if "_sample_occurrence" in item:
                member += (item["_sample_occurrence"], item.get("_caption_processing_config"))
            members.append(member)
        digest.update(json.dumps((name, repeated, members), ensure_ascii=False,
                                 sort_keys=True, default=str).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _source_schedule(items, batch_size, config, epoch, seed, *, fingerprint=True,
                     classification=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    rng = random.Random(int.from_bytes(sha256(
        f"{seed}|{epoch}|{PLAN_VERSION}".encode("utf-8")).digest()[:8], "big"))
    groups, background, classification_hash, missing, uncategorized, missing_includes = (
        _classification(items, config, seed, fingerprint=fingerprint)
        if classification is None else classification)
    if classification is None:
        report_plan_progress("Building source batches")
    queues = {name: deque(_make_batches(members, batch_size, rng))
              for name, members in sorted(groups.items())}
    background_batches = _make_batches(background, batch_size, rng)
    segments: list[tuple[str, list[list[tuple[dict, Any]]]]] = []
    while any(queues.values()):
        names = [name for name, queue in queues.items() if queue]
        rng.shuffle(names)
        for name in names:
            queue = queues[name]
            n = min(config.focus_batches or len(queue), len(queue))
            segment = [queue.popleft() for _ in range(n)]
            segments.append((name, segment))

    return (rng, groups, background, classification_hash, missing, uncategorized,
            missing_includes, background_batches, segments)


def _exposure_bucket(resolutions, pair, epoch, seed, exposure_index):
    if resolutions is None:
        return None
    return resolutions.choose(pair, stable_seed(seed, epoch, *_item_id(pair), exposure_index, "exposure-resolution-v1"))


def _exposure_key(resolutions, pair, epoch, seed, exposure_index):
    bucket = _exposure_bucket(resolutions, pair, epoch, seed, exposure_index)
    return _bucket_key(ChainMap({"bucket_width": bucket.width, "bucket_height": bucket.height,
                                 "width": bucket.width, "height": bucket.height}, pair[0]))


def _segment_multiplicities(members, config, epoch, seed):
    if config.batch_multiplier_mode == "fixed":
        return {_item_id(pair): config.batch_multiplier for pair in members}
    multiplicities = {}
    for pair in members:
        identity = _item_id(pair)
        if identity not in multiplicities:
            draw = random.Random(stable_seed(seed, epoch, identity, "multiplier-v2"))
            multiplicities[identity] = draw.randint(config.batch_multiplier_min, config.batch_multiplier_max)
    return multiplicities


def mean_multiplicity(config) -> float:
    """Mean exposures per epoch of a concept member."""
    if config is None or not config.multiplied:
        return 1.0
    return (config.batch_multiplier if config.batch_multiplier_mode == "fixed"
            else (config.batch_multiplier_min + config.batch_multiplier_max) / 2)


def expected_multiplicities(items, config):
    """Mean exposures per epoch of each concept member, keyed by ``id(item)``; others expose once."""
    if not config.multiplied:
        return {}
    mean = mean_multiplicity(config)
    groups = _classification(items, config, 0, fingerprint=False)[0]
    return {id(pair[0]): mean for members in groups.values() for pair in members}


def count_concept_batches(items, batch_size, config, epoch, seed, *, packing_start_batch=0):
    """Count exact unmerged exposures without allocating caption views or digests."""
    # Replay, packing and refresh depend on member order; retain their complete planner.
    # Refresh counts here start without carried-in gaps, so later epochs are estimates.
    if config.replay_interval or config.packed or config.refreshed:
        return len(build_concept_batch_plan(items, batch_size, config, epoch, seed,
                                           packing_start_batch=packing_start_batch).batches)
    return _count_concept_batches(items, batch_size, config, epoch, seed)


def _count_concept_batches(items, batch_size, config, epoch, seed, *, classification=None):
    (*_, background_batches, segments) = _source_schedule(
        items, batch_size, config, epoch, seed, fingerprint=False, classification=classification)
    count = len(background_batches) + sum(len(segment) for _, segment in segments)
    resolutions = for_config(config)
    if resolutions is not None:
        for _, segment in segments:
            members = [pair for batch in segment for pair in batch]
            multiplicities = _segment_multiplicities(members, config, epoch, seed)
            for exposure_index in range(1, max(multiplicities.values())):
                active = Counter(_exposure_key(resolutions, pair, epoch, seed, exposure_index)
                                 for pair in members if multiplicities[_item_id(pair)] > exposure_index)
                count += sum((size + batch_size - 1) // batch_size for size in active.values())
        return count
    if config.batch_multiplier_mode == "fixed":
        return len(background_batches) + config.batch_multiplier * sum(len(segment) for _, segment in segments)
    if config.multiplied:
        for _, segment in segments:
            members = [pair for batch in segment for pair in batch]
            multiplicities = _segment_multiplicities(members, config, epoch, seed)
            bucket_counts = Counter((_bucket_key(pair[0]), multiplicities[_item_id(pair)])
                                    for pair in members)
            for exposure_index in range(1, max(multiplicities.values())):
                active = Counter()
                for (bucket, multiplicity), size in bucket_counts.items():
                    if multiplicity > exposure_index:
                        active[bucket] += size
                count += sum((size + batch_size - 1) // batch_size for size in active.values())
    return count


def count_concept_epochs(prepare, epochs, batch_size, config, seed, *,
                         reuse_geometry=False, packing_starts=None):
    """Reuse only owner-proven fixed geometry, within this preview invocation."""
    prepared = classification = None
    counts = []
    total_epochs = len(epochs) if isinstance(epochs, Sized) else 0
    reuse_classification = reuse_geometry and not (config.replay_interval or config.packed)
    for epoch in epochs:
        if prepared is None or not reuse_geometry:
            prepared = prepare(epoch)
        if reuse_classification and classification is None:
            classification = _classification(prepared, config, seed, fingerprint=False)
        report_plan_progress("Counting batches by epoch", len(counts), total_epochs, "epochs")
        if reuse_classification:
            counts.append(_count_concept_batches(prepared, batch_size, config, epoch, seed,
                                                classification=classification))
        else:
            counts.append(count_concept_batches(prepared, batch_size, config, epoch, seed,
                packing_start_batch=(packing_starts or {}).get(epoch, 0)))
        report_plan_progress("Counting batches by epoch", len(counts), total_epochs, "epochs")
    return counts


@timed_startup("concept_execution_plan")
def build_concept_batch_plan(items: list[tuple[dict, Any]], batch_size: int,
                             config: ConceptOrderConfig, epoch: int,
                             seed: int, *, packing_start_batch: int = 0,
                             refresh_carry: dict | None = None, refresh: bool = True) -> ConceptBatchPlan:
    (rng, groups, background, classification_hash, missing, uncategorized,
     missing_includes, background_batches, segments) = _source_schedule(
        items, batch_size, config, epoch, seed)
    resolutions = for_config(config)

    report_plan_progress("Arranging focus and background batches")
    focus_batches = [batch for _, segment in segments for batch in segment]
    focus_labels = [name for name, segment in segments for _ in segment]
    # A boundary exchange moves each participating batch by at most the window.
    if config.local_swap_window:
        pos = 0
        previous_end = -1
        for i in range(len(segments) - 1):
            pos += len(segments[i][1])
            width = min(config.local_swap_window, len(segments[i][1]),
                        len(segments[i + 1][1]))
            if width and pos - width > previous_end:
                width = rng.randrange(width + 1)
                if width:
                    focus_batches[pos-width:pos+width] = (
                        focus_batches[pos:pos+width] + focus_batches[pos-width:pos])
                    focus_labels[pos-width:pos+width] = (
                        focus_labels[pos:pos+width] + focus_labels[pos-width:pos])
                    previous_end = pos + width - 1

    if config.multiplied:
        expanded_batches, expanded_labels, expanded_segments = [], [], []
        segment_rounds = Counter()
        source_segments = {}
        for name, segment in track_plan_progress(segments, "Preparing repeated exposures", "segments"):
            sid = f"{name}:{segment_rounds[name]}"
            segment_rounds[name] += 1
            for batch in segment:
                for pair in batch:
                    source_segments[_item_id(pair)] = sid
        pos = 0
        segment_rounds.clear()
        for name, segment in track_plan_progress(segments, "Building repeated exposures", "segments"):
            sid = f"{name}:{segment_rounds[name]}"
            segment_rounds[name] += 1
            local_batches = [[make_occurrence(pair, epoch=epoch, seed=seed,
                              segment=source_segments[_item_id(pair)], index=0, kind="base")
                              for pair in batch]
                             for batch in focus_batches[pos:pos + len(segment)]]
            local_labels = focus_labels[pos:pos + len(segment)]
            pos += len(segment)
            members = [pair for batch in segment for pair in batch]
            multiplicities = _segment_multiplicities(members, config, epoch, seed)
            for exposure_index in range(1, max(multiplicities.values())):
                repeated = [make_occurrence(pair, epoch=epoch, seed=seed, segment=sid,
                                            index=exposure_index, kind="multiplier",
                                            bucket=_exposure_bucket(resolutions, pair, epoch, seed, exposure_index))
                            for pair in members if multiplicities[_item_id(pair)] > exposure_index]
                round_batches = _make_batches(repeated, batch_size, random.Random(
                    stable_seed(seed, epoch, sid, exposure_index, "rebatch-v2")))
                if local_batches and len(round_batches) > 1:
                    previous = {_item_id(pair) for pair in local_batches[-1]}
                    candidate = next((i for i, batch in enumerate(round_batches)
                                      if previous.isdisjoint(_item_id(pair) for pair in batch)), None)
                    if candidate is not None:
                        round_batches[0], round_batches[candidate] = round_batches[candidate], round_batches[0]
                local_batches.extend(round_batches)
                local_labels.extend([name] * len(round_batches))
            expanded_batches.extend(local_batches)
            expanded_labels.extend(local_labels)
            expanded_segments.append((name, local_batches))
        focus_batches, focus_labels, segments = expanded_batches, expanded_labels, expanded_segments
        background_batches = [[make_occurrence(pair, epoch=epoch, seed=seed,
                              segment="background", index=0, kind="base") for pair in batch]
                              for batch in background_batches]

    base_batches: list[list[tuple[dict, Any]]] = []
    base_labels: list[str | None] = []
    bg_idx = 0
    if config.background_placement == "front":
        for focus_idx, (batch, name) in enumerate(zip(focus_batches, focus_labels), 1):
            base_batches.append(batch)
            base_labels.append(name)
            if (config.background_interval and
                    focus_idx % config.background_interval == 0 and
                    bg_idx < len(background_batches)):
                base_batches.append(background_batches[bg_idx])
                base_labels.append(None)
                bg_idx += 1
    else:
        pos = 0
        total_focus = len(focus_batches)
        for i, (_, segment) in enumerate(segments, 1):
            n = len(segment)
            base_batches.extend(focus_batches[pos:pos+n])
            base_labels.extend(focus_labels[pos:pos+n])
            pos += n
            target = (i * len(background_batches)) // len(segments)
            while bg_idx < target:
                base_batches.append(background_batches[bg_idx])
                base_labels.append(None)
                bg_idx += 1
        assert pos == total_focus
    base_batches.extend(background_batches[bg_idx:])
    base_labels.extend([None] * (len(background_batches) - bg_idx))

    batches: list[list[tuple[dict, Any]]] = []
    labels: list[str | None] = []
    replay: list[bool] = []
    seen: dict[str, list[list[tuple[dict, Any]]]] = defaultdict(list)
    last_seen: dict[str, int] = {}
    replay_counts = Counter()
    for idx, (batch, name) in enumerate(zip(base_batches, base_labels)):
        batches.append(batch)
        labels.append(name)
        replay.append(False)
        if name is not None:
            if not config.multiplied or all(
                    pair[0]["_sample_occurrence"]["kind"] == "base" for pair in batch):
                seen[name].append(batch)
            last_seen[name] = idx
        if config.replay_interval and (idx + 1) % config.replay_interval == 0:
            choices = [n for n in seen if idx - last_seen[n] >= config.replay_interval]
            if choices:
                selected = rng.choice(sorted(choices))
                chosen = rng.choice(seen[selected])
                if config.multiplied:
                    repeated_batch = []
                    for pair in chosen:
                        key = _item_id(pair)
                        replay_counts[key] += 1
                        repeated_batch.append(make_occurrence(pair, epoch=epoch, seed=seed,
                            segment=pair[0]["_sample_occurrence"]["segment"],
                            index=replay_counts[key], kind="replay"))
                    chosen = repeated_batch
                batches.append(chosen)
                labels.append(selected)
                replay.append(True)
                last_seen[selected] = idx
    plan = ConceptBatchPlan(
        batches, labels, replay, classification_hash,
        _batch_digest(batches, labels, replay), len(groups),
        sum(map(len, groups.values())), len(background),
        sum(len(batch) < batch_size for batch in batches), sum(replay),
        missing, uncategorized, missing_includes)
    if config.packed:
        report_plan_progress("Packing partial batches")
        from .concept_tail_packing import pack_tails
        source_state = plan.state(config.source_config(), seed, None)
        if not config.multiplied:
            counts = Counter()
            for rank, (batch, name, repeated) in enumerate(zip(batches, labels, replay)):
                views = []
                for pair in batch:
                    key = _item_id(pair)
                    kind = "replay" if repeated else "base"
                    index = counts[(key, kind)]
                    counts[(key, kind)] += 1
                    views.append(make_occurrence(pair, epoch=epoch, seed=seed,
                                 segment=f"source:{rank}", index=index, kind=kind))
                batches[rank] = views
        packed, names, repeated, provenance, stats = pack_tails(
            batches, labels, replay, batch_size, config.tail_packing_window_batches,
            config.tail_packing_max_focus_boundaries, start=packing_start_batch)
        plan.batches, plan.member_labels, plan.member_replay = packed, names, repeated
        plan.labels = [group[0] if len(set(group)) == 1 else tuple(group) for group in names]
        plan.replay = [all(group) for group in repeated]
        plan.partial_batches = sum(len(batch) < batch_size for batch in packed)
        plan.tail_packing = {**stats, "source_state": source_state,
                             "provenance_digest": _digest(provenance)}
        plan.digest = _digest([_batch_digest(packed, plan.labels, plan.replay), provenance])
    if refresh and config.refreshed and config.exposure_priority == "off":
        # With exposure priority the trainer refreshes after the priority permutation,
        # so absence is measured in the order batches actually run.
        refresh_concept_plan(plan, items, batch_size, config, epoch, seed, refresh_carry)
    return plan


def refresh_concept_plan(plan, items, batch_size, config, epoch, seed, carry=None):
    report_plan_progress("Refreshing long-absent concepts")
    from .concept_refresh import apply as apply_refresh
    apply_refresh(plan, batch_size, config, epoch, seed, carry,
                  pool=[pair for pair in items if pair[0].get("_concept_refresh_only")])
