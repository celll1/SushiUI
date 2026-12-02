"""Run-wide tag co-occurrence statistics and the implied-tag dropout table.

See docs/plans/IMPLIED_TAG_DROPOUT_DESIGN_2026-12.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import Counter
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from api.param_defaults import TRAINING_DEFAULTS
from core.training.tag_group_utils import PERSON_COUNT_TAGS, normalize_tag_for_matching, special_tag_group

ANCHOR_RANK = {"Character": 3, "Copyright": 2, "General": 1}
EVIDENCE_UNITS = ("artist", "image")
TABLE_VERSION = 3
_D = TRAINING_DEFAULTS["implied_tag_dropout"]


@dataclass(frozen=True)
class ImpliedDropoutParams:
    min_conditional: float = _D["min_conditional"]
    min_lift: float = _D["min_lift"]
    strength: float = _D["strength"]
    max_probability: float = _D["max_probability"]
    share_cap: float = _D["share_cap"]
    min_support: int = _D["min_support"]
    # Wilson lower bound on P(B|A) over the evidence units; 0 uses the point estimate.
    confidence_z: float = _D["confidence_z"]
    # "artist": P(B|A) is the mean over A's artist groups and n is the group count; "image": over images.
    evidence_unit: str = _D["evidence_unit"]
    anchor_categories: tuple[str, ...] = tuple(_D["anchor_categories"])
    # General anchors are tags in at most this fraction of the weighted samples; 0 disables them.
    general_anchor_max_share: float = _D["general_anchor_max_share"]
    target_categories: tuple[str, ...] = tuple(_D["target_categories"])
    exclude_tags: tuple[str, ...] = tuple(_D["exclude_tags"])

    @classmethod
    def from_dict(cls, data: Mapping | None) -> "ImpliedDropoutParams":
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        for key in ("anchor_categories", "target_categories", "exclude_tags"):
            if key in values:
                values[key] = tuple(values[key] or ())
        params = cls(**values)
        if not 0.0 <= params.min_conditional < 1.0:
            raise ValueError("implied dropout min_conditional must be in [0, 1)")
        if not 0.0 <= params.share_cap < 1.0:
            raise ValueError("implied dropout share_cap must be in [0, 1)")
        if params.evidence_unit not in EVIDENCE_UNITS:
            raise ValueError(f"Invalid implied dropout evidence_unit: {params.evidence_unit}")
        if params.confidence_z < 0:
            raise ValueError("implied dropout confidence_z must be >= 0")
        if not 0.0 <= params.max_probability <= 1.0 or not 0.0 <= params.strength <= 1.0:
            raise ValueError("implied dropout strength and max_probability must be in [0, 1]")
        return params

    def anchor_rank(self, category: str) -> int:
        return ANCHOR_RANK.get(category, 0) if category in self.anchor_categories else 0


# Fields that decide what is counted; the rest only filter pairs and can change without a recount.
COUNT_FIELDS = ("anchor_categories", "general_anchor_max_share", "min_support", "evidence_unit")


@lru_cache(maxsize=None)
def _key(tag: str) -> str:
    return normalize_tag_for_matching(tag)


def _accumulate(counter: Counter, keys: Iterable[str], weight: float) -> None:
    if weight == 1:
        counter.update(keys)
    else:
        for key in keys:
            counter[key] += weight


def _unpack(sample) -> tuple[Sequence[Mapping], float, str]:
    return sample[0], sample[1], str(sample[2]) if len(sample) > 2 else ""


class CooccurrenceCounts:
    """Weighted tag counts plus anchor x co-tag counts, and unweighted image counts per tag.

    Weights (expected exposures) set the probabilities; image counts measure the evidence.
    ``count`` takes ``(tag_data, weight[, source])``; ``source`` groups images without an
    artist tag (one group per source) for the artist evidence unit.

    Pass 1 counts Character/Copyright pairs. General anchors need the global counts, so a
    second pass counts their pairs when they are enabled. The artist unit adds a last pass
    that counts each anchor's co-tags with weight 1 / (images of the anchor in that artist
    group), so a co-tag's sum over the group count is the mean over the anchor's groups.
    """

    def __init__(self, params: ImpliedDropoutParams):
        self.params = params
        self.total = 0.0
        self.tag_counts: Counter = Counter()
        self.image_counts: Counter = Counter()
        self.categories: dict[str, str] = {}
        self.pair_counts: dict[str, Counter] = {}
        self.general_anchors: frozenset[str] = frozenset()
        self.anchor_groups: dict[str, Counter] = {}
        self.group_pairs: dict[str, Counter] = {}

    def _sample_keys(self, tag_data: Sequence[Mapping]) -> dict[str, str]:
        keys: dict[str, str] = {}
        for entry in tag_data:
            key = _key(entry.get("tag", ""))
            if key and key not in keys:
                keys[key] = entry.get("category") or "Unknown"
        return keys

    def _add_singles(self, keys: Mapping[str, str], weight: float) -> None:
        self.total += weight
        _accumulate(self.tag_counts, keys.keys(), weight)
        self.image_counts.update(keys.keys())
        for key, category in keys.items():
            if self.categories.get(key, "Unknown") == "Unknown":
                # Rating/Quality special tags win over stored categories, as in the shared resolver.
                self.categories[key] = special_tag_group(key) or category

    def _anchors(self, keys: Mapping[str, str], general: bool) -> list[str]:
        anchors = []
        for key, category in keys.items():
            rank = self.params.anchor_rank(category)
            if (rank == 1 and general and key in self.general_anchors) or (rank > 1 and not general):
                anchors.append(key)
        return anchors

    @staticmethod
    def _group(keys: Mapping[str, str], source: str) -> str:
        artists = sorted(key for key, category in keys.items() if category == "Artist")
        return "|".join(artists) if artists else f"?{source}"

    def _add_pairs(self, keys: Mapping[str, str], weight: float, anchors: list[str], group: str) -> None:
        for anchor in anchors:
            _accumulate(self.pair_counts.setdefault(anchor, Counter()),
                        (key for key in keys if key != anchor), weight)
            if self.params.evidence_unit == "artist":
                self.anchor_groups.setdefault(anchor, Counter())[group] += 1

    def _select_general_anchors(self) -> None:
        limit = self.params.general_anchor_max_share * self.total
        if "General" not in self.params.anchor_categories or limit <= 0:
            self.general_anchors = frozenset()
            return
        self.general_anchors = frozenset(
            key for key, count in self.tag_counts.items()
            if self.categories.get(key) == "General"
            and self.image_counts[key] >= self.params.min_support and count <= limit
            and key not in PERSON_COUNT_TAGS
        )

    def count(self, samples: Iterable) -> "CooccurrenceCounts":
        """Count over ``(tag_data, weight[, source])``; ``samples`` must be re-iterable."""
        for sample in samples:
            tag_data, weight, source = _unpack(sample)
            keys = self._sample_keys(tag_data)
            self._add_singles(keys, weight)
            self._add_pairs(keys, weight, self._anchors(keys, False), self._group(keys, source))
        self._select_general_anchors()
        if self.general_anchors:
            for sample in samples:
                tag_data, weight, source = _unpack(sample)
                keys = self._sample_keys(tag_data)
                self._add_pairs(keys, weight, self._anchors(keys, True), self._group(keys, source))
        if self.params.evidence_unit == "artist":
            for sample in samples:
                tag_data, _, source = _unpack(sample)
                keys = self._sample_keys(tag_data)
                group = self._group(keys, source)
                for anchor in self._anchors(keys, False) + self._anchors(keys, True):
                    _accumulate(self.group_pairs.setdefault(anchor, Counter()),
                                (key for key in keys if key != anchor), 1.0 / self.anchor_groups[anchor][group])
        return self


@dataclass(frozen=True)
class ImpliedPair:
    anchor: str
    target: str
    anchor_images: int
    anchor_artists: int
    anchor_count: float
    pair_count: float
    target_count: float
    conditional: float
    artist_conditional: float
    conditional_lower: float
    lift: float
    share: float
    probability: float


def _wilson_lower(p: float, n: int, z: float) -> float:
    if z <= 0 or n <= 0:
        return p
    z2 = z * z
    center = p + z2 / (2 * n)
    spread = z * (p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5
    return max(0.0, (center - spread) / (1 + z2 / n))


def _pair_probability(params: ImpliedDropoutParams, n_a: float, n_ab: float, n_b: float,
                      conditional: float) -> float:
    p_absorb = 0.0
    if conditional >= params.min_conditional:
        p_absorb = params.strength * (conditional - params.min_conditional) / (1.0 - params.min_conditional)
    p_share = 0.0
    if params.share_cap > 0 and n_ab / n_b > params.share_cap:
        rho = params.share_cap
        p_share = max(0.0, 1.0 - rho * (n_b - n_ab) / ((1.0 - rho) * n_ab))
    return min(params.max_probability, max(p_absorb, p_share))


def build_pairs(counts: CooccurrenceCounts, params: ImpliedDropoutParams | None = None) -> list[ImpliedPair]:
    """Pairs under ``params`` (default: the counting params); fields in COUNT_FIELDS must match the counts."""
    params = params or counts.params
    if any(getattr(params, name) != getattr(counts.params, name) for name in COUNT_FIELDS):
        raise ValueError("build_pairs params differ from the counting params in a counted field")
    excluded = {_key(tag) for tag in params.exclude_tags}
    pairs: list[ImpliedPair] = []
    for anchor, co_counts in counts.pair_counts.items():
        n_a = counts.tag_counts[anchor]
        images = counts.image_counts[anchor]
        if images < params.min_support or anchor in excluded:
            continue
        anchor_rank = ANCHOR_RANK.get(counts.categories.get(anchor, "Unknown"), 0)
        if anchor_rank == 0:
            continue
        artist_unit = params.evidence_unit == "artist"
        groups = len(counts.anchor_groups.get(anchor, ())) if artist_unit else 0
        group_pairs = counts.group_pairs.get(anchor, {}) if artist_unit else {}
        for target, n_ab in co_counts.items():
            category = counts.categories.get(target, "Unknown")
            if (category not in params.target_categories or target in excluded
                    or target in PERSON_COUNT_TAGS):
                continue
            n_b = counts.tag_counts[target]
            target_rank = ANCHOR_RANK.get(category, 0)
            if target_rank > anchor_rank or (target_rank == anchor_rank and n_b <= n_a):
                continue
            conditional = n_ab / n_a
            lift = conditional / (n_b / counts.total)
            if lift < params.min_lift:
                continue
            artist_conditional = group_pairs.get(target, 0.0) / groups if groups else 0.0
            lower = (_wilson_lower(artist_conditional, groups, params.confidence_z) if artist_unit
                     else _wilson_lower(conditional, images, params.confidence_z))
            probability = _pair_probability(params, n_a, n_ab, n_b, lower)
            if probability > 0:
                pairs.append(ImpliedPair(anchor, target, images, groups, n_a, n_ab, n_b, conditional,
                                         artist_conditional, lower, lift, n_ab / n_b, probability))
    pairs.sort(key=lambda pair: (pair.anchor, -pair.probability, pair.target))
    return pairs


class ImpliedDropoutTable:
    """anchor -> {target: drop probability}, keyed by normalized tag."""

    def __init__(self, entries: Mapping[str, Mapping[str, float]]):
        self.entries = {anchor: dict(targets) for anchor, targets in entries.items() if targets}

    @classmethod
    def from_pairs(cls, pairs: Iterable[ImpliedPair]) -> "ImpliedDropoutTable":
        entries: dict[str, dict[str, float]] = {}
        for pair in pairs:
            entries.setdefault(pair.anchor, {})[pair.target] = pair.probability
        return cls(entries)

    @classmethod
    def from_json(cls, data: Mapping) -> "ImpliedDropoutTable":
        if data.get("version") != TABLE_VERSION:
            raise ValueError(f"Unsupported implied dropout table version: {data.get('version')}")
        return cls(data["entries"])

    def to_json(self) -> dict:
        return {"version": TABLE_VERSION, "entries": self.entries}

    def digest(self) -> str:
        encoded = json.dumps(self.to_json(), sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()[:16]

    def target_probabilities(self, anchor_keys: Iterable[str]) -> dict[str, float]:
        """Per-target drop probability for a sample: max over the anchors it carries."""
        result: dict[str, float] = {}
        for anchor in anchor_keys:
            for target, probability in self.entries.get(anchor, {}).items():
                if probability > result.get(target, 0.0):
                    result[target] = probability
        return result


def params_digest(params: ImpliedDropoutParams) -> str:
    encoded = json.dumps(asdict(params), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


CACHE_NAME = "implied_tag_dropout.json"


class TrainingSamples:
    """``(tag_data, weight, dataset id)`` over training ``(item, dataset)`` pairs, re-iterable for counting.

    Weights are the expected concept multiplier exposures, computed on first iteration so a
    cached table skips the concept classification.
    """

    def __init__(self, pairs, concept_config=None):
        self.pairs = [(item, ds) for item, ds in pairs if not item.get("_concept_refresh_only")]
        self.tagged = [(item, ds) for item, ds in self.pairs
                       if item.get("is_tags_format", True) and item.get("tag_data")]
        self.concept = concept_config
        self._weights = None

    def __iter__(self):
        if self._weights is None:
            from core.training.concept_batch_order import expected_multiplicities
            self._weights = expected_multiplicities(self.pairs, self.concept) if self.concept else {}
        for item, ds in self.tagged:
            tag_data = item["tag_data"]
            yield (json.loads(tag_data) if isinstance(tag_data, str) else tag_data,
                   self._weights.get(id(item), 1.0), ds.unique_id)


def run_settings(train_config: Mapping | None) -> tuple[ImpliedDropoutParams, str] | None:
    config = (train_config or {}).get("implied_tag_dropout") or {}
    if not config.get("enabled"):
        return None
    protection = config.get("anchor_protection", _D["anchor_protection"])
    if protection not in ANCHOR_PROTECTION_MODES:
        raise ValueError(f"Invalid implied dropout anchor_protection: {protection}")
    return ImpliedDropoutParams.from_dict(config), protection


def load_or_build(output_dir, params: ImpliedDropoutParams, input_fingerprint: str,
                  samples: Iterable[tuple[Sequence[Mapping], float]]) -> tuple[ImpliedDropoutTable, dict, bool]:
    """Reuse the run's table while params and training inputs are unchanged, so restarts keep captions."""
    path = Path(output_dir) / CACHE_NAME
    key = {"version": TABLE_VERSION, "params": params_digest(params), "input": input_fingerprint}
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cached = None
    if isinstance(cached, dict) and cached.get("key") == key:
        return ImpliedDropoutTable.from_json(cached["table"]), cached["summary"], True
    counts = CooccurrenceCounts(params).count(samples)
    pairs = build_pairs(counts)
    table = ImpliedDropoutTable.from_pairs(pairs)
    summary = {"samples": counts.total, "anchors": len(table.entries), "pairs": len(pairs),
               "general_anchors": len(counts.general_anchors)}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"key": key, "summary": summary, "table": table.to_json()},
                              ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return table, summary, False


ANCHOR_PROTECTION_MODES = ("off", "protect", "cascade")
_REGISTRY: dict[str, ImpliedDropoutTable] = {}
_ACTIVE: dict | None = None


def activate(table: ImpliedDropoutTable, anchor_protection: str = "off") -> dict:
    """Register ``table`` for this process; caption configs attached afterwards carry its digest."""
    global _ACTIVE
    if anchor_protection not in ANCHOR_PROTECTION_MODES:
        raise ValueError(f"Invalid implied dropout anchor_protection: {anchor_protection}")
    digest = table.digest()
    _REGISTRY[digest] = table
    _ACTIVE = {"digest": digest, "anchor_protection": anchor_protection}
    return dict(_ACTIVE)


def attach(caption_config: Mapping | None) -> dict:
    config = dict(caption_config or {})
    if _ACTIVE is not None and not config.get("implied_tag_dropout_opt_out"):
        config["implied_tag_dropout"] = dict(_ACTIVE)
    return config


class AppliedDropout:
    def __init__(self, entry: Mapping):
        table = _REGISTRY.get(entry.get("digest"))
        if table is None:
            raise RuntimeError(f"Implied dropout table {entry.get('digest')} is not registered in this process")
        self.table = table
        self.protection = entry.get("anchor_protection", "off")

    @classmethod
    def from_config(cls, caption_config: Mapping | None) -> "AppliedDropout | None":
        entry = (caption_config or {}).get("implied_tag_dropout")
        return cls(entry) if entry else None

    def protects(self, tag: str) -> bool:
        return self.protection == "protect" and _key(tag) in self.table.entries

    def apply(self, tags: list, tag_of, dropped: Iterable[str], rng) -> list:
        """Drop targets of the anchors present in ``tags``; ``dropped`` are tags removed earlier."""
        keys = [_key(tag_of(tag)) for tag in tags]
        probabilities = self.table.target_probabilities(key for key in keys if key in self.table.entries)
        cascaded: set[str] = set()
        if self.protection == "cascade":
            for tag in dropped:
                cascaded.update(self.table.entries.get(_key(tag), ()))
        kept = []
        for tag, key in zip(tags, keys):
            if key in cascaded:
                continue
            probability = probabilities.get(key, 0.0)
            if probability > 0 and rng.random() < probability:
                continue
            kept.append(tag)
        return kept


_PREVIEW_COUNTS: dict[str, tuple[CooccurrenceCounts, str]] = {}
_PREVIEW_LOCK = threading.Lock()
PREVIEW_SORTS = ("anchor", "probability", "share")


def preview_counts(db, dataset_ids: Sequence[int], params: ImpliedDropoutParams,
                   concept_batch_order: Mapping | None, *, recount: bool = False) -> tuple[CooccurrenceCounts, str, bool]:
    """Counts over the datasets' training snapshots, kept for the last key so filter changes skip the reload."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from core.datasets.training_snapshot import read_training_snapshot
    from core.training.concept_batch_order import ConceptOrderConfig
    from core.training.concept_matching import auxiliary_caption_types
    from database.models import Dataset

    concept = ConceptOrderConfig.parse(dict(concept_batch_order) if concept_batch_order else None)
    key = json.dumps([sorted(dataset_ids), [getattr(params, name) for name in COUNT_FIELDS],
                      concept.fingerprint() if concept else None])
    with _PREVIEW_LOCK:
        if not recount and key in _PREVIEW_COUNTS:
            return (*_PREVIEW_COUNTS[key], True)
        pairs = []
        for dataset_id in dataset_ids:
            dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
            if dataset is None:
                raise LookupError(f"Dataset {dataset_id} not found")
            caption_types = list((dataset.caption_processing or {}).get("caption_types") or []) or None
            items = read_training_snapshot(db, dataset_id, caption_types,
                                           list(auxiliary_caption_types(concept_batch_order)))
            source = SimpleNamespace(unique_id=dataset.unique_id)
            pairs.extend((item, source) for item in items)
        counts = CooccurrenceCounts(params).count(TrainingSamples(pairs, concept))
        _PREVIEW_COUNTS.clear()
        _PREVIEW_COUNTS[key] = (counts, datetime.now(timezone.utc).isoformat())
        return (*_PREVIEW_COUNTS[key], False)


def preview_rows(counts: CooccurrenceCounts, params: ImpliedDropoutParams, query: str = "",
                 sort: str = "anchor") -> tuple[list[dict], dict]:
    pairs = build_pairs(counts, params)
    summary = {"samples": counts.total, "anchors": len({pair.anchor for pair in pairs}), "pairs": len(pairs),
               "general_anchors": len(counts.general_anchors)}
    needle = _key(query) if query.strip() else ""
    if needle:
        pairs = [pair for pair in pairs if needle in pair.anchor or needle in pair.target]
    order = {"anchor": lambda pair: (-pair.anchor_count, pair.anchor, -pair.probability),
             "probability": lambda pair: (-pair.probability, -pair.anchor_count),
             "share": lambda pair: (-pair.share, -pair.anchor_count)}[sort]
    pairs.sort(key=order)
    rows = [{**asdict(pair), "anchor_category": counts.categories.get(pair.anchor, "Unknown"),
             "target_category": counts.categories.get(pair.target, "Unknown")} for pair in pairs]
    return rows, summary
