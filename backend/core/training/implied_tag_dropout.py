"""Run-wide tag co-occurrence statistics and the implied-tag dropout table.

See docs/plans/IMPLIED_TAG_DROPOUT_DESIGN_2026-12.md.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from typing import Iterable, Mapping, Sequence

from core.training.tag_group_utils import PERSON_COUNT_TAGS, normalize_tag_for_matching

ANCHOR_RANK = {"Character": 3, "Copyright": 2, "General": 1}
TABLE_VERSION = 1


@dataclass(frozen=True)
class ImpliedDropoutParams:
    min_conditional: float = 0.6
    min_lift: float = 3.0
    strength: float = 0.5
    max_probability: float = 0.8
    share_cap: float = 0.0
    min_support: int = 10
    anchor_categories: tuple[str, ...] = ("Character", "Copyright")
    # General anchors are tags in at most this fraction of the weighted samples; 0 disables them.
    general_anchor_max_share: float = 0.0
    target_categories: tuple[str, ...] = ("Copyright", "General")
    exclude_tags: tuple[str, ...] = ()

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
        if not 0.0 <= params.max_probability <= 1.0 or not 0.0 <= params.strength <= 1.0:
            raise ValueError("implied dropout strength and max_probability must be in [0, 1]")
        return params

    def anchor_rank(self, category: str) -> int:
        return ANCHOR_RANK.get(category, 0) if category in self.anchor_categories else 0


@lru_cache(maxsize=None)
def _key(tag: str) -> str:
    return normalize_tag_for_matching(tag)


def _accumulate(counter: Counter, keys: Iterable[str], weight: float) -> None:
    if weight == 1:
        counter.update(keys)
    else:
        for key in keys:
            counter[key] += weight


class CooccurrenceCounts:
    """Weighted tag counts plus anchor x co-tag counts.

    Character/Copyright pairs are counted for every sample. General anchors need the
    global counts first, so ``count`` runs two passes; ``add`` (incremental) counts
    pairs only for anchors already known.
    """

    def __init__(self, params: ImpliedDropoutParams):
        self.params = params
        self.total = 0.0
        self.tag_counts: Counter = Counter()
        self.categories: dict[str, str] = {}
        self.pair_counts: dict[str, Counter] = {}
        self.general_anchors: frozenset[str] = frozenset()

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
        for key, category in keys.items():
            if self.categories.get(key, "Unknown") == "Unknown":
                self.categories[key] = category

    def _is_anchor(self, key: str, category: str) -> bool:
        rank = self.params.anchor_rank(category)
        if rank == 1:
            return key in self.general_anchors
        return rank > 1

    def _add_pairs(self, keys: Mapping[str, str], weight: float) -> None:
        anchors = [key for key, category in keys.items() if self._is_anchor(key, category)]
        for anchor in anchors:
            _accumulate(self.pair_counts.setdefault(anchor, Counter()),
                        (key for key in keys if key != anchor), weight)

    def _select_general_anchors(self) -> None:
        limit = self.params.general_anchor_max_share * self.total
        if "General" not in self.params.anchor_categories or limit <= 0:
            self.general_anchors = frozenset()
            return
        self.general_anchors = frozenset(
            key for key, count in self.tag_counts.items()
            if self.categories.get(key) == "General"
            and self.params.min_support <= count <= limit
            and key not in PERSON_COUNT_TAGS
        )

    def count(self, samples: Iterable[tuple[Sequence[Mapping], float]]) -> "CooccurrenceCounts":
        """Two-pass count over ``(tag_data, weight)``; ``samples`` must be re-iterable."""
        for tag_data, weight in samples:
            self._add_singles(self._sample_keys(tag_data), weight)
        self._select_general_anchors()
        for tag_data, weight in samples:
            self._add_pairs(self._sample_keys(tag_data), weight)
        return self

    def add(self, tag_data: Sequence[Mapping], weight: float = 1.0) -> None:
        keys = self._sample_keys(tag_data)
        self._add_singles(keys, weight)
        self._add_pairs(keys, weight)


@dataclass(frozen=True)
class ImpliedPair:
    anchor: str
    target: str
    anchor_count: float
    pair_count: float
    target_count: float
    conditional: float
    lift: float
    share: float
    probability: float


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


def build_pairs(counts: CooccurrenceCounts) -> list[ImpliedPair]:
    params = counts.params
    excluded = {_key(tag) for tag in params.exclude_tags}
    pairs: list[ImpliedPair] = []
    for anchor, co_counts in counts.pair_counts.items():
        n_a = counts.tag_counts[anchor]
        if n_a < params.min_support or anchor in excluded:
            continue
        anchor_rank = ANCHOR_RANK.get(counts.categories.get(anchor, "Unknown"), 0)
        if anchor_rank == 0:
            continue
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
            probability = _pair_probability(params, n_a, n_ab, n_b, conditional)
            if probability > 0:
                pairs.append(ImpliedPair(anchor, target, n_a, n_ab, n_b, conditional, lift,
                                         n_ab / n_b, probability))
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
