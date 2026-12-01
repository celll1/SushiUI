"""Implied-tag dropout statistics: eligibility, ordering and probability formulas."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.training.implied_tag_dropout import (
    CooccurrenceCounts, ImpliedDropoutParams, ImpliedDropoutTable, build_pairs,
)


def _tags(*pairs):
    return [{"tag": tag, "category": category} for tag, category in pairs]


SAILOR = _tags(("sailor_moon", "Character"), ("bishoujo_senshi_sailor_moon", "Copyright"),
               ("1girl", "General"), ("white_leotard", "General"), ("circlet", "General"))
OTHER_LEOTARD = _tags(("other_girl", "Character"), ("other_series", "Copyright"),
                      ("1girl", "General"), ("white_leotard", "General"))
BACKGROUND = _tags(("1girl", "General"), ("smile", "General"))


def _samples():
    return [(SAILOR, 1.0)] * 20 + [(OTHER_LEOTARD, 1.0)] * 20 + [(BACKGROUND, 1.0)] * 160


def _pairs(**params):
    counts = CooccurrenceCounts(ImpliedDropoutParams.from_dict(params)).count(_samples())
    return {(pair.anchor, pair.target): pair for pair in build_pairs(counts)}


def test_character_implies_costume_and_copyright_but_not_common_tags():
    pairs = _pairs()

    assert ("sailor moon", "white leotard") in pairs
    assert ("sailor moon", "circlet") in pairs
    assert ("sailor moon", "bishoujo senshi sailor moon") in pairs
    assert ("sailor moon", "1girl") not in pairs
    assert ("bishoujo senshi sailor moon", "sailor moon") not in pairs
    assert pairs[("sailor moon", "circlet")].probability == pytest.approx(0.5)


def test_share_cap_targets_the_capped_share_after_dropout():
    pair = _pairs(share_cap=0.25, max_probability=1.0, min_conditional=0.99)[
        ("sailor moon", "white leotard")]

    kept = pair.pair_count * (1.0 - pair.probability)
    assert kept / (kept + pair.target_count - pair.pair_count) == pytest.approx(0.25)


def test_incremental_add_matches_batch_count_for_character_pairs():
    params = ImpliedDropoutParams()
    batch = CooccurrenceCounts(params).count(_samples())
    incremental = CooccurrenceCounts(params)
    for tag_data, weight in _samples():
        incremental.add(tag_data, weight)

    assert incremental.pair_counts == batch.pair_counts
    assert incremental.tag_counts == batch.tag_counts


def test_general_anchor_selected_by_share_window():
    counts = CooccurrenceCounts(ImpliedDropoutParams.from_dict(
        {"anchor_categories": ["Character", "Copyright", "General"],
         "general_anchor_max_share": 0.12})).count(_samples())

    assert counts.general_anchors == {"circlet"}


def test_table_takes_max_over_anchors_and_round_trips():
    table = ImpliedDropoutTable({"a": {"x": 0.2, "y": 0.5}, "b": {"x": 0.6}})

    assert table.target_probabilities(["a", "b"]) == {"x": 0.6, "y": 0.5}
    assert ImpliedDropoutTable.from_json(table.to_json()).digest() == table.digest()
