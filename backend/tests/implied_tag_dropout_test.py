"""Implied-tag dropout statistics: eligibility, ordering and probability formulas."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.training.caption_processor import process_caption, process_caption_with_tag_data
from core.training.implied_tag_dropout import (
    CooccurrenceCounts, ImpliedDropoutParams, ImpliedDropoutTable, attach, build_pairs,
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
    params = {"evidence_unit": "image", **params}
    counts = CooccurrenceCounts(ImpliedDropoutParams.from_dict(params)).count(_samples())
    return {(pair.anchor, pair.target): pair for pair in build_pairs(counts)}


def test_character_implies_costume_and_copyright_but_not_common_tags():
    pairs = _pairs()

    assert ("sailor moon", "white leotard") in pairs
    assert ("sailor moon", "circlet") in pairs
    assert ("sailor moon", "bishoujo senshi sailor moon") in pairs
    assert ("sailor moon", "1girl") not in pairs
    assert ("bishoujo senshi sailor moon", "sailor moon") not in pairs
    # Wilson lower bound over 20 images at z=1.96 is 0.839 -> 0.5 * (0.839 - 0.6) / 0.4.
    assert pairs[("sailor moon", "circlet")].conditional_lower == pytest.approx(0.8389, abs=1e-3)
    assert pairs[("sailor moon", "circlet")].probability == pytest.approx(0.2986, abs=1e-3)
    assert _pairs(confidence_z=0)[("sailor moon", "circlet")].probability == pytest.approx(0.5)


def test_share_cap_targets_the_capped_share_after_dropout():
    pair = _pairs(share_cap=0.25, max_probability=1.0, min_conditional=0.99, confidence_z=0)[
        ("sailor moon", "white leotard")]

    kept = pair.pair_count * (1.0 - pair.probability)
    assert kept / (kept + pair.target_count - pair.pair_count) == pytest.approx(0.25)


def test_artist_unit_keeps_one_artists_habit_but_implies_shared_traits():
    def sample(artist, *extra):
        return (_tags(("anchor_girl", "Character"), ("shared_trait", "General"), (artist, "Artist"),
                      *[(tag, "General") for tag in extra]), 1.0, "ds")
    data = ([sample("prolific", "habit")] * 18 + [sample(f"artist_{i}") for i in range(11)]
            + [(BACKGROUND, 1.0, "ds")] * 200)

    def targets(unit):
        params = ImpliedDropoutParams.from_dict({"evidence_unit": unit, "confidence_z": 0})
        return {pair.target: pair for pair in build_pairs(CooccurrenceCounts(params).count(data))
                if pair.anchor == "anchor girl"}

    image, artist = targets("image"), targets("artist")
    assert "habit" in image and "shared trait" in image
    assert "habit" not in artist and "shared trait" in artist
    assert artist["shared trait"].anchor_artists == 12
    assert artist["shared trait"].artist_conditional == pytest.approx(1.0)


def test_evidence_counts_images_not_multiplier_weight():
    few = [(SAILOR, 4.0)] * 5 + [(BACKGROUND, 1.0)] * 160
    counts = CooccurrenceCounts(ImpliedDropoutParams(evidence_unit="image")).count(few)

    assert counts.tag_counts["sailor moon"] == 20 and counts.image_counts["sailor moon"] == 5
    assert not [pair for pair in build_pairs(counts) if pair.anchor == "sailor moon"]


def test_quality_tag_stored_as_general_is_never_dropped():
    tagged = [(SAILOR + _tags(("normal_quality", "General")), 1.0)] * 20 + [(BACKGROUND, 1.0)] * 160
    counts = CooccurrenceCounts(ImpliedDropoutParams()).count(tagged)

    assert counts.categories["normal quality"] == "Quality"
    assert all(pair.target != "normal quality" for pair in build_pairs(counts))


def test_general_anchor_selected_by_share_window():
    counts = CooccurrenceCounts(ImpliedDropoutParams.from_dict(
        {"anchor_categories": ["Character", "Copyright", "General"], "evidence_unit": "image",
         "general_anchor_max_share": 0.12})).count(_samples())

    assert counts.general_anchors == {"circlet"}


def test_table_takes_max_over_anchors_and_round_trips():
    table = ImpliedDropoutTable({"a": {"x": 0.2, "y": 0.5}, "b": {"x": 0.6}})

    assert table.target_probabilities(["a", "b"]) == {"x": 0.6, "y": 0.5}
    assert ImpliedDropoutTable.from_json(table.to_json()).digest() == table.digest()


@pytest.fixture
def active(monkeypatch):
    from core.training import implied_tag_dropout

    monkeypatch.setattr(implied_tag_dropout, "_TABLES", None)
    monkeypatch.setattr(implied_tag_dropout, "_PROTECTION", None)

    def _activate(entries, protection="off"):
        return implied_tag_dropout.activate(ImpliedDropoutTable(entries), protection)
    return _activate


def _process(config, tag_data=SAILOR, epoch=0):
    fast = process_caption_with_tag_data(tag_data, epoch, "x.png", config)
    raw = ", ".join(entry["tag"] for entry in tag_data)
    legacy = process_caption(raw, epoch_num=epoch, item_path="x.png", normalize_tags=True,
                             tag_dropout_rate=config.get("tag_dropout_rate", 0.0),
                             tag_dropout_per_epoch=config.get("tag_dropout_per_epoch", False),
                             implied_tag_dropout=config.get("implied_tag_dropout"))
    return fast, legacy


def test_attached_table_drops_targets_on_both_paths(active):
    active({"sailor moon": {"white leotard": 1.0}})
    fast, legacy = _process(attach({"tag_dropout_per_epoch": True}))

    assert "white leotard" not in fast and "white leotard" not in legacy
    assert "sailor moon" in fast and "circlet" in fast


def test_opted_out_dataset_is_not_attached(active):
    active({"sailor moon": {"white leotard": 1.0}})

    assert "implied_tag_dropout" not in attach({"implied_tag_dropout_opt_out": True})


def test_protect_keeps_anchor_and_cascade_drops_its_targets(active):
    active({"sailor moon": {"white leotard": 0.0001}}, "protect")
    fast, legacy = _process(attach({"tag_dropout_rate": 1.0}))
    assert fast == "sailor moon" and legacy == "sailor moon"

    active({"sailor moon": {"white leotard": 0.0001}}, "cascade")
    tag_data = SAILOR[:1] + SAILOR[3:4]
    config = attach({"tag_dropout_rate": 0.5, "tag_dropout_per_epoch": True,
                     "tag_dropout_category_rates": {"General": 0.0}})
    epochs = [process_caption_with_tag_data(tag_data, epoch, "x.png", config) for epoch in range(32)]
    assert "" in epochs
    assert all(caption in ("", "sailor moon, white leotard") for caption in epochs)


def test_unregistered_digest_fails_loudly():
    with pytest.raises(RuntimeError):
        process_caption_with_tag_data(SAILOR, 0, "x.png", {"implied_tag_dropout": {"digest": "missing"}})


def test_preview_rows_filter_sort_and_reject_counting_field_changes():
    from core.training.implied_tag_dropout import preview_rows

    params = ImpliedDropoutParams(evidence_unit="image")
    counts = CooccurrenceCounts(params).count(_samples())
    rows, summary = preview_rows(counts, params, "leotard", "probability")

    assert rows and all("leotard" in row["anchor"] or "leotard" in row["target"] for row in rows)
    assert [row["probability"] for row in rows] == sorted((row["probability"] for row in rows), reverse=True)
    sailor = next(row for row in rows if row["anchor"] == "sailor moon")
    assert sailor["anchor_category"] == "Character" and sailor["target_category"] == "General"
    assert summary["pairs"] > len(rows)
    with pytest.raises(ValueError):
        preview_rows(counts, ImpliedDropoutParams.from_dict({"min_support": 5, "evidence_unit": "image"}))


def _positional(journal_entries):
    from core.training.implied_tag_dropout import BaseSummary, PositionalTables

    params = ImpliedDropoutParams(evidence_unit="artist")
    base = [(OTHER_LEOTARD + _tags((f"artist_{i}", "Artist")), 1.0, "ds") for i in range(20)]
    base += [(_tags(("rare_girl", "Character"), ("1girl", "General"), ("rare_hat", "General"),
                    (f"artist_{i}", "Artist")), 1.0, "ds") for i in range(3)]
    base += [(BACKGROUND, 1.0, "ds")] * 200
    summary = BaseSummary.from_counts(CooccurrenceCounts(params, detail_below=10).count(base))
    return PositionalTables(summary, lambda start: journal_entries[start:], source_id="supp")


RARE_POSTS = [(_tags(("rare_girl", "Character"), ("rare_hat", "General"), ("1girl", "General"),
                     (f"supp_artist_{i}", "Artist")), 1.0) for i in range(30)]


def test_journal_entries_grow_rare_anchor_tables_and_leave_big_anchors():
    tables = _positional(RARE_POSTS)
    t0, digest0 = tables.table(0)

    assert digest0 == tables.base.table.digest()
    assert "rare girl" not in t0.entries
    t30, _ = tables.table(30)
    assert t30.entries["rare girl"]["rare hat"] > 0
    assert t30.entries["other girl"] == t0.entries["other girl"]


def test_positional_tables_do_not_depend_on_build_order():
    walked = _positional(RARE_POSTS)
    walked.table(25)
    walked.table(5)
    fresh = _positional(RARE_POSTS)

    assert walked.table(12)[1] == fresh.table(12)[1]
    assert walked.table(5)[1] == fresh.table(5)[1]


def test_attach_position_moves_items_to_the_journal_table(active, monkeypatch):
    from core.training import implied_tag_dropout

    implied_tag_dropout.activate(_positional(RARE_POSTS), "off")
    config = attach({})
    items = [{"_caption_processing_config": config}, {"_caption_processing_config": config}]

    changed = implied_tag_dropout.attach_position(items, 30)
    entry = items[0]["_caption_processing_config"]["implied_tag_dropout"]
    assert changed == items and items[0]["_caption_processing_config"] is items[1]["_caption_processing_config"]
    assert entry["position"] == 30 and entry["digest"] == implied_tag_dropout._TABLES.table(30)[1]
    assert implied_tag_dropout.AppliedDropout(entry).table.entries["rare girl"]
    with pytest.raises(RuntimeError):
        implied_tag_dropout.AppliedDropout({**entry, "digest": "stale"})
