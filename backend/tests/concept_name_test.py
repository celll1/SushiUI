"""Concept keys use the escaped caption tag form; earlier unescaped records merge into it."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.training import concept_supplement
from core.training.concept_batch_order import ConceptOrderConfig, build_concept_batch_plan
from core.training.concept_exposure import ConceptExposure, TIMESTEP_BIN_EDGES, canonical_concept_history
from core.training.concept_matching import caption_text, concept_name

BS = chr(92)
HARUNA = f"haruna {BS}(kancolle{BS})"


def test_every_spelling_maps_to_the_escaped_key():
    for spelling in ("haruna_(kancolle)", "haruna (kancolle)", f"Haruna {BS}(kancolle{BS})",
                     f"haruna_{BS}(kancolle{BS})", "ｈａｒｕｎａ（ｋａｎｃｏｌｌｅ）"):
        assert concept_name(spelling) == HARUNA
    assert caption_text(HARUNA) == "haruna (kancolle)"
    assert concept_supplement.DanbooruSource.query(HARUNA) == "haruna_(kancolle)"


def test_planner_groups_escaped_and_unescaped_tags_together():
    dataset = SimpleNamespace(unique_id="d")
    tags = ["haruna_(kancolle)", f"haruna {BS}(kancolle{BS})"]
    items = [({"image_path": f"{i}.png", "is_tags_format": True, "width": 512, "height": 512,
               "tag_data": [{"tag": tags[i % 2], "category": "Character"}]}, dataset) for i in range(8)]
    plan = build_concept_batch_plan(items, 4, ConceptOrderConfig.parse({"enabled": True, "min_items_per_concept": 1}), 0, 3)
    assert set(plan.labels) == {HARUNA} and plan.focus_items == 8


def test_natural_language_captions_match_the_escaped_concept():
    dataset = SimpleNamespace(unique_id="d")
    items = [({"image_path": "tag.png", "is_tags_format": True, "width": 512, "height": 512,
               "tag_data": [{"tag": "haruna_(kancolle)", "category": "Character"}]}, dataset),
             ({"image_path": "nl.png", "is_tags_format": False, "width": 512, "height": 512,
               "raw_caption": "Haruna (Kancolle) waves at the sea"}, dataset)]
    config = ConceptOrderConfig.parse({"enabled": True, "min_items_per_concept": 1, "match_natural_language": True,
                                     "caption_auto_discover": True})
    build_concept_batch_plan(items, 2, config, 0, 3)
    assert [item["_concept_exposure_groups"] for item, _ in items] == [(HARUNA,), (HARUNA,)]


def test_journal_reads_earlier_unescaped_names(tmp_path):
    root = concept_supplement.store_dir(tmp_path)
    root.mkdir(parents=True, exist_ok=True)
    (root / "journal.json").write_text(json.dumps({"format": concept_supplement.FORMAT, "concepts": {
        "haruna (kancolle)": {"state": "collecting", "updated_at": "2026-11-27T00:00:00"},
        HARUNA: {"state": "reached", "updated_at": "2026-11-28T00:00:00"}}}), encoding="utf-8")
    (root / "entries.jsonl").write_text(json.dumps({"id": 1, "concepts": ["haruna (kancolle)"]}) + "\n", encoding="utf-8")
    (root / "popularity.json").write_text(json.dumps({"tags": {"haruna (kancolle)": 10, HARUNA: 12}}), encoding="utf-8")
    journal = concept_supplement.load_journal(tmp_path)
    assert journal["concepts"] == {HARUNA: {"state": "reached", "updated_at": "2026-11-28T00:00:00"}}
    assert journal["entries"][0]["concepts"] == [HARUNA]
    assert journal["popularity"]["tags"] == {HARUNA: 12}


def test_exposure_history_merges_rows_and_loss_moments():
    size = len(TIMESTEP_BIN_EDGES) - 1
    bins = lambda value: [value] + [0] * (size - 1)
    saved = {"mode": "concept", "counts": {"haruna (kancolle)": 3, HARUNA: 2},
             "last_step": {"haruna (kancolle)": 10, HARUNA: 30},
             "names": {"haruna (kancolle)": "haruna (kancolle)", HARUNA: HARUNA},
             "timestep_counts": {"haruna (kancolle)": bins(3), HARUNA: bins(2)},
             "timestep_loss_sums": {"haruna (kancolle)": bins(3.0), HARUNA: bins(8.0)},
             "timestep_loss_counts": {"haruna (kancolle)": bins(3), HARUNA: bins(2)},
             "timestep_loss_variance_counts": {"haruna (kancolle)": bins(3), HARUNA: bins(2)},
             "timestep_loss_variance_means": {"haruna (kancolle)": bins(1.0), HARUNA: bins(4.0)},
             "timestep_loss_m2": {"haruna (kancolle)": bins(0.0), HARUNA: bins(2.0)}}
    merged = canonical_concept_history(saved)
    assert merged["counts"] == {HARUNA: 5} and merged["last_step"] == {HARUNA: 30}
    assert merged["names"] == {HARUNA: HARUNA}
    # Samples 1,1,1 and 3,5: mean 2.2, sum of squared deviations 12.8.
    assert merged["timestep_loss_variance_counts"][HARUNA][0] == 5
    assert abs(merged["timestep_loss_variance_means"][HARUNA][0] - 2.2) < 1e-9
    assert abs(merged["timestep_loss_m2"][HARUNA][0] - 12.8) < 1e-9
    exposure = ConceptExposure(tempfile.mkdtemp(), "concept", saved)
    assert dict(exposure.counts) == {HARUNA: 5}
