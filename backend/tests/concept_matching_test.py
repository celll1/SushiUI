"""Literal names, mixed captions and explicit ambiguity without model loads."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.training.concept_batch_order import ConceptOrderConfig, build_concept_batch_plan
from core.training.concept_matching import CaptionMatcher


@pytest.mark.parametrize("caption, expected", [
    ("CALISTA_VORN standing", {"calista vorn"}),
    ("Ｃａｌｉｓｔａ　Ｖｏｒｎ standing", {"calista vorn"}),
    ("Calista–Vorn standing", {"calista vorn"}),
    ("Calista Vornru standing", set()),
    ("theCalista Vorn", set()),
    ("砂庭ルノが走る", {"calista vorn"}),
    ("の砂庭ルノを描く", {"calista vorn"}),
    ("偽砂庭ルノ", set()),
    ("砂庭ルノオ", set()),
    ("Vorn Calista", {"calista vorn"}),
    ("O’Neil standing", {"o'neil"}),
    ("砂庭未来", set()),
])
def test_script_aware_literal_boundaries(caption, expected):
    matcher = CaptionMatcher({"calista vorn": ["Vorn Calista", "砂庭ルノ"], "o'neil": []}, script_aware=True)
    assert matcher.match(caption) == expected


def test_ambiguity_is_refused_instead_of_assigning_one_character():
    with pytest.raises(ValueError, match="Ambiguous"):
        CaptionMatcher({"one": ["Calista-Vorn"], "two": ["CALISTA_VORN"]}, script_aware=True)


def test_auto_discovery_uses_selected_category_and_auxiliary_caption_without_rewriting():
    ds = SimpleNamespace(unique_id="synthetic")
    pairs = [
        (dict(image_path="tagged", width=512, height=512, raw_caption="calista_vorn", is_tags_format=True,
              tag_data=[dict(tag="calista_vorn", category="Character"), dict(tag="artist_name", category="Artist")]), ds),
        (dict(image_path="natural", width=512, height=512, raw_caption="Calista Vorn is standing", is_tags_format=False), ds),
        (dict(image_path="aux", width=512, height=512, raw_caption="landscape", is_tags_format=True,
              tag_data=[dict(tag="landscape", category="General")],
              _captions_by_type={"natural_language": dict(content="Calista–Vorn is standing")}), ds),
        (dict(image_path="artist", width=512, height=512, raw_caption="Artist Name is drawing", is_tags_format=False), ds),
    ]
    cfg = ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1, match_natural_language=True,
        caption_auto_discover=True, caption_match_mode="script_aware"))
    before = deepcopy(pairs)
    plan = build_concept_batch_plan(pairs, 1, cfg, 0, 1)
    assert (plan.focus_items, plan.background_items, plan.concept_count) == (3, 1, 1)
    assert [pair[0]["raw_caption"] for pair in pairs] == [pair[0]["raw_caption"] for pair in before]
    assert build_concept_batch_plan(deepcopy(before), 1, replace(cfg, category="artist"), 0, 1).focus_items == 2
    assert build_concept_batch_plan(deepcopy(before), 1, replace(cfg, min_items_per_concept=4), 0, 1).focus_items == 0


def test_include_can_define_natural_only_concepts_and_disable_retains_legacy_behavior():
    ds = SimpleNamespace(unique_id="natural-only")
    pairs = [(dict(image_path="one", raw_caption="砂庭ルノが走る", is_tags_format=False), ds)]
    cfg = ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1, match_natural_language=True,
        caption_auto_discover=True, caption_match_mode="script_aware", include=["砂庭ルノ"]))
    assert build_concept_batch_plan(deepcopy(pairs), 1, cfg, 0, 1).focus_items == 1
    assert build_concept_batch_plan(deepcopy(pairs), 1, replace(cfg, caption_auto_discover=False), 0, 1).focus_items == 0
    assert build_concept_batch_plan(deepcopy(pairs), 1, replace(cfg, match_natural_language=False), 0, 1).focus_items == 0


def test_explicit_aliases_do_not_infer_semantics_or_require_fuzzy_matching():
    matcher = CaptionMatcher({"calista vorn": []}, script_aware=True)
    assert matcher.match("the turquoise-haired singer") == set()
    assert matcher.match("Calista Vornu") == set()
    assert matcher.match("Vorn Calista") == set()


def test_natural_only_training_can_discover_names_from_auxiliary_categorized_tags():
    from core.training.concept_matching import auxiliary_caption_types
    recipe = dict(enabled=True, match_natural_language=True, caption_auto_discover=True,
                  caption_match_mode="script_aware", min_items_per_concept=1)
    assert auxiliary_caption_types(recipe) == ("natural_language", "tags")
    assert auxiliary_caption_types(dict(recipe, enabled=False)) == ()
    ds = SimpleNamespace(unique_id="natural")
    pairs = [(dict(image_path="one", raw_caption="Calista Vorn is standing", is_tags_format=False,
        _captions_by_type={"tags": dict(content="calista_vorn", is_tags_format=True,
            tag_data=[dict(tag="calista_vorn", category="Character")])}), ds)]
    result = build_concept_batch_plan(pairs, 1, ConceptOrderConfig.parse(recipe), 0, 1)
    assert result.focus_items == 1 and result.labels == ["calista vorn"]
