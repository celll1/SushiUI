"""Category placement must not depend on the caption's storage format."""

from collections import Counter
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.training.caption_processor import process_caption, process_caption_with_tag_data
from core.training.sample_occurrence import make_occurrence
from core.training import tag_group_utils


TAG_DATA = [
    {"tag": "general", "category": "Rating"},
    {"tag": "normal quality", "category": "Quality"},
    {"tag": "5girls", "category": "General"},
    {"tag": "multiple girls", "category": "General"},
    {"tag": "brown hair", "category": "General"},
    {"tag": "smile", "category": "General"},
    {"tag": "series alpha", "category": "Copyright"},
    {"tag": "character alpha", "category": "Character"},
    {"tag": "character beta", "category": "Character"},
    {"tag": "series beta", "category": "Copyright"},
    {"tag": "character gamma", "category": "Character"},
    {"tag": "character delta", "category": "Character"},
    {"tag": "character epsilon", "category": "Character"},
    {"tag": "artist example", "category": "Artist"},
    {"tag": "highres", "category": "Meta"},
    {"tag": "unlisted tag", "category": ""},
]
RAW_CAPTION = ", ".join(item["tag"] for item in TAG_DATA)
CONFIG = {
    "normalize_tags": False,
    "category_order": ["Rating", "Quality", "Character", "Copyright", "General", "Artist", "Meta", "Model"],
    "shuffle_tokens": True,
    "shuffle_per_epoch": True,
    "shuffle_keep_first_n": 3,
    "shuffle_tag_groups": ["General", "Copyright", "Character", "Artist", "Meta"],
    "exclude_person_count_from_shuffle": True,
}


@pytest.fixture
def manager(monkeypatch):
    categories = {item["tag"]: item["category"] for item in TAG_DATA}
    manager = tag_group_utils.TagGroupManager.__new__(tag_group_utils.TagGroupManager)
    manager.get_tag_group = lambda tag: categories.get(tag_group_utils.normalize_tag_for_matching(tag))
    monkeypatch.setattr(tag_group_utils, "get_tag_group_manager", lambda *a, **kw: manager)
    return manager


def process(path, config, epoch=3):
    if path == "raw":
        return process_caption(RAW_CAPTION, epoch, "image001.jpg", **config)
    return process_caption_with_tag_data(TAG_DATA, epoch, "image001.jpg", config)


@pytest.mark.parametrize("path", ["raw", "categorized"])
def test_step_126600_characters_stay_before_copyright_and_general(manager, path):
    result = process(path, CONFIG).split(", ")
    assert result[:3] == ["general", "normal quality", "character alpha"]
    ordered = [CONFIG["category_order"].index(manager.get_tag_group(tag))
               for tag in result if manager.get_tag_group(tag)]
    assert ordered == sorted(ordered)
    assert Counter(result) == Counter(item["tag"] for item in TAG_DATA)
    assert set(result[3:7]) == {"character beta", "character gamma", "character delta", "character epsilon"}
    general_start = next(i for i, tag in enumerate(result) if manager.get_tag_group(tag) == "General")
    assert set(result[general_start:general_start + 2]) == {"5girls", "multiple girls"}


def test_raw_and_categorized_shuffles_match_across_epochs(manager):
    state = random.getstate()
    results = []
    for epoch in range(12):
        raw = process("raw", CONFIG, epoch)
        assert raw == process("categorized", CONFIG, epoch)
        assert raw == process("raw", CONFIG, epoch)
        results.append(raw)
    assert len(set(results)) > 1
    assert random.getstate() == state


@pytest.mark.parametrize("path", ["raw", "categorized"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_partial_category_order_preserves_unlisted_tags(manager, path, shuffle):
    config = {**CONFIG, "category_order": ["Rating", "Character"], "shuffle_tokens": shuffle}
    result = process(path, config).split(", ")
    assert Counter(result) == Counter(item["tag"] for item in TAG_DATA)
    assert result[0] == "general"
    assert all(manager.get_tag_group(tag) == "Character" for tag in result[1:6])


@pytest.mark.parametrize("path", ["raw", "categorized"])
def test_unselected_category_keeps_its_configured_position(manager, path):
    config = {**CONFIG, "shuffle_keep_first_n": 0, "shuffle_tag_groups": ["General", "Character"]}
    result = process(path, config).split(", ")
    assert result[:2] == ["general", "normal quality"]
    assert result[7:9] == ["series alpha", "series beta"]
    assert result[-3:] == ["artist example", "highres", "unlisted tag"]


@pytest.mark.parametrize("path", ["raw", "categorized"])
def test_mixed_groups_keep_excluded_person_counts(manager, path):
    result = process(path, {**CONFIG, "shuffle_groups_together": True}).split(", ")
    assert Counter(result) == Counter(item["tag"] for item in TAG_DATA)
    assert result[:3] == ["general", "normal quality", "character alpha"]
    assert set(result[3:5]) == {"5girls", "multiple girls"}


def test_without_category_order_uses_selected_group_order(manager):
    config = {**CONFIG, "category_order": None}
    raw = process("raw", config)
    assert raw == process("categorized", config)
    assert raw.split(", ")[:3] == ["general", "normal quality", "5girls"]


@pytest.mark.parametrize("categorized", [False, True])
def test_occurrence_caption_uses_the_same_category_order(manager, categorized):
    dataset = SimpleNamespace(unique_id="artist", caption_config=CONFIG)
    item = {"image_path": "image001.jpg", "raw_caption": RAW_CAPTION,
            "is_tags_format": True, "tag_data": TAG_DATA if categorized else None}
    occurrence, _ = make_occurrence((item, dataset), epoch=3, seed=14, segment=0, index=7, kind="focus")
    first = occurrence["caption"]
    assert first == occurrence["caption"]
    result = first.split(", ")
    assert result[:3] == ["general", "normal quality", "character alpha"]
    assert all(manager.get_tag_group(tag) == "Character" for tag in result[3:7])
    assert "caption" not in item


def test_cached_dataset_reload_matches_raw_and_categorized_captions(manager):
    from core.training.train_runner import _process_cached_items

    items = [{"image_path": "image001.jpg", "raw_caption": RAW_CAPTION,
              "is_tags_format": True, "tag_data": tags}
             for tags in (None, json.dumps(TAG_DATA))]
    results = _process_cached_items(items, 3, CONFIG)
    assert results[0]["caption"] == results[1]["caption"] == process("raw", CONFIG)
    assert all(item["raw_caption"] == RAW_CAPTION for item in results)


@pytest.mark.parametrize("path", ["raw", "categorized"])
def test_dropout_preserves_protected_prefix_and_character_category(manager, path):
    config = {**CONFIG, "tag_dropout_rate": 1.0, "tag_dropout_keep_first_n": 3,
              "tag_dropout_category_rates": {"Character": 0.0}, "tag_dropout_exclude_person_count": True}
    result = process(path, config).split(", ")
    assert result[:3] == ["general", "normal quality", "character alpha"]
    assert all(item["tag"] in result for item in TAG_DATA if item["category"] == "Character")
    assert set(result[-2:]) == {"5girls", "multiple girls"}
