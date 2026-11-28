"""Supplement captions follow their own caption processing; quality tags only when asked for."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.training import concept_supplement
from core.training.caption_processor import get_default_caption_processing_config


def train_config(**supplement):
    return {"concept_batch_order": {"enabled": True, "category": "character"},
            "concept_supplement": {"enabled": True, **supplement},
            "danbooru_quality_tag_enable": True}


def test_caption_processing_defaults_to_the_dataset_default_and_rejects_other_keys():
    cfg = concept_supplement.settings(train_config())
    assert concept_supplement.caption_config(cfg) == get_default_caption_processing_config()
    cfg = concept_supplement.settings(train_config(caption_processing={"shuffle_tokens": True, "keep_tokens": 3}))
    assert concept_supplement.caption_config(cfg) == {"shuffle_tokens": True, "keep_tokens": 3}
    with pytest.raises(ValueError):
        concept_supplement.settings(train_config(caption_processing={"caption_types": ["tags"]}))
    with pytest.raises(ValueError):
        concept_supplement.settings(train_config(quality_tag_mode="tagger"))


def test_quality_tags_follow_the_supplement_mode_not_the_augmentation_switch():
    from core.training.danbooru_image_augment import post_tag_data
    post = {"rating": "g", "score": 500, "tag_string_character": "haruna_(kancolle)"}
    off = concept_supplement._tag_options(concept_supplement.settings(train_config()), train_config())
    assert all(row["category"] != "Quality" for row in post_tag_data(post, **off)[0])
    on = concept_supplement._tag_options(
        concept_supplement.settings(train_config(quality_tag_mode="score", quality_tag_thresholds="100 best quality")),
        train_config())
    assert {"tag": "best quality", "category": "Quality"} in post_tag_data(post, **on)[0]
