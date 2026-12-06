"""Generation prompts drawn from a run's datasets."""

import json
import random

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.datasets import prompt_completion
from database.models import Dataset, DatasetBase, DatasetCaption, DatasetItem

GROUPS = {"fixture character alpha": "Character", "fixture character beta": "Character", "fixture series": "Copyright"}


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(prompt_completion, "_category", lambda key: GROUPS.get(key, "General"))
    engine = create_engine(f"sqlite:///{tmp_path / 'datasets.db'}")
    DatasetBase.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def _dataset(db, items, caption_processing=None):
    stats = {}
    for tags in items:
        for tag in tags:
            stats.setdefault(tag, {"category": GROUPS.get(tag, "General"), "count": 0})["count"] += 1
    dataset = Dataset(name="d", path="d", total_items=len(items), tag_statistics=stats,
                      caption_processing=caption_processing or {"category_order": ["Character", "Copyright", "General"]})
    db.add(dataset)
    db.flush()
    for index, tags in enumerate(items):
        item = DatasetItem(dataset_id=dataset.id, base_name=str(index), image_path=f"i{index}.png")
        db.add(item)
        db.flush()
        db.add(DatasetCaption(item_id=item.id, caption_type="tags", content=", ".join(t.replace(" ", "_") for t in tags),
                              tag_data=json.dumps([{"tag": t.replace(" ", "_"), "category": GROUPS.get(t, "General")}
                                                   for t in tags]), is_tags_format=True))
    db.commit()
    return dataset


def test_typed_characters_are_required_and_typed_tokens_kept_verbatim(db):
    dataset = _dataset(db, [["fixture character alpha", "1girl", "smile"], ["fixture character beta", "1girl", "sword"],
                            ["1girl", "smile"]])
    for seed in range(5):
        out = prompt_completion.complete_prompt(db, [dataset.id], "(fixture character alpha:1.2), red ribbon",
                                                rng=random.Random(seed))
        assert out["prompt"].startswith("(fixture character alpha:1.2)")
        assert "red ribbon" in out["prompt"] and "smile" in out["prompt"]
        assert out["missing_tags"] == ["red ribbon"] and out["matched_tags"] == ["(fixture character alpha:1.2)"]


def test_a_missing_character_combination_relaxes_the_less_rare_one(db):
    dataset = _dataset(db, [["fixture character alpha", "1girl"], ["fixture character beta", "1girl"], ["fixture character beta", "solo"]])
    out = prompt_completion.complete_prompt(db, [dataset.id], "fixture character alpha, fixture character beta", rng=random.Random(0))
    assert out["relaxed_tags"] == ["fixture character beta"]
    assert "fixture character alpha" in out["prompt"] and "fixture character beta" in out["prompt"]


def test_typed_tags_survive_tag_dropout_and_the_caption_is_never_dropped(db):
    dataset = _dataset(db, [["fixture character alpha", "1girl", "smile", "sword"]],
                       {"tag_dropout_rate": 1.0, "caption_dropout_rate": 1.0})
    out = prompt_completion.complete_prompt(db, [dataset.id], "fixture character alpha, blue sky", rng=random.Random(1))
    assert sorted(t.strip() for t in out["prompt"].split(",")) == ["blue sky", "fixture character alpha"]


def test_an_empty_prompt_draws_any_item(db):
    dataset = _dataset(db, [["1girl", "smile"]])
    out = prompt_completion.complete_prompt(db, [dataset.id], "", rng=random.Random(2))
    assert set(t.strip() for t in out["prompt"].split(",")) == {"1girl", "smile"}
    assert out["missing_tags"] == [] and out["dataset_id"] == dataset.id
