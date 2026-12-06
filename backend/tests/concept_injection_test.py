"""Concept injection: request queue, validation and matching."""

import json
import os
import sys

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.training import concept_injection_rpc as rpc
from core.training.concept_injection import InjectionMatch, preview_counts, run_refusal, validate_request
from database.models import Dataset, DatasetBase, DatasetCaption, DatasetItem


def _tags(*names):
    return json.dumps([{"tag": name, "category": "General"} for name in names])


@pytest.fixture
def history_db(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from database.models import TrainingConceptInjection
    engine = create_engine(f"sqlite:///{tmp_path / 'training_run.db'}")
    TrainingConceptInjection.__table__.create(bind=engine)
    factory = sessionmaker(bind=engine)

    @contextmanager
    def session(run_id):
        db = factory()
        try:
            yield db
        finally:
            db.close()
    monkeypatch.setattr(rpc, "_history_session", session)


def test_queue_claim_status_and_drop_on_spawn(tmp_path, history_db):
    first = rpc.queue_request(tmp_path, {"count": 4}, run_id=7)
    rpc.queue_request(tmp_path, {"count": 8}, run_id=8)
    assert [r["state"] for r in rpc.statuses(tmp_path, 7)] == ["queued"]

    claimed = rpc.claim_all(tmp_path, 7)
    assert [c["request_id"] for c in claimed] == [first["request_id"]]
    rpc.write_statuses(7, {first["request_id"]: {"state": "injected", "trained_samples": 3}})
    rpc.write_statuses(7, {first["request_id"]: {"state": "injected", "trained_samples": 5}})
    assert [r["trained_samples"] for r in rpc.statuses(tmp_path, 7)] == [5]
    assert rpc.drop_unfinished(tmp_path, 7) == 2
    assert [(r["request_id"], r["state"]) for r in rpc.statuses(tmp_path, 7)] == [(first["request_id"], "dropped")]
    assert rpc.statuses(tmp_path, 8) == []


def test_queue_refuses_beyond_the_pending_cap(tmp_path):
    for _ in range(rpc.MAX_PENDING_REQUESTS):
        rpc.queue_request(tmp_path, {}, run_id=1)
    with pytest.raises(rpc.InjectionQueueFullError):
        rpc.queue_request(tmp_path, {}, run_id=1)


def test_match_uses_priority_tag_rules_and_excludes():
    match = InjectionMatch.from_dict({"tags": ["sailor_moon"], "exclude_tags": ["monochrome"]})
    assert match.matches({"tag_data": _tags("sailor moon", "smile"), "is_tags_format": True})
    assert not match.matches({"tag_data": _tags("sailor moon", "monochrome"), "is_tags_format": True})
    assert not match.matches({"tag_data": _tags("smile"), "is_tags_format": True})
    caption = InjectionMatch.from_dict({"caption_contains": "Red Hat"})
    assert caption.matches({"raw_caption": "a girl in a red hat", "is_tags_format": False})


def test_validation_defaults_and_refusals():
    out = validate_request({"match": {"tags": ["a"]}})
    assert out["count"] == 64 and out["danbooru"] == "fill" and out["match"]["tags"] == ["a"]
    with pytest.raises(ValueError):
        validate_request({"match": {"caption_contains": "x"}})
    with pytest.raises(ValueError):
        validate_request({"match": {"tags": ["a"], "caption_contains": "x"}})
    ok = {"concept_batch_order": {"enabled": True}}
    assert run_refusal(ok) is None
    assert run_refusal({}) is not None
    assert run_refusal({**ok, "text_encoding_mode": "pre_encoded_cache"}) is not None
    assert run_refusal({**ok, "gradient_accumulation_steps": 2}) is not None


def test_preview_counts_items_per_dataset_with_the_trainer_rule(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'datasets.db'}")
    DatasetBase.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    dataset = Dataset(name="d", path="d")
    db.add(dataset)
    db.flush()
    for name, tags in (("a", ("sailor_moon", "smile")), ("b", ("sailor moon", "monochrome")), ("c", ("smile",))):
        item = DatasetItem(dataset_id=dataset.id, base_name=name, image_path=name)
        db.add(item)
        db.flush()
        db.add(DatasetCaption(item_id=item.id, caption_type="tags", content=", ".join(tags),
                              tag_data=_tags(*tags), is_tags_format=True))
    db.commit()

    match = InjectionMatch.from_dict({"tags": ["sailor moon"], "exclude_tags": ["monochrome"]})
    assert preview_counts(db, [dataset.id], match) == {"per_dataset": {dataset.id: 1}, "total": 1}
