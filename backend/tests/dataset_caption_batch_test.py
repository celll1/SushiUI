"""Synthetic caption/sidecar transaction contracts; no image is decoded."""
import asyncio
import json
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

import api.batch_operations as batch
import core.datasets.captions as captions
from database.models import Dataset, DatasetBase, DatasetCaption, DatasetItem


@pytest.fixture
def env(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'synthetic.db'}")
    DatasetBase.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    monkeypatch.setattr(batch.taglist_cache, "initialize", lambda *_: None)
    monkeypatch.setattr(batch.taglist_cache, "get_categories_batch", lambda tags: {tag: "General" for tag in tags})
    monkeypatch.setattr(batch.taglist_cache, "get_category", lambda tag: "Character" if tag == "character" else "General")
    dataset = Dataset(name="synthetic", path=str(tmp_path), total_tags=0, tag_statistics={})
    db.add(dataset)
    db.commit()
    yield db, dataset, tmp_path
    db.close()
    engine.dispose()


def seed(env, count, *, json_sidecars=False, tags="old, stable"):
    db, dataset, root = env
    ids = []
    for index in range(count):
        media = root / f"item-{index}.webp"
        # Only sidecars exist; image loading would fail.
        item = DatasetItem(dataset_id=dataset.id, base_name=media.stem, image_path=str(media))
        db.add(item)
        db.flush()
        db.add(DatasetCaption(item_id=item.id, caption_type="tags", content=tags,
            source="fixture", source_field="nested.tags" if json_sidecars else None, is_tags_format=True))
        db.add(DatasetCaption(item_id=item.id, caption_type="description", content="Unchanged sentence."))
        ids.append(item.id)
        if json_sidecars:
            media.with_suffix(".json").write_text(json.dumps({"nested": {"tags": tags, "keep": 7}, "unknown": ["保留"]}), encoding="utf-8")
        else:
            media.with_suffix(".txt").write_text(tags, encoding="utf-8")
    dataset.total_tags = count
    dataset.tag_statistics = {tag.strip(): {"count": count, "category": "General"} for tag in tags.split(",")}
    db.commit()
    return ids


def run(env, ids, progress=None, cancel=lambda: False, **kwargs):
    db, dataset, _ = env
    return asyncio.run(batch.batch_replace_tag(
        batch.BatchReplaceTagRequest(item_ids=ids, from_tag=kwargs.get("from_tag", "old"), to_tag=kwargs.get("to_tag", "new")),
        db, progress or (lambda *_: None), dataset_id=dataset.id, should_cancel=cancel,
    ))


def contents(db):
    return [row.content for row in db.query(DatasetCaption).filter_by(caption_type="tags").order_by(DatasetCaption.item_id)]


def test_bounded_commits_statistics_and_unknown_json(env, monkeypatch):
    ids = seed(env, 65, json_sidecars=True)
    db, dataset, root = env
    committed = []
    event.listen(db, "after_commit", lambda *_: committed.append(True))
    copies = []
    original = captions.copy.deepcopy
    def copy(value):
        copies.append(len(value))
        return original(value)
    monkeypatch.setattr(captions.copy, "deepcopy", copy)
    progress = []
    result = run(env, ids, lambda current, total, message: progress.append((current, total, message)))
    assert result.updated_count == result.processed_count == 65
    assert result.failed_count == result.skipped_count == 0
    assert len(committed) == len(copies) == 3
    assert contents(db) == ["new, stable"] * 65
    assert dataset.revision == 65 and dataset.total_tags == 65
    assert dataset.tag_statistics == {"new": {"count": 65, "category": "General"}, "stable": {"count": 65, "category": "General"}}
    assert set(current for current, _, _ in progress) == {0, 32, 64, 65}
    for index in range(65):
        data = json.loads((root / f"item-{index}.json").read_text(encoding="utf-8"))
        assert data == {"nested": {"tags": "new, stable", "keep": 7}, "unknown": ["保留"]}
    assert all(row.content == "Unchanged sentence." for row in db.query(DatasetCaption).filter_by(caption_type="description"))


def test_cancel_commits_only_staged_prefix_and_keeps_progress(env):
    ids = seed(env, 20)
    checks = 0
    def cancel():
        nonlocal checks
        checks += 1
        return checks > 5
    progress = []
    result = run(env, ids, lambda *args: progress.append(args), cancel)
    assert result.status == "cancelled" and result.processed_count == result.updated_count == 5
    assert contents(env[0]) == ["new, stable"] * 5 + ["old, stable"] * 15
    assert progress[-1][0:2] == (5, 20)
    assert env[1].revision == 5


def test_event_loop_can_cancel_after_first_committed_chunk(env):
    ids = seed(env, 65)
    stopped = False
    async def scenario():
        def progress(current, *_):
            if current == 32:
                asyncio.get_running_loop().call_soon(stop)
        def stop():
            nonlocal stopped
            stopped = True
        return await batch.batch_replace_tag(batch.BatchReplaceTagRequest(item_ids=ids, from_tag="old", to_tag="new"),
            env[0], progress, dataset_id=env[1].id, should_cancel=lambda: stopped)
    result = asyncio.run(scenario())
    assert result.status == "cancelled" and result.updated_count == result.processed_count == 32
    assert contents(env[0]) == ["new, stable"] * 32 + ["old, stable"] * 33


def test_sidecar_failure_rolls_back_current_group_only_then_continues(env, monkeypatch):
    ids = seed(env, 40)
    original = captions.write_indexed_caption
    def write(media, *args, **kwargs):
        if Path(media).stem == "item-34":
            raise OSError("synthetic disk full")
        return original(media, *args, **kwargs)
    monkeypatch.setattr(captions, "write_indexed_caption", write)
    result = run(env, ids)
    assert (result.updated_count, result.failed_count, result.processed_count) == (37, 3, 40)
    assert contents(env[0]) == ["new, stable"] * 32 + ["old, stable"] * 3 + ["new, stable"] * 5
    assert env[1].revision == 37
    for index in range(32, 35):
        assert (env[2] / f"item-{index}.txt").read_text(encoding="utf-8") == "old, stable"


def test_commit_failure_preserves_prior_group_and_retry_is_explicit(env, monkeypatch):
    ids = seed(env, 70)
    db, dataset, root = env
    original = db.commit
    commits = 0
    def commit():
        nonlocal commits
        commits += 1
        if commits == 2:
            raise RuntimeError("synthetic commit failure")
        original()
    monkeypatch.setattr(db, "commit", commit)
    result = run(env, ids)
    assert commits == 3
    assert (result.updated_count, result.failed_count, result.processed_count) == (38, 32, 70)
    assert dataset.revision == 38
    assert contents(db) == ["new, stable"] * 32 + ["old, stable"] * 32 + ["new, stable"] * 6
    for index in range(32, 64):
        assert (root / f"item-{index}.txt").read_text(encoding="utf-8") == "old, stable"
    retry = run(env, ids)
    assert retry.updated_count == 32 and retry.skipped_count == 38 and retry.failed_count == 0
    assert dataset.revision == 70 and contents(db) == ["new, stable"] * 70


def test_skips_are_not_reported_as_failed_on_group_rollback(env, monkeypatch):
    ids = seed(env, 3)
    db = env[0]
    db.query(DatasetCaption).filter_by(item_id=ids[1], caption_type="tags").one().content = "unmatched"
    db.commit()
    original = captions.write_indexed_caption
    def write(media, *args, **kwargs):
        if Path(media).stem == "item-2":
            raise OSError("write failed")
        return original(media, *args, **kwargs)
    monkeypatch.setattr(captions, "write_indexed_caption", write)
    result = run(env, ids)
    assert (result.updated_count, result.failed_count, result.skipped_count, result.processed_count) == (0, 2, 1, 3)
    assert contents(db) == ["old, stable", "unmatched", "old, stable"]


def test_restore_failure_attempts_all_snapshots_and_aborts(env, monkeypatch):
    ids = seed(env, 3)
    seen = []
    def restore(snapshot):
        seen.append(snapshot.files[0][0].name)
        raise OSError("cannot restore")
    monkeypatch.setattr(captions, "restore_sidecars", restore)
    monkeypatch.setattr(env[0], "commit", lambda: (_ for _ in ()).throw(RuntimeError("commit failed")))
    with pytest.raises(captions.CaptionRollbackError, match="restoration failed"):
        run(env, ids)
    assert seen == ["item-2.txt", "item-1.txt", "item-0.txt"]
    assert contents(env[0]) == ["old, stable"] * 3


def test_context_exit_rolls_back_without_implicit_commit(env):
    ids = seed(env, 2)
    with captions.CaptionWriteTransaction(env[0]) as transaction:
        transaction.update(item_id=ids[0], dataset_id=env[1].id, caption_type="tags", content="new", persist_sidecar=True)
    assert contents(env[0]) == ["old, stable"] * 2
    assert (env[2] / "item-0.txt").read_text(encoding="utf-8") == "old, stable"
    assert env[0].autoflush


def test_duplicate_new_caption_uses_pending_row_and_first_snapshot(env):
    db, dataset, root = env
    item = DatasetItem(dataset_id=dataset.id, base_name="new", image_path=str(root / "new.webp"))
    db.add(item)
    db.commit()
    with captions.CaptionWriteTransaction(db) as transaction:
        a = transaction.update(item_id=item.id, dataset_id=dataset.id, caption_type="tags", content="first", persist_sidecar=True)
        b = transaction.update(item_id=item.id, dataset_id=dataset.id, caption_type="tags", content="second", persist_sidecar=True)
        assert a.caption is b.caption and len(transaction._snapshots) == 1
        transaction.commit()
    assert contents(db) == ["second"]
    assert dataset.total_tags == 1 and dataset.revision == 2
    assert dataset.tag_statistics == {"second": {"count": 1, "category": "Unknown"}}


def test_reorder_shares_writer_and_preserves_tag_set(env):
    ids = seed(env, 4, tags="stable, character")
    db, dataset, _ = env
    original_stats = dict(dataset.tag_statistics)
    result = asyncio.run(batch.batch_reorder_tags(batch.BatchReorderTagsRequest(item_ids=ids, category_order=["Character", "General"]),
        db, lambda *_: None, dataset_id=dataset.id, should_cancel=lambda: False))
    assert result.updated_count == 4 and contents(db) == ["character, stable"] * 4
    assert dataset.tag_statistics == original_stats and dataset.revision == 4


@pytest.mark.parametrize("empty,cancel", [(True, False), (False, True)])
def test_empty_or_early_cancel_does_not_commit(env, empty, cancel):
    ids = seed(env, 2)
    commits = []
    event.listen(env[0], "after_commit", lambda *_: commits.append(True))
    result = run(env, [] if empty else ids, cancel=lambda: cancel)
    assert not commits and result.processed_count == 0
    assert result.updated_count == result.failed_count == 0

def test_prechange_full_scalar_and_sidecar_golden(env):
    db, dataset, root = env
    ids = []
    statistics = {f"unused-{index}": {"count": 1, "category": "Unknown", "extra": "retained"} for index in range(2)}
    texts = ["old name, stable", "OLD_name, stable", "unmatched, stable", "old name, old name, stable"]
    for index, text in enumerate(texts):
        item = DatasetItem(dataset_id=dataset.id, base_name=f"item-{index}", image_path=str(root / f"item-{index}.webp"))
        db.add(item)
        db.flush()
        ids.append(item.id)
        db.add(DatasetCaption(item_id=item.id, caption_type="tags", content=text, source="fixture",
            source_field="nested.tags" if index % 2 else None, is_tags_format=True))
        db.add(DatasetCaption(item_id=item.id, caption_type="description", content="Keep this sentence.", source="fixture"))
        for tag in {value.strip() for value in text.split(",")}:
            statistics.setdefault(tag, {"count": 0, "category": "General"})["count"] += 1
        if index % 2:
            (root / f"item-{index}.json").write_text(json.dumps({"nested": {"tags": text, "keep": 7}, "unknown": ["保留"]}), encoding="utf-8")
        else:
            (root / f"item-{index}.txt").write_text(text, encoding="utf-8")
    dataset.total_tags = 4
    dataset.tag_statistics = statistics
    db.commit()
    result = run(env, ids, from_tag="old name")
    keys = ["item_id", "caption_type", "content", "tag_data", "source", "source_field", "is_tags_format", "field_category"]
    actual = dict(
        rows=[{key: getattr(row, key) for key in keys} for row in db.query(DatasetCaption).order_by(DatasetCaption.id)],
        statistics=dataset.tag_statistics, total_tags=dataset.total_tags, revision=dataset.revision,
        sidecars={p.name: p.read_text(encoding="utf-8") for p in sorted(root.glob("*")) if p.suffix in {".txt", ".json"}},
    )
    fixture = json.loads((Path(__file__).parent / "fixtures/caption_batch_golden.json").read_text(encoding="utf-8"))
    assert actual == fixture["values"]
    assert {key: getattr(result, key) for key in fixture["counts"]} == fixture["counts"]


def test_postcommit_refresh_failure_does_not_revert_committed_sidecar(env, monkeypatch):
    ids = seed(env, 1)
    monkeypatch.setattr(env[0], "refresh", lambda *_: (_ for _ in ()).throw(RuntimeError("refresh failed")))
    with pytest.raises(RuntimeError, match="refresh failed"):
        captions.update_caption(env[0], item_id=ids[0], dataset_id=env[1].id,
            caption_type="tags", content="new", persist_sidecar=True)
    assert contents(env[0]) == ["new"]
    assert (env[2] / "item-0.txt").read_text(encoding="utf-8") == "new"


def test_task_cancellation_rolls_back_unconfirmed_sidecars(env):
    ids = seed(env, 1)
    with pytest.raises(asyncio.CancelledError):
        with captions.CaptionWriteTransaction(env[0]) as transaction:
            transaction.update(item_id=ids[0], dataset_id=env[1].id, caption_type="tags", content="new", persist_sidecar=True)
            raise asyncio.CancelledError()
    assert contents(env[0]) == ["old, stable"]
    assert (env[2] / "item-0.txt").read_text(encoding="utf-8") == "old, stable"
    assert env[0].autoflush
