import asyncio

import torch
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

from core.datasets.queries import (
    dataset_item_cursor_page,
    dataset_item_page,
    exact_tag_item_ids,
)
from database.models import Dataset, DatasetBase, DatasetCaption, DatasetItem

torch.cuda.get_device_capability = lambda *args, **kwargs: (8, 9)
torch.cuda._lazy_init = lambda *args, **kwargs: None
torch._C._cuda_init = lambda *args, **kwargs: None


def _session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'datasets.db'}")
    DatasetBase.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def _item(db, dataset_id, name, content):
    item = DatasetItem(dataset_id=dataset_id, base_name=name, image_path=name)
    db.add(item)
    db.flush()
    db.add(DatasetCaption(item_id=item.id, caption_type="tags", content=content))
    return item


def test_tag_filter_matches_complete_case_insensitive_tokens_only(tmp_path):
    db = _session(tmp_path)
    dataset = Dataset(name="test", path="test")
    db.add(dataset)
    db.flush()
    cat = _item(db, dataset.id, "cat", "Cat, solo")
    _item(db, dataset.id, "catgirl", "catgirl, solo")
    db.commit()

    assert exact_tag_item_ids(db, dataset.id, ["cat"]) == [cat.id]


def test_tag_filter_requires_all_tokens_and_treats_like_metacharacters_literally(tmp_path):
    db = _session(tmp_path)
    dataset = Dataset(name="test", path="test")
    db.add(dataset)
    db.flush()
    exact = _item(db, dataset.id, "exact", "100%, under_score, solo")
    _item(db, dataset.id, "partial", "1000, underXscore, solo")
    _item(db, dataset.id, "missing", "100%, solo")
    db.commit()

    assert exact_tag_item_ids(db, dataset.id, ["100%", "under_score"]) == [exact.id]


def test_tag_filter_honors_filename_search_and_dataset_scope(tmp_path):
    db = _session(tmp_path)
    first = Dataset(name="first", path="first")
    second = Dataset(name="second", path="second")
    db.add_all([first, second])
    db.flush()
    wanted = _item(db, first.id, "wanted_01", "tag")
    _item(db, first.id, "other_01", "tag")
    _item(db, second.id, "wanted_02", "tag")
    db.commit()

    assert exact_tag_item_ids(db, first.id, ["tag"], search="wanted") == [wanted.id]


def test_grid_page_keeps_heavy_item_columns_deferred(tmp_path):
    db = _session(tmp_path)
    dataset = Dataset(name="test", path="test")
    db.add(dataset)
    db.flush()
    dataset_id = dataset.id
    _item(db, dataset_id, "first", "tag")
    _item(db, dataset_id, "second", "tag")
    db.commit()
    db.expunge_all()

    items, total = dataset_item_page(
        db,
        dataset_id,
        page=1,
        page_size=1,
        search=None,
        tags=None,
        grid_projection=True,
    )

    assert total == 2
    assert len(items) == 1
    assert {"exif_data", "related_images", "image_hash"} <= inspect(items[0]).unloaded


def test_grid_cursor_counts_only_when_requested_and_has_stable_boundaries(tmp_path):
    db = _session(tmp_path)
    dataset = Dataset(name="cursor", path="cursor")
    db.add(dataset)
    db.flush()
    expected = [_item(db, dataset.id, f"item_{index}", "tag").id for index in range(5)]
    db.commit()

    first, total, cursor, has_more = dataset_item_cursor_page(
        db,
        dataset.id,
        after_id=None,
        page_size=2,
        search=None,
        tags=None,
        include_total=True,
    )
    second, no_total, next_cursor, second_has_more = dataset_item_cursor_page(
        db,
        dataset.id,
        after_id=cursor,
        page_size=2,
        search=None,
        tags=None,
        include_total=False,
    )
    last, _, last_cursor, last_has_more = dataset_item_cursor_page(
        db,
        dataset.id,
        after_id=next_cursor,
        page_size=2,
        search=None,
        tags=None,
        include_total=False,
    )

    assert [item.id for item in first] == expected[:2]
    assert total == 5
    assert cursor == expected[1]
    assert has_more
    assert [item.id for item in second] == expected[2:4]
    assert no_total is None
    assert next_cursor == expected[3]
    assert second_has_more
    assert [item.id for item in last] == expected[4:]
    assert last_cursor is None
    assert not last_has_more


def test_lightweight_dataset_detail_omits_tag_statistics(tmp_path):
    from api.routes import get_dataset

    db = _session(tmp_path)
    dataset = Dataset(
        name="test",
        path="test",
        tag_statistics={"tag": {"count": 1, "category": "General"}},
    )
    db.add(dataset)
    db.commit()
    dataset_id = dataset.id
    db.expunge_all()

    result = asyncio.run(get_dataset(dataset_id, False, db))

    assert "tag_statistics" not in result


def test_caption_type_match_rate_is_weighted_by_row_count(tmp_path):
    from api.routes import get_dataset_caption_types

    db = _session(tmp_path)
    dataset = Dataset(name="test", path="test")
    db.add(dataset)
    db.flush()
    low = _item(db, dataset.id, "low", "low")
    low_caption = db.query(DatasetCaption).filter_by(item_id=low.id).one()
    low_caption.source_field = "low"
    low_caption.tag_match_rate = 0.0
    for index in range(3):
        item = _item(db, dataset.id, f"high_{index}", "high")
        caption = db.query(DatasetCaption).filter_by(item_id=item.id).one()
        caption.source_field = "high"
        caption.tag_match_rate = 1.0
    db.commit()

    result = asyncio.run(get_dataset_caption_types(dataset.id, db))

    tags = next(row for row in result["caption_types"] if row["caption_type"] == "tags")
    assert tags["total_count"] == 4
    assert tags["avg_match_rate"] == 0.75


def test_natural_language_preview_applies_the_training_caption_dropout(tmp_path):
    from api.routes import get_random_caption

    db = _session(tmp_path)
    dataset = Dataset(
        name="test",
        path="test",
        caption_processing={
            "caption_types": ["natural_language"],
            "caption_dropout_rate": 1.0,
        },
    )
    db.add(dataset)
    db.flush()
    item = _item(db, dataset.id, "sample", "A complete prose caption.")
    caption = db.query(DatasetCaption).filter_by(item_id=item.id).one()
    caption.caption_type = "natural_language"
    caption.is_tags_format = False
    db.commit()

    result = asyncio.run(get_random_caption(dataset.id, None, db))

    assert result["caption"] == ""


def test_caption_type_summary_keeps_populated_caption_despite_empty_metadata_row(tmp_path):
    from api.routes import get_dataset_caption_types, get_random_caption
    from core.training.train_runner import get_dataset_items_fast

    db = _session(tmp_path)
    dataset = Dataset(name="mixed", path=str(tmp_path), caption_processing={"caption_types": ["caption"]})
    db.add(dataset)
    db.flush()
    for index in range(3):
        path = tmp_path / f"item_{index}.png"
        path.write_bytes(b"synthetic; never decoded")
        item = DatasetItem(dataset_id=dataset.id, base_name=path.stem, image_path=str(path))
        db.add(item)
        db.flush()
        db.add(DatasetCaption(item_id=item.id, caption_type="caption", source_field="caption",
            content="" if index == 0 else "A blue ceramic teapot on a table.",
            field_category="metadata" if index == 0 else "training", is_tags_format=False))
        db.add(DatasetCaption(item_id=item.id, caption_type="caption_provenance.model",
            source_field="caption_provenance.model", content="some-model", field_category="training"))
        db.add(DatasetCaption(item_id=item.id, caption_type="image.format",
            source_field="image.format", content="webp", field_category="training"))
    db.commit()

    result = asyncio.run(get_dataset_caption_types(dataset.id, db))
    fields = {row["caption_type"]: row for row in result["caption_types"]}
    assert fields["caption"]["field_category"] == "training"
    assert fields["caption"]["total_count"] == 3
    assert fields["caption"]["is_tags_format"] is False
    assert fields["caption_provenance.model"]["field_category"] == "metadata"
    assert fields["image.format"]["field_category"] == "metadata"
    assert all(not any(key.startswith("_") for key in row) for row in fields.values())
    snapshots = get_dataset_items_fast(db, dataset.id, caption_types=["caption"])
    assert [row["raw_caption"] for row in snapshots] == ["", *["A blue ceramic teapot on a table."] * 2]
    preview = asyncio.run(get_random_caption(dataset.id, None, db))
    assert preview["caption_type"] == "caption"
    assert preview["caption"] in ("", "A blue ceramic teapot on a table.")


def test_caption_type_format_uses_training_count_majority_and_source_path(tmp_path):
    from api.routes import get_dataset_caption_types

    db = _session(tmp_path)
    dataset = Dataset(name="formats", path="test")
    db.add(dataset)
    db.flush()
    item = _item(db, dataset.id, "item", "unused")
    for ctype, source, count, tags, category in [
        ("custom", "custom", 1, False, "training"),
        ("custom", "custom", 4, True, "training"),
        ("custom", "custom", 6, False, "metadata"),
        ("tie", "tie", 1, True, "training"),
        ("tie", "tie", 1, False, "training"),
        ("alias", "aesthetic.classification.medium", 1, True, "training"),
    ]:
        for _ in range(count):
            db.add(DatasetCaption(item_id=item.id, caption_type=ctype, source_field=source,
                content="blue, ceramic, teapot", is_tags_format=tags, field_category=category))
    db.commit()
    fields = {row["caption_type"]: row for row in asyncio.run(get_dataset_caption_types(dataset.id, db))["caption_types"]}
    assert fields["custom"]["field_category"] == "training"
    assert fields["custom"]["is_tags_format"] is True
    assert fields["tie"]["is_tags_format"] is False
    assert fields["alias"]["field_category"] == "metadata"
    assert fields["alias"]["is_tags_format"] is False


def test_caption_preview_excludes_old_metadata_and_missing_explicit_fields(tmp_path):
    from api.routes import get_random_caption
    from fastapi import HTTPException
    import pytest

    db = _session(tmp_path)
    dataset = Dataset(name="preview", path="test")
    db.add(dataset)
    db.flush()
    item = _item(db, dataset.id, "teapot", "blue, ceramic, teapot")
    db.add_all([
        DatasetCaption(item_id=item.id, caption_type="caption", source_field="caption",
            content="A blue ceramic teapot.", is_tags_format=False),
        DatasetCaption(item_id=item.id, caption_type="caption_provenance.model",
            content="some-model", field_category="training"),
    ])
    db.commit()
    assert asyncio.run(get_random_caption(dataset.id, "caption", db))["caption"] == "A blue ceramic teapot."
    for selected in ("missing", "caption_provenance.model"):
        with pytest.raises(HTTPException) as error:
            asyncio.run(get_random_caption(dataset.id, selected, db))
        assert error.value.status_code == 404
    db.query(DatasetCaption).filter(DatasetCaption.caption_type != "caption_provenance.model").delete()
    db.commit()
    with pytest.raises(HTTPException) as error:
        asyncio.run(get_random_caption(dataset.id, None, db))
    assert error.value.status_code == 404


def test_tag_filter_unicode_casefold_survives_ascii_sql_prefilter(tmp_path):
    db = _session(tmp_path)
    dataset = Dataset(name="unicode",path="unicode")
    db.add(dataset);db.flush()
    expected = _item(db,dataset.id,"match","Straße, K, ﬀ, solo")
    _item(db,dataset.id,"partial","strassengirl, k, ff")
    db.commit()
    assert exact_tag_item_ids(db,dataset.id,["STRASSE","k","ff"])==[expected.id]
    assert exact_tag_item_ids(db,dataset.id,["straße","K","ﬀ"])==[expected.id]


def test_filtered_cursor_reads_only_the_next_distinct_matches(tmp_path,monkeypatch):
    import core.datasets.queries as queries
    db = _session(tmp_path)
    dataset=Dataset(name="bounded",path="bounded");db.add(dataset);db.flush()
    ids=[]
    for i in range(100):
        item=_item(db,dataset.id,f"item_{i}","cat, solo")
        ids.append(item.id)
        db.add(DatasetCaption(item_id=item.id,caption_type="tags",content="cat, solo"))
    db.commit()
    parsed=[]; original=queries.parse_exact_tags
    monkeypatch.setattr(queries,"parse_exact_tags",lambda value:(parsed.append(value),original(value))[1])
    rows,total,cursor,more=dataset_item_cursor_page(db,dataset.id,after_id=ids[49],
        page_size=3,search=None,tags="cat,solo",include_total=False)
    assert [row.id for row in rows]==ids[50:53]
    assert total is None and cursor==ids[52] and more is True
    assert len(parsed)==4
    assert exact_tag_item_ids(db,dataset.id,["cat"],after_id=ids[-1],limit=4)==[]


def test_cursor_total_and_updates_do_not_reuse_stale_matches(tmp_path):
    db = _session(tmp_path)
    dataset=Dataset(name="fresh",path="fresh");db.add(dataset);db.flush()
    first=_item(db,dataset.id,"first","cat")
    second=_item(db,dataset.id,"second","cat")
    split=_item(db,dataset.id,"split","cat")
    db.add(DatasetCaption(item_id=split.id,caption_type="tags",content="solo"))
    db.commit()
    assert exact_tag_item_ids(db,dataset.id,["cat","solo"])==[]
    def page():
        return dataset_item_cursor_page(db,dataset.id,after_id=first.id,
            page_size=1,search=None,tags="cat",include_total=True)
    rows,total,cursor,more=page()
    assert [row.id for row in rows]==[second.id] and total==3 and more is True
    db.query(DatasetCaption).filter_by(item_id=second.id).update({"content":"dog"})
    db.flush()
    rows,total,cursor,more=page()
    assert [row.id for row in rows]==[split.id] and total==2 and more is False
    db.rollback()
    assert page()[1]==3
