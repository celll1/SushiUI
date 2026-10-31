"""Consistent dataset caption mutation."""

from __future__ import annotations

import copy
import json
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from database.models import Dataset, DatasetCaption, DatasetItem
from .revisions import bump_dataset_revision
from .sidecars import (
    SidecarWriteResult,
    capture_sidecars,
    restore_sidecars,
    write_indexed_caption,
)

CAPTION_WRITE_LOCK = threading.RLock()


class CaptionSelectionError(ValueError):
    pass


@dataclass(frozen=True)
class CaptionUpdateResult:
    caption: DatasetCaption
    sidecar: SidecarWriteResult | None


def select_caption(
    db: Session,
    item_id: int,
    caption_type: str,
    *,
    caption_id: int | None,
    source_field: str | None,
) -> DatasetCaption | None:
    query = db.query(DatasetCaption).filter(DatasetCaption.item_id == item_id)
    if caption_id is not None:
        caption = query.filter(DatasetCaption.id == caption_id).first()
        if caption is None:
            raise CaptionSelectionError("Caption does not belong to this dataset item")
        if caption.caption_type != caption_type:
            raise CaptionSelectionError("Caption type does not match caption_id")
        return caption

    query = query.filter(DatasetCaption.caption_type == caption_type)
    if source_field is not None:
        query = query.filter(DatasetCaption.source_field == source_field)
    matches = query.limit(2).all()
    matches += [
        pending for pending in db.new
        if isinstance(pending, DatasetCaption) and pending.item_id == item_id
        and pending.caption_type == caption_type
        and (source_field is None or pending.source_field == source_field)
    ]
    if len(matches) > 1:
        raise CaptionSelectionError(
            "Multiple captions match; provide caption_id or source_field"
        )
    return matches[0] if matches else None


def _tag_set(content: str | None) -> set[str]:
    return {tag.strip() for tag in (content or "").split(",") if tag.strip()}


def _update_tag_statistics(
    dataset: Dataset,
    old_content: str | None,
    new_content: str,
    tag_data: list[dict[str, str]] | None,
    statistics: dict[str, Any],
) -> None:
    old_tags = _tag_set(old_content)
    new_tags = _tag_set(new_content)
    categories = {
        entry.get("tag", ""): entry.get("category", "Unknown")
        for entry in (tag_data or [])
    }

    for tag in old_tags - new_tags:
        if tag in statistics:
            statistics[tag]["count"] -= 1
            if statistics[tag]["count"] <= 0:
                del statistics[tag]
    for tag in new_tags - old_tags:
        if tag in statistics:
            statistics[tag]["count"] += 1
        else:
            statistics[tag] = {
                "count": 1,
                "category": categories.get(tag, "Unknown"),
            }
    dataset.tag_statistics = statistics


class CaptionRollbackError(RuntimeError):
    """Sidecar restoration failed; the caller must stop instead of claiming success."""


class CaptionWriteTransaction:
    """Bounded caller-owned commit scope; no auto-commit on context exit."""

    def __init__(self, db: Session):
        self.db = db
        self._snapshots = {}
        self._statistics = {}
        self._datasets = {}
        self._tag_items = set()
        self._dirty = False

    def __enter__(self):
        CAPTION_WRITE_LOCK.acquire()
        try:
            self._autoflush = self.db.no_autoflush
            self._autoflush.__enter__()
        except BaseException:
            CAPTION_WRITE_LOCK.release()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self._dirty:
                self.rollback()
        finally:
            try:
                self._autoflush.__exit__(exc_type, exc, traceback)
            finally:
                CAPTION_WRITE_LOCK.release()

    def dataset(self, dataset_id):
        if dataset_id not in self._datasets:
            self._datasets[dataset_id] = self.db.query(Dataset).filter(Dataset.id == dataset_id).first()
        return self._datasets[dataset_id]

    def statistics(self, dataset):
        if dataset.id not in self._statistics:
            self._statistics[dataset.id] = copy.deepcopy(dataset.tag_statistics or {})
        return self._statistics[dataset.id]

    def capture(self, media_path):
        from pathlib import Path
        key = Path(media_path).with_suffix("").resolve()
        if key not in self._snapshots:
            self._snapshots[key] = capture_sidecars(media_path)

    def update(self, **kwargs):
        self._dirty = True
        try:
            return _apply_caption(self, **kwargs)
        except BaseException:
            self.rollback()
            raise

    def _clear(self):
        self._snapshots.clear()
        self._statistics.clear()
        self._datasets.clear()
        self._tag_items.clear()
        self._dirty = False

    def commit(self):
        if not self._dirty:
            return
        try:
            self.db.commit()
        except BaseException:
            self.rollback()
            raise
        self._clear()

    def rollback(self):
        failures = []
        try:
            self.db.rollback()
        except BaseException as exc:
            failures.append(exc)
        for snapshot in reversed(list(self._snapshots.values())):
            try:
                restore_sidecars(snapshot)
            except BaseException as exc:
                failures.append(exc)
        self._clear()
        if failures:
            raise CaptionRollbackError("Caption transaction restoration failed") from failures[0]


def update_caption(
    db: Session,
    *,
    item_id: int,
    dataset_id: int | None,
    caption_type: str,
    content: str,
    tag_data: list[dict[str, str]] | None = None,
    caption_id: int | None = None,
    source_field: str | None = None,
    persist_sidecar: bool = False,
    source: str | None = None,
    sidecar_json_only: bool = False,
    sidecar_image_path: str | None = None,
) -> CaptionUpdateResult:
    with CaptionWriteTransaction(db) as transaction:
        result = transaction.update(item_id=item_id, dataset_id=dataset_id, caption_type=caption_type, content=content,
            tag_data=tag_data, caption_id=caption_id, source_field=source_field,
            persist_sidecar=persist_sidecar, source=source, sidecar_json_only=sidecar_json_only,
            sidecar_image_path=sidecar_image_path)
        transaction.commit()
        db.refresh(result.caption)
        return result


def _apply_caption(
    transaction,
    *,
    item_id: int,
    dataset_id: int | None,
    caption_type: str,
    content: str,
    tag_data: list[dict[str, str]] | None = None,
    caption_id: int | None = None,
    source_field: str | None = None,
    persist_sidecar: bool = False,
    source: str | None = None,
    sidecar_json_only: bool = False,
    sidecar_image_path: str | None = None,
) -> CaptionUpdateResult:
    db = transaction.db
    item_query = db.query(DatasetItem).filter(DatasetItem.id == item_id)
    if dataset_id is not None:
        item_query = item_query.filter(DatasetItem.dataset_id == dataset_id)
    item = item_query.first()
    if item is None:
        raise LookupError("Dataset item not found")

    dataset = transaction.dataset(item.dataset_id)
    item_had_tag_caption = False
    if caption_type == "tags":
        item_had_tag_caption = db.query(DatasetCaption.id).filter(
            DatasetCaption.item_id == item.id,
            DatasetCaption.is_tags_format == True,
        ).first() is not None or item.id in transaction._tag_items
    caption = select_caption(
        db,
        item.id,
        caption_type,
        caption_id=caption_id,
        source_field=source_field,
    )
    old_content = caption.content if caption else None
    media_path = sidecar_image_path or item.image_path
    if persist_sidecar:
        transaction.capture(media_path)
    sidecar = None

    if persist_sidecar:
        sidecar = write_indexed_caption(
            media_path,
            content,
            caption_type=caption_type,
            source_field=(caption.source_field if caption else source_field),
            json_only=sidecar_json_only,
        )

    if caption is None:
        caption = DatasetCaption(
            item_id=item.id,
            caption_type=caption_type,
            content=content,
            source=source or "manual",
            source_field=source_field,
        )
        db.add(caption)
    else:
        caption.content = content
        caption.updated_at = datetime.utcnow()
        if source is not None:
            caption.source = source

    if caption_type == "tags":
        transaction._tag_items.add(item.id)
        caption.field_category = "training"
        caption.is_tags_format = True
        if dataset is not None:
            if not item_had_tag_caption:
                dataset.total_tags = (dataset.total_tags or 0) + 1
            _update_tag_statistics(dataset, old_content, content, tag_data, transaction.statistics(dataset))
        caption.tag_data = (
            json.dumps(tag_data, ensure_ascii=False)
            if tag_data is not None
            else None
        )
    elif tag_data is not None:
        caption.tag_data = json.dumps(tag_data, ensure_ascii=False)

    if dataset is not None:
        bump_dataset_revision(dataset)
    return CaptionUpdateResult(caption=caption, sidecar=sidecar)
