"""Shared dataset query semantics."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable

from sqlalchemy import LargeBinary, cast, func, or_
from sqlalchemy.orm import load_only


def parse_exact_tags(content: str) -> set[str]:
    return {part.strip().casefold() for part in (content or "").split(",") if part.strip()}


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def exact_tag_item_ids(
    db,
    dataset_id: int,
    requested_tags: Iterable[str],
    *,
    search: str | None = None,
    after_id: int | None = None,
    limit: int | None = None,
) -> list[int]:
    """Match whole tokens, optionally stopping at a bounded keyset page."""
    from database.models import DatasetCaption, DatasetItem

    wanted = {tag.strip().casefold() for tag in requested_tags if tag.strip()}
    if not wanted or (limit is not None and limit <= 0):
        return []

    query = (
        db.query(DatasetItem.id, DatasetCaption.content)
        .join(DatasetCaption, DatasetCaption.item_id == DatasetItem.id)
        .filter(
            DatasetItem.dataset_id == dataset_id,
            DatasetCaption.caption_type == "tags",
        )
    )
    if after_id is not None:
        query = query.filter(DatasetItem.id > after_id)
    if search:
        query = query.filter(DatasetItem.base_name.like(f"%{search}%"))
    # Unicode casefold can produce ASCII, e.g. Straße -> strasse.
    non_ascii = func.length(cast(DatasetCaption.content, LargeBinary)) > func.length(DatasetCaption.content)
    for tag in wanted:
        if tag.isascii():
            query = query.filter(
                or_(func.lower(DatasetCaption.content).like(
                    f"%{_escape_like(tag)}%", escape="\\"
                ), non_ascii)
            )

    matched: list[int] = []
    statement = query.order_by(DatasetItem.id).statement.execution_options(yield_per=2000)
    rows = db.execute(statement)
    try:
        for item_id, content in rows:
            if matched and matched[-1] == item_id:
                continue
            if wanted <= parse_exact_tags(content):
                matched.append(item_id)
                if limit is not None and len(matched) >= limit:
                    break
    finally:
        rows.close()
    return matched


def dataset_item_page(
    db,
    dataset_id: int,
    *,
    page: int,
    page_size: int,
    search: str | None,
    tags: str | None,
    grid_projection: bool = False,
):
    from database.models import DatasetItem

    query = db.query(DatasetItem).filter(DatasetItem.dataset_id == dataset_id)
    if search:
        query = query.filter(DatasetItem.base_name.like(f"%{search}%"))

    exact_ids = None
    if tags:
        requested = [tag.strip() for tag in tags.split(",") if tag.strip()]
        if requested:
            exact_ids = exact_tag_item_ids(
                db, dataset_id, requested, search=search
            )

    total = len(exact_ids) if exact_ids is not None else query.count()
    offset = (page - 1) * page_size
    if exact_ids is not None:
        page_ids = exact_ids[offset:offset + page_size]
        query = db.query(DatasetItem).filter(DatasetItem.id.in_(page_ids))
    else:
        query = query.order_by(DatasetItem.id).offset(offset).limit(page_size)
    if grid_projection:
        query = query.options(load_only(
            DatasetItem.id,
            DatasetItem.dataset_id,
            DatasetItem.item_type,
            DatasetItem.base_name,
            DatasetItem.image_path,
            DatasetItem.width,
            DatasetItem.height,
            DatasetItem.file_size,
        ))
    if exact_ids is not None:
        items = query.order_by(DatasetItem.id).all() if page_ids else []
    else:
        items = query.all()
    return items, total


def dataset_item_cursor_page(
    db,
    dataset_id: int,
    *,
    after_id: int | None,
    page_size: int,
    search: str | None,
    tags: str | None,
    include_total: bool,
):
    """Return a lightweight keyset page and an optional first-page count."""
    from database.models import DatasetItem

    query = db.query(DatasetItem).filter(DatasetItem.dataset_id == dataset_id)
    if search:
        query = query.filter(DatasetItem.base_name.like(f"%{search}%"))

    exact_ids = None
    if tags:
        requested = [tag.strip() for tag in tags.split(",") if tag.strip()]
        if requested:
            exact_ids = exact_tag_item_ids(db, dataset_id, requested, search=search,
                after_id=None if include_total else after_id,
                limit=None if include_total else page_size + 1)

    total = None
    if exact_ids is not None:
        total = len(exact_ids) if include_total else None
        start = bisect_right(exact_ids, after_id) if include_total and after_id is not None else 0
        candidate_ids = exact_ids[start:start + page_size + 1]
        query = db.query(DatasetItem).filter(DatasetItem.id.in_(candidate_ids))
    else:
        if include_total:
            total = query.count()
        if after_id is not None:
            query = query.filter(DatasetItem.id > after_id)
        query = query.order_by(DatasetItem.id).limit(page_size + 1)

    query = query.options(load_only(
        DatasetItem.id,
        DatasetItem.dataset_id,
        DatasetItem.item_type,
        DatasetItem.base_name,
        DatasetItem.image_path,
        DatasetItem.width,
        DatasetItem.height,
        DatasetItem.file_size,
    ))
    rows = query.order_by(DatasetItem.id).all() if exact_ids is not None else query.all()
    has_more = len(rows) > page_size
    items = rows[:page_size]
    return items, total, (items[-1].id if has_more and items else None), has_more
