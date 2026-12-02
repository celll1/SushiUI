"""Raw training snapshot of a dataset: one dict per item with its selected training caption.

Free of training-process side effects so the API process can read the same snapshot.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Optional

from sqlalchemy.orm import Session

from core.datasets.caption_selection import select_training_caption
from database.models import DatasetCaption, DatasetItem


def apply_media_metadata(item_dict: dict, item_type, exif_data, image_path: str) -> None:
    """Propagate LTX-2.3 video / ACE-Step audio metadata onto an item dict (in place).

    For item_type=="video" (LTX-2.3 VIDEO datasets), spreads the probed metadata
    stored in DatasetItem.exif_data ({video_path, fps, num_frames, duration,
    width, height, codec} per P4a) so the trainer's video-clip encode guards
    (item_type=="video") and VideoBucketManager see it.

    For item_type=="audio" (ACE-Step datasets, Phase 8a), spreads the probed
    metadata stored in DatasetItem.exif_data ({audio_path, sample_rate,
    duration, channels} per ``dataset_scanner.probe_audio_metadata``) so the
    trainer's audio-clip encode guard (item_type=="audio") and the
    acestep_audio_batches grouping (keyed by duration) see it.

    Image items get item_type="single" and are otherwise untouched.
    """
    if item_type == "video":
        item_dict["item_type"] = "video"
        meta = exif_data if isinstance(exif_data, dict) else {}
        item_dict["video_path"] = meta.get("video_path") or image_path
        if meta.get("fps") is not None:
            item_dict["fps"] = meta.get("fps")
        if meta.get("num_frames") is not None:
            item_dict["num_frames"] = meta.get("num_frames")
        if meta.get("duration") is not None:
            item_dict["duration"] = meta.get("duration")
        # Prefer probed spatial dims when the DB row lacks them.
        if not item_dict.get("width") and meta.get("width"):
            item_dict["width"] = meta.get("width")
        if not item_dict.get("height") and meta.get("height"):
            item_dict["height"] = meta.get("height")
    elif item_type == "audio":
        item_dict["item_type"] = "audio"
        meta = exif_data if isinstance(exif_data, dict) else {}
        item_dict["audio_path"] = meta.get("audio_path") or image_path
        if meta.get("sample_rate") is not None:
            item_dict["sample_rate"] = meta.get("sample_rate")
        if meta.get("duration") is not None:
            item_dict["duration"] = meta.get("duration")
        if meta.get("channels") is not None:
            item_dict["channels"] = meta.get("channels")
    else:
        item_dict["item_type"] = item_type or "single"


def read_training_snapshot(db: Session, dataset_id: int, caption_types: list = None,
                           auxiliary_caption_types: list = None, skip_captions: bool = False,
                           on_progress: Optional[Callable[[int, Optional[int]], None]] = None) -> list:
    """Stream the dataset's rows into item dicts; ``on_progress(processed, total)`` at most every 0.5 s."""

    if on_progress is not None:
        on_progress(0, None)

    item_columns = (
        DatasetItem.id.label("item_id"),
        DatasetItem.image_path,
        DatasetItem.width,
        DatasetItem.height,
        DatasetItem.related_images,
        DatasetItem.item_type,
        DatasetItem.exif_data,
    )
    query = db.query(*item_columns).filter(DatasetItem.dataset_id == dataset_id)
    if skip_captions:
        query = query.order_by(DatasetItem.id)
    else:
        query = query.add_columns(
            DatasetCaption.id.label("caption_id"),
            DatasetCaption.caption_type,
            DatasetCaption.content,
            DatasetCaption.tag_data,
            DatasetCaption.is_tags_format,
            DatasetCaption.field_category,
            DatasetCaption.source_field,
        ).outerjoin(DatasetCaption, DatasetCaption.item_id == DatasetItem.id).order_by(
            DatasetItem.id, DatasetCaption.id
        )

    # yield_per prevents SQLAlchemy from retaining both every ORM entity and
    # the equivalent snapshot dictionaries while the cache is constructed.
    rows = query.yield_per(512)
    item_count = db.query(DatasetItem.id).filter(
        DatasetItem.dataset_id == dataset_id
    ).count()
    dataset_items: list[dict] = []
    skipped_missing = 0
    _last_emit = 0.0

    def emit_progress(processed: int) -> None:
        nonlocal _last_emit
        if on_progress is not None:
            _now = time.time()
            if _now - _last_emit >= 0.5:
                _last_emit = _now
                on_progress(processed, item_count)

    def append_item(item_row, captions: list) -> None:
        nonlocal skipped_missing
        if not os.path.exists(item_row.image_path):
            skipped_missing += 1
            return

        primary_caption = None
        if not skip_captions:
            primary_caption = select_training_caption(captions, caption_types)

        item_dict = {
            "image_path": item_row.image_path,
            "raw_caption": primary_caption.content if primary_caption else "",
            "tag_data": primary_caption.tag_data if primary_caption else None,
            "is_tags_format": primary_caption.is_tags_format if primary_caption else True,
            "width": item_row.width,
            "height": item_row.height,
            "related_images": item_row.related_images,
        }
        if auxiliary_caption_types:
            wanted = set(auxiliary_caption_types)
            item_dict["_captions_by_type"] = {
                caption.caption_type: {
                    "content": caption.content,
                    "tag_data": caption.tag_data,
                    "is_tags_format": caption.is_tags_format,
                }
                for caption in captions
                if caption.caption_type in wanted
            }
        if item_row.item_type == "audio" and not skip_captions:
            lyrics_caption = next((caption for caption in captions if caption.caption_type == "lyrics"), None)
            item_dict["lyrics"] = lyrics_caption.content if lyrics_caption else ""
        apply_media_metadata(
            item_dict, item_row.item_type, item_row.exif_data, item_row.image_path
        )
        dataset_items.append(item_dict)

    current_row = None
    current_captions: list = []
    processed = 0
    for row in rows:
        if current_row is not None and row.item_id != current_row.item_id:
            append_item(current_row, current_captions)
            processed += 1
            emit_progress(processed)
            current_captions = []
        current_row = row
        if not skip_captions and row.caption_id is not None:
            current_captions.append(row)
    if current_row is not None:
        append_item(current_row, current_captions)
        processed += 1
        emit_progress(processed)

    if skipped_missing > 0:
        print(f"[get_dataset_items_fast] WARNING: Skipped {skipped_missing} items whose image files no longer exist on disk. "
              f"Re-scan the dataset to clean up stale records.")

    return dataset_items
