"""Bounded dataset media preview cache."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
import tempfile
import threading
import time
from enum import IntEnum
from pathlib import Path

from PIL import Image, ImageOps

from database.models import DatasetItem
from utils.image_utils import dataset_thumbnail_key


class DatasetPreviewSize(IntEnum):
    SMALL = 128
    MEDIUM = 256
    LARGE = 512


PREVIEW_SIZES = tuple(size.value for size in DatasetPreviewSize)
MAX_CACHE_FILES = 4096
MAX_CACHE_BYTES = 512 * 1024 * 1024
_cache_lock = threading.RLock()
_render_slots = threading.BoundedSemaphore(2)
_key_locks = {}
_cache_indices = OrderedDict()
MAX_INDEX_ROOTS = 8
INDEX_SCAN_SECONDS = 60


@dataclass
class _CacheIndex:
    entries: OrderedDict
    total_bytes: int
    scanned_at: float


@contextmanager
def _preview_key_lock(output):
    key = output.parent.resolve() / output.name
    with _cache_lock:
        entry = _key_locks.get(key)
        lock, users = entry if entry is not None else (threading.Lock(), 0)
        _key_locks[key] = (lock, users + 1)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()
        with _cache_lock:
            _, users = _key_locks[key]
            if users == 1:
                del _key_locks[key]
            else:
                _key_locks[key] = (lock, users - 1)


def _scan_cache(cache_dir):
    entries = []
    for path in cache_dir.glob("*.webp"):
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        entries.append((stat.st_mtime_ns, path, stat.st_size))
    entries.sort()
    return _CacheIndex(OrderedDict((path, size) for _, path, size in entries),
                       sum(size for _, _, size in entries), time.monotonic())


def _store_index(root, index):
    _cache_indices[root] = index
    _cache_indices.move_to_end(root)
    while len(_cache_indices) > MAX_INDEX_ROOTS:
        _cache_indices.popitem(last=False)


def _evict(index, max_files, max_bytes, keep):
    while len(index.entries) > max_files or index.total_bytes > max_bytes:
        if len(index.entries) == 1 and keep in index.entries:
            break
        path, size = index.entries.popitem(last=False)
        if path == keep:
            index.entries[path] = size
            continue
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            index.entries[path] = size
            index.entries.move_to_end(path, last=False)
            raise
        index.total_bytes -= size


def _remember_preview(output):
    root = output.parent.resolve()
    output = root / output.name
    index = _cache_indices.get(root)
    if index is None or time.monotonic() - index.scanned_at >= INDEX_SCAN_SECONDS:
        index = _scan_cache(root)
    size = output.stat().st_size
    index.total_bytes -= index.entries.pop(output, 0)
    index.entries[output] = size
    index.total_bytes += size
    _evict(index, MAX_CACHE_FILES, MAX_CACHE_BYTES, output)
    _store_index(root, index)


def _touch_preview(output):
    with _cache_lock:
        if not output.is_file():
            return False
        try:
            os.utime(output, None)
        except FileNotFoundError:
            return False
        root = output.parent.resolve()
        index = _cache_indices.get(root)
        key = root / output.name
        if index is not None and key in index.entries:
            index.entries.move_to_end(key)
        return True


class PreviewUnavailableError(FileNotFoundError):
    pass


def _existing_media_preview(item: DatasetItem, thumbnails_dir: str) -> Path:
    root = Path(thumbnails_dir)
    key = dataset_thumbnail_key(item.image_path)
    candidates = (
        root / f"{key}.webp",
        root / f"{key}.png",
        root / f"{item.base_name}.webp",
        root / f"{item.base_name}.png",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise PreviewUnavailableError(f"No preview is available for item {item.id}")


def _source_path(item: DatasetItem, thumbnails_dir: str) -> Path:
    if item.item_type in ("video", "audio"):
        try:
            return _existing_media_preview(item, thumbnails_dir)
        except PreviewUnavailableError:
            metadata = item.exif_data
            if item.item_type != "video" or not isinstance(metadata, dict) or metadata.get("codec") not in ("gif", "webp"):
                raise
    path = Path(item.image_path)
    if not path.is_file():
        raise PreviewUnavailableError(f"Dataset media is missing for item {item.id}")
    return path


def _fingerprint(item: DatasetItem, source: Path, size: int) -> str:
    media = Path(item.image_path)
    media_stat = media.stat()
    source_stat = source.stat()
    identity = "\0".join((
        str(item.dataset_id),
        str(item.id),
        os.path.normcase(os.path.abspath(item.image_path)),
        str(media_stat.st_mtime_ns),
        str(media_stat.st_size),
        os.path.normcase(str(source.resolve())),
        str(source_stat.st_mtime_ns),
        str(source_stat.st_size),
        str(size),
    ))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def prune_preview_cache(
    cache_dir: Path,
    *,
    max_files: int = MAX_CACHE_FILES,
    max_bytes: int = MAX_CACHE_BYTES,
    keep: Path | None = None,
) -> None:
    root = cache_dir.resolve()
    with _cache_lock:
        index = _scan_cache(root)
        _evict(index, max_files, max_bytes, (keep.parent.resolve() / keep.name) if keep else None)
        _store_index(root, index)


def _render_preview(source, temporary, size):
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened)
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "transparency" in image.info else "RGB")
        image.save(temporary, format="WEBP", quality=82, method=4)


def get_or_create_preview(
    item: DatasetItem,
    size: int,
    *,
    thumbnails_dir: str,
    cache_root: str,
) -> tuple[Path, str]:
    if size not in PREVIEW_SIZES:
        raise ValueError(f"Unsupported preview size: {size}")
    source = _source_path(item, thumbnails_dir)
    fingerprint = _fingerprint(item, source, size)
    cache_dir = Path(cache_root) / "dataset_previews" / "v1"
    output = cache_dir / f"{fingerprint}.webp"

    if _touch_preview(output):
        return output, fingerprint
    cache_dir.mkdir(parents=True, exist_ok=True)
    with _preview_key_lock(output):
        if _touch_preview(output):
            return output, fingerprint
        with _render_slots:
            fd, temporary_name = tempfile.mkstemp(
                dir=str(cache_dir), prefix=fingerprint + ".", suffix=".tmp"
            )
            os.close(fd)
            temporary = Path(temporary_name)
            try:
                _render_preview(source, temporary, size)
                with _cache_lock:
                    os.replace(temporary, output)
                    _remember_preview(output)
            finally:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass
    return output, fingerprint
