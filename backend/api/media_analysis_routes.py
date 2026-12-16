"""Gallery audio analysis: waveform peaks, loudness/tempo analysis, spectrogram PNGs, edit history, the song
report (key, chords, seams, noise; JSON and PNG) and keys and chords over time (utils.harmony; also for an uploaded
clip, by its SHA-256).

Keyed by gallery id; the client never sends a path. Contract and cache policy:
docs/plans/MEDIA_PLAYER_DESIGN_2026-12.md §2. On disk, per file SHA-256
(settings.cache_dir/media_analysis/<digest>/), only the base peaks, the analysis
JSON and the default-view spectrogram are kept, under a total byte budget with
directory LRU eviction. Other spectrogram views live in a bounded in-memory LRU.
Video and libsndfile-undecodable audio are decoded by ffmpeg on demand.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager, contextmanager, suppress
from typing import Any, Callable, Dict, Literal, Optional, Tuple

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy.orm import Session

from api.error_handlers import APIError, NotFoundError, ValidationError
from api.param_defaults import (ACE_MUSIC_REFERENCE_DEFAULTS, MEDIA_ANALYSIS_CACHE, MEDIA_ANALYSIS_DEFAULTS,
                                MEDIA_ANALYSIS_LIMITS)
from config.settings import settings
from database import get_gallery_db
from database.models import GeneratedImage
from utils import (abc_score, ace_music_reference, audio_analysis, audio_edit_history, audio_report, harmony,
                   pitch_track)
from utils.image_utils import calculate_file_hash

router = APIRouter()

D = MEDIA_ANALYSIS_DEFAULTS
L = MEDIA_ANALYSIS_LIMITS
_CACHE_VERSION = "v1"
_AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".oga", ".opus", ".aif", ".aiff"}
_VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".m4v", ".avi"}
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_MEMO_ENTRIES = 4096

_flights: Dict[str, list] = {}
_pins: Dict[str, int] = {}
_hash_memo: "OrderedDict[Tuple[str, int, int], str]" = OrderedDict()
_hash_memo_lock = threading.Lock()  # written from worker threads and read on the event loop
_probe_memo: "OrderedDict[str, Optional[Tuple[int, int]]]" = OrderedDict()
_png_memory: "OrderedDict[tuple, bytes]" = OrderedDict()
_png_memory_bytes = 0


def _cache_root() -> str:
    return os.path.join(settings.cache_dir, "media_analysis")


def _memo_put(memo: OrderedDict, key, value) -> None:
    memo[key] = value
    memo.move_to_end(key)
    while len(memo) > _MEMO_ENTRIES:
        memo.popitem(last=False)


@asynccontextmanager
async def _single_flight(key: str):
    """One holder per key; waiters re-check the artifact after acquiring."""
    entry = _flights.get(key)
    if entry is None:
        entry = _flights[key] = [asyncio.Lock(), 0]
    entry[1] += 1
    try:
        async with entry[0]:
            yield
    finally:
        entry[1] -= 1
        if entry[1] == 0 and _flights.get(key) is entry:
            del _flights[key]


@contextmanager
def _pinned(digest: str):
    """A pinned digest directory is never evicted (its request may be building or reading it)."""
    _pins[digest] = _pins.get(digest, 0) + 1
    try:
        yield
    finally:
        _pins[digest] -= 1
        if not _pins[digest]:
            del _pins[digest]


class _DiskIndex:
    """Bytes per digest directory in LRU order. One scan per cache root; recency is kept in memory only."""

    def __init__(self):
        self.root: Optional[str] = None
        self.sizes: "OrderedDict[str, int]" = OrderedDict()
        self.total = 0

    @staticmethod
    def _dir_size(path: str) -> Tuple[int, float]:
        size, newest = 0, 0.0
        try:
            with os.scandir(path) as it:
                for entry in it:
                    if entry.is_file():
                        st = entry.stat()
                        size += st.st_size
                        newest = max(newest, st.st_mtime)
        except FileNotFoundError:
            pass
        return size, newest

    def load(self, root: str) -> None:
        found = []
        if os.path.isdir(root):
            with os.scandir(root) as it:
                for entry in it:
                    if entry.is_dir() and _DIGEST.match(entry.name):
                        size, newest = self._dir_size(entry.path)
                        found.append((newest, entry.name, size))
        self.sizes = OrderedDict((name, size) for _, name, size in sorted(found))
        self.total = sum(self.sizes.values())
        self.root = root

    def touch(self, digest: str) -> None:
        if digest in self.sizes:
            self.sizes.move_to_end(digest)

    def recount(self, digest: str) -> None:
        size, _ = self._dir_size(os.path.join(self.root, digest))
        self.total += size - self.sizes.get(digest, 0)
        self.sizes[digest] = size
        self.sizes.move_to_end(digest)

    def forget(self, digest: str) -> None:
        self.total -= self.sizes.pop(digest, 0)

    def victims(self, limit: int) -> list:
        chosen, total = [], self.total
        for digest, size in self.sizes.items():
            if total <= limit:
                break
            if digest not in _pins:
                chosen.append(digest)
                total -= size
        return chosen


_index = _DiskIndex()


async def _ensure_index() -> None:
    root = _cache_root()
    if _index.root == root:
        return
    async with _single_flight("index"):
        if _index.root != root:
            await asyncio.to_thread(_index.load, root)
    await _enforce_budget()


def _drop_memory(digest: str) -> None:
    global _png_memory_bytes
    for key in [k for k in _png_memory if k[0] == digest]:
        _png_memory_bytes -= len(_png_memory.pop(key))


def _remove_digest(digest: str) -> None:
    """Synchronous on the event loop: a request for this digest cannot interleave with the removal.

    A partial rmtree (a file locked by an indexer) keeps the index at what is left on disk.
    """
    root = _index.root or _cache_root()
    directory = os.path.join(root, digest)
    shutil.rmtree(directory, ignore_errors=True)
    if _index.root == root:
        if os.path.isdir(directory):
            _index.recount(digest)
        else:
            _index.forget(digest)
    _drop_memory(digest)
    _probe_memo.pop(digest, None)


async def _enforce_budget() -> None:
    for digest in _index.victims(int(MEDIA_ANALYSIS_CACHE["max_total_bytes"])):
        if digest not in _pins:
            _remove_digest(digest)


async def _account(digest: str) -> None:
    _index.recount(digest)
    await _enforce_budget()


def _write_atomic(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}-{time.time_ns()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _valid_digest(value: Optional[str]) -> Optional[str]:
    return value if isinstance(value, str) and _DIGEST.match(value) else None


def _media_kind(image: GeneratedImage) -> str:
    params = image.parameters or {}
    ext = os.path.splitext(image.filename or "")[1].lower()
    if params.get("is_audio") or (not params.get("is_video") and ext in _AUDIO_EXTS):
        return "audio"
    if params.get("is_video") or ext in _VIDEO_EXTS:
        return "video"
    raise ValidationError("Gallery item is not audio or video", detail=f"image_id: {image.id}")


def _media_path(image: GeneratedImage) -> Optional[str]:
    name = image.filename or ""
    outputs = os.path.realpath(settings.outputs_dir)
    path = os.path.realpath(os.path.join(outputs, name))
    if not name or os.path.basename(name) != name or not path.startswith(outputs + os.sep):
        return None
    return path


def _digest_sync(path: str) -> str:
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return ""
    key = (path, st.st_size, st.st_mtime_ns)
    with _hash_memo_lock:
        digest = _hash_memo.get(key)
        if digest is not None:
            _hash_memo.move_to_end(key)
            return digest
    digest = calculate_file_hash(path)
    if digest:
        with _hash_memo_lock:
            _memo_put(_hash_memo, key, digest)
    return digest


class _Item:
    def __init__(self, image_id: int, path: str, kind: str, digest: str):
        self.image_id, self.path, self.kind, self.digest = image_id, path, kind, digest
        self.directory = os.path.join(_cache_root(), digest)

    def file(self, name: str) -> str:
        return os.path.join(self.directory, name)


async def _resolve(image_id: int, db: Session) -> _Item:
    image = db.query(GeneratedImage).filter(GeneratedImage.id == image_id).first()
    if image is None:
        raise NotFoundError("Image not found", detail=f"image_id: {image_id}")
    kind = _media_kind(image)
    path = _media_path(image)
    if path is None or not os.path.isfile(path):
        raise NotFoundError("Media file not found", detail=f"image_id: {image_id}")
    # image_hash is the SHA-256 of the saved master; hashing a lossless mkv again costs a full read.
    digest = _valid_digest(image.image_hash)
    if digest is None:
        async with _single_flight(f"hash:{path}"):
            digest = await asyncio.to_thread(_digest_sync, path)
    if not digest:
        raise NotFoundError("Media file not found", detail=f"image_id: {image_id}")
    await _ensure_index()
    _index.touch(digest)
    return _Item(image_id, path, kind, digest)


def _soundfile_source(path: str):
    try:
        return audio_analysis.SoundFileSource(path)
    except Exception:
        return None


async def _open_source(item: _Item):
    """libsndfile when it can decode the file, else ffmpeg on demand (no decoded copy on disk)."""
    if item.kind == "audio":
        source = await asyncio.to_thread(_soundfile_source, item.path)
        if source is not None:
            return source
    from utils.video_utils import FfmpegAudioSource, probe_audio_stream

    if item.digest in _probe_memo:
        probe = _probe_memo[item.digest]
    else:
        try:
            probe = await asyncio.to_thread(probe_audio_stream, item.path)
        except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise APIError("Audio probe failed", 500, detail=str(exc))
        _memo_put(_probe_memo, item.digest, probe)
    if probe is None:
        message = "Video has no audio stream" if item.kind == "video" else "Audio file has no decodable audio stream"
        raise ValidationError(message, detail=f"image_id: {item.image_id}")
    return FfmpegAudioSource(item.path, *probe, stall_seconds=MEDIA_ANALYSIS_CACHE["ffmpeg_stall_seconds"])


def _decode_guard(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except (sf.LibsndfileError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        raise APIError("Audio decode failed", 500, detail=str(exc))


async def _build_once(item: _Item, paths: Tuple[str, ...], build: Callable[[], None]) -> None:
    """Complete only when every output exists, so a partially deleted entry is rebuilt."""
    def complete() -> bool:
        return all(os.path.isfile(p) for p in paths)

    if complete():
        return
    async with _single_flight(paths[-1]):
        if complete():
            return
        await asyncio.to_thread(_decode_guard, build)
    await _account(item.digest)


def _peaks_paths(item: _Item) -> Tuple[str, str]:
    return item.file(f"peaks_base.{_CACHE_VERSION}.npy"), item.file(f"peaks_meta.{_CACHE_VERSION}.json")


async def _ensure_base_peaks(item: _Item, source) -> Dict[str, Any]:
    """Base min/max bins + {sample_rate, channels, frames}; the meta file marks completion."""
    base_path, meta_path = _peaks_paths(item)
    bin_frames = int(MEDIA_ANALYSIS_CACHE["base_bin_frames"])

    def build() -> None:
        block = bin_frames * max(1, audio_analysis.BLOCK_FRAMES // bin_frames)
        peaks, frames = audio_analysis.build_base_peaks(source.blocks(0, None, block), bin_frames)
        os.makedirs(item.directory, exist_ok=True)
        tmp = f"{base_path}.tmp-{os.getpid()}-{time.time_ns()}.npy"
        np.save(tmp, peaks)
        os.replace(tmp, base_path)
        meta = {"sample_rate": source.sample_rate, "channels": source.channels, "frames": int(frames),
                "bin_frames": bin_frames}
        _write_atomic(meta_path, json.dumps(meta).encode("utf-8"))

    await _build_once(item, (base_path, meta_path), build)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    source.frames = meta["frames"]
    return meta


def _sample_range(meta: Dict[str, Any], start: float, end: Optional[float]) -> Tuple[int, int]:
    sr, frames = meta["sample_rate"], meta["frames"]
    duration = frames / sr
    if end is None:
        end = duration
    if end > duration + 0.5 / sr:
        raise ValidationError("Invalid range", detail=f"end {end} exceeds the duration {duration:.6f} s")
    if not start < end:
        raise ValidationError("Invalid range", detail=f"start {start} must be less than end {end}")
    s0, s1 = int(round(start * sr)), min(frames, int(round(end * sr)))
    if s1 <= s0:
        raise ValidationError("Invalid range", detail="the range is shorter than one sample")
    return s0, s1


@router.get("/images/{image_id}/audio/peaks")
async def get_audio_peaks(
    image_id: int,
    start: float = Query(D["start"], ge=0),
    end: Optional[float] = Query(D["end"], ge=0),
    buckets: int = Query(D["buckets"], ge=1, le=L["max_buckets"]),
    channels: Literal["split", "merged"] = Query(D["channels"]),
    db: Session = Depends(get_gallery_db),
):
    item = await _resolve(image_id, db)
    with _pinned(item.digest):
        source = await _open_source(item)
        meta = await _ensure_base_peaks(item, source)
        s0, s1 = _sample_range(meta, start, end)
        bin_frames = meta["bin_frames"]

        def compute() -> np.ndarray:
            if s1 - s0 >= buckets * bin_frames:
                base = np.load(_peaks_paths(item)[0], mmap_mode="r")
                return audio_analysis.reduce_base_peaks(base, bin_frames, s0, s1, buckets)
            return audio_analysis.segment_peaks(source, s0, s1, buckets)

        peaks = await asyncio.to_thread(_decode_guard, compute)
    if channels == "merged":
        peaks = audio_analysis.merge_peak_channels(peaks)
    sr = meta["sample_rate"]
    return {
        "sample_rate": sr,
        "channels": meta["channels"],
        "duration": meta["frames"] / sr,
        "start": s0 / sr,
        "end": s1 / sr,
        "buckets": buckets,
        "peaks": np.round(peaks.astype(np.float64), 4).tolist(),
    }


@router.get("/images/{image_id}/audio/analysis")
async def get_audio_analysis(image_id: int, db: Session = Depends(get_gallery_db)):
    item = await _resolve(image_id, db)
    path = item.file(f"analysis.{_CACHE_VERSION}.json")
    with _pinned(item.digest):
        if not os.path.isfile(path):
            source = await _open_source(item)

            def build() -> None:
                result = audio_analysis.analyze_source(source)
                _write_atomic(path, json.dumps(result).encode("utf-8"))

            await _build_once(item, (path,), build)
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


def _sweep_stale(directory: str, age_seconds: float = 3600.0) -> None:
    """Remove uploads a stopped process left behind."""
    with suppress(OSError):
        for entry in os.scandir(directory):
            if entry.is_file() and time.time() - entry.stat().st_mtime > age_seconds:
                with suppress(OSError):
                    os.remove(entry.path)


def _harmony_path(directory: str) -> str:
    return os.path.join(directory, f"harmony.{harmony.VERSION}.json")


async def _harmony(item: _Item) -> dict:
    """Keys and chords of an item, built once per content digest."""
    path = _harmony_path(item.directory)
    with _pinned(item.digest):
        if not os.path.isfile(path):
            source = await _open_source(item)

            def build() -> None:
                mono = harmony.mono_from_blocks(source.blocks(0, None, audio_analysis.BLOCK_FRAMES),
                                                source.sample_rate)
                _write_atomic(path, json.dumps(harmony.analyze(mono), ensure_ascii=False).encode("utf-8"))

            try:
                await _build_once(item, (path,), build)
            except ValueError as exc:
                raise ValidationError("The audio could not be analysed", detail=str(exc)) from exc
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


@router.get("/images/{image_id}/audio/harmony")
async def get_audio_harmony(image_id: int, db: Session = Depends(get_gallery_db)):
    return await _harmony(await _resolve(image_id, db))


@router.get("/audio/harmony/{digest}")
async def get_cached_audio_harmony(digest: str):
    """The analysis of audio already analysed (by its SHA-256), so a client need not upload it again."""
    if _valid_digest(digest) is None:
        raise ValidationError("Invalid digest", detail="Expected 64 lowercase hexadecimal characters")
    await _ensure_index()
    path = _harmony_path(os.path.join(_cache_root(), digest))
    if not os.path.isfile(path):
        raise NotFoundError("No harmony analysis for this audio", detail=f"digest: {digest}")
    _index.touch(digest)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.post("/audio/harmony")
async def analyze_audio_harmony(audio: UploadFile = File(...)):
    """Keys and chords of an uploaded clip (a panel input that is not a gallery row), cached by its SHA-256."""
    data = await audio.read()
    if not data:
        raise ValidationError("The uploaded audio is empty")
    digest = hashlib.sha256(data).hexdigest()
    await _ensure_index()
    directory = os.path.join(_cache_root(), digest)
    if os.path.isfile(_harmony_path(directory)):
        _index.touch(digest)
        with open(_harmony_path(directory), "r", encoding="utf-8") as f:
            return json.load(f)
    suffix = os.path.splitext(audio.filename or "")[1].lower()
    suffix = suffix if suffix in _AUDIO_EXTS | _VIDEO_EXTS else ""
    # Outside the digest directories, so the upload never counts against (or is evicted with) the cache budget.
    uploads = os.path.join(_cache_root(), "uploads")
    await asyncio.to_thread(_sweep_stale, uploads)
    upload = os.path.join(uploads, f"{digest}.{os.getpid()}-{time.time_ns()}{suffix}")
    with _pinned(digest):
        try:
            await asyncio.to_thread(_write_atomic, upload, data)
            return await _harmony(_Item(0, upload, "audio", digest))
        except APIError as exc:
            if exc.message in ("Audio probe failed", "Audio decode failed"):
                raise ValidationError("The uploaded file has no decodable audio", detail=exc.detail) from exc
            raise
        finally:
            with suppress(OSError):
                os.remove(upload)


def _remember_png(key: tuple, png: bytes) -> None:
    global _png_memory_bytes
    budget = int(MEDIA_ANALYSIS_CACHE["spectrogram_memory_bytes"])
    if len(png) > budget or key in _png_memory:
        return
    _png_memory[key] = png
    _png_memory_bytes += len(png)
    while _png_memory_bytes > budget:
        _, old = _png_memory.popitem(last=False)
        _png_memory_bytes -= len(old)


def _png_response(data: bytes) -> Response:
    return Response(content=data, media_type="image/png",
                    headers={"Cache-Control": "private, max-age=3600", "Content-Encoding": "identity"})


@router.get("/images/{image_id}/audio/spectrogram.png")
async def get_audio_spectrogram(
    image_id: int,
    start: float = Query(D["start"], ge=0),
    end: Optional[float] = Query(D["end"], ge=0),
    width: int = Query(D["spectrogram_width"], ge=1, le=L["max_spectrogram_width"]),
    height: int = Query(D["spectrogram_height"], ge=1, le=L["max_spectrogram_height"]),
    scale: Literal["log", "linear"] = Query(D["spectrogram_scale"]),
    min_freq: float = Query(D["spectrogram_min_freq"], ge=0),
    max_freq: Optional[float] = Query(D["spectrogram_max_freq"], gt=0),
    db: Session = Depends(get_gallery_db),
):
    item = await _resolve(image_id, db)
    with _pinned(item.digest):
        source = await _open_source(item)
        meta = await _ensure_base_peaks(item, source)
        s0, s1 = _sample_range(meta, start, end)
        nyquist = meta["sample_rate"] / 2.0
        top = nyquist if max_freq is None else max_freq
        if top > nyquist:
            raise ValidationError("Invalid frequency range", detail=f"max_freq {top} exceeds Nyquist {nyquist}")
        if not min_freq < top:
            raise ValidationError("Invalid frequency range", detail=f"min_freq {min_freq} must be below max_freq {top}")
        if scale == "log" and min_freq <= 0:
            raise ValidationError("Invalid frequency range", detail="scale=log requires min_freq > 0")

        key = (item.digest, s0, s1, width, height, scale, float(min_freq), float(top))
        cached = _png_memory.get(key)
        if cached is not None:
            _png_memory.move_to_end(key)
            return _png_response(cached)
        default_top = nyquist if D["spectrogram_max_freq"] is None else float(D["spectrogram_max_freq"])
        persisted = (s0 == 0 and s1 == meta["frames"] and width == D["spectrogram_width"]
                     and height == D["spectrogram_height"] and scale == D["spectrogram_scale"]
                     and float(min_freq) == float(D["spectrogram_min_freq"]) and float(top) == default_top)
        disk_path = item.file(f"spectrogram_default.{_CACHE_VERSION}.png")

        def read_or_render() -> Tuple[bytes, bool]:
            if persisted and os.path.isfile(disk_path):
                with open(disk_path, "rb") as f:
                    return f.read(), False
            png = _decode_guard(lambda: audio_analysis.render_spectrogram(
                source, s0, s1, width, height, scale, float(min_freq), float(top)))
            if persisted:
                _write_atomic(disk_path, png)
            return png, persisted

        async with _single_flight(f"spectrogram:{key}"):
            data = _png_memory.get(key)
            if data is None:
                data, wrote = await asyncio.to_thread(read_or_render)
                _remember_png(key, data)
                if wrote:
                    await _account(item.digest)
    return _png_response(data)


def _audio_item(image_id: int, db: Session, what: str) -> GeneratedImage:
    image = db.query(GeneratedImage).filter(GeneratedImage.id == image_id).first()
    if image is None:
        raise NotFoundError("Image not found", detail=f"image_id: {image_id}")
    if _media_kind(image) != "audio":
        raise ValidationError(f"{what} is for audio items", detail=f"image_id: {image_id}")
    return image


def _edit_history(image: GeneratedImage, db: Session) -> dict:
    def find_parent(digest: str, before_id: int) -> Optional[GeneratedImage]:
        return (db.query(GeneratedImage)
                .filter(GeneratedImage.image_hash == digest, GeneratedImage.id < before_id)
                .order_by(GeneratedImage.id.desc()).first())

    return audio_edit_history.edit_history(image, find_parent)


@router.get("/images/{image_id}/audio/edit-history")
async def get_audio_edit_history(image_id: int, db: Session = Depends(get_gallery_db)):
    return _edit_history(_audio_item(image_id, db, "Edit history"), db)


_REPORT_MEMO_ENTRIES = 8
_report_memo: "OrderedDict[tuple, tuple]" = OrderedDict()


async def _audio_report(image_id: int, db: Session) -> tuple:
    """``(report, features, history)``; the last few stay in memory, keyed by file, lineage and declared key."""
    image = _audio_item(image_id, db, "The audio report")
    path = _media_path(image)
    if path is None or not os.path.isfile(path):
        raise NotFoundError("Media file not found", detail=f"image_id: {image_id}")
    history = _edit_history(image, db)
    params = audio_edit_history.record_parameters(image)
    metadata = params.get("ace_music_metadata") if isinstance(params.get("ace_music_metadata"), dict) else {}
    declared_text = metadata.get("keyscale")
    st = os.stat(path)
    key = (image_id, path, st.st_size, st.st_mtime_ns, json.dumps(history, sort_keys=True), declared_text)
    async with _single_flight(f"report:{image_id}"):
        if key in _report_memo:
            _report_memo.move_to_end(key)
            return _report_memo[key]
        try:
            report, feats = await asyncio.to_thread(audio_report.build_report, path, history,
                                                    params.get("ace_music_abc_text"))
        except (sf.LibsndfileError, RuntimeError, ValueError) as exc:
            raise ValidationError("The audio could not be analysed", detail=str(exc)) from exc
        declared = audio_report.parse_key(declared_text)
        estimated = audio_report.parse_key(report["key"]["global"]["key"])
        report = {"image_id": image_id, "generation_type": image.generation_type, "filename": image.filename,
                  **report,
                  "declared_key": {"key": declared_text, "source": "ace_music_plan",
                                   "matches_estimate": declared == estimated} if declared else None,
                  "edit_history": history}
        _report_memo[key] = (report, feats, history)
        while len(_report_memo) > _REPORT_MEMO_ENTRIES:
            _report_memo.popitem(last=False)
        return _report_memo[key]


@router.get("/images/{image_id}/audio/report")
async def get_audio_report(image_id: int, db: Session = Depends(get_gallery_db)):
    return (await _audio_report(image_id, db))[0]


@router.get("/images/{image_id}/audio/report.png")
async def get_audio_report_png(image_id: int, db: Session = Depends(get_gallery_db)):
    report, feats, history = await _audio_report(image_id, db)
    declared = report["declared_key"]
    title = (f"#{image_id} {report['generation_type']} {report['filename']} - {report['duration']:.2f} s - "
             f"estimated key {report['key']['global']['key']}"
             + (f" (declared {declared['key']})" if declared else ""))
    png = await asyncio.to_thread(audio_report.render_png, report, feats, history, title)
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})


def _scored_song(image_id: int, db: Session, what: str) -> tuple:
    """``(score text, alignment of its chords to the audio)`` of a gallery song with a stored ABC score."""
    image = _audio_item(image_id, db, what)
    text = audio_edit_history.record_parameters(image).get("ace_music_abc_text")
    if not text:
        raise ValidationError(f"{what} needs an ACE Music song with a stored ABC score",
                              detail=f"image_id {image_id} has none (songs written with ace_music_abc or a score have one)")
    path = _media_path(image)
    if path is None or not os.path.isfile(path):
        raise NotFoundError("Media file not found", detail=f"image_id: {image_id}")
    features = audio_report.features(audio_report.load_mono(path))
    return text, audio_report.score_alignment(features, abc_score.parse(text))


def _recorded_notes(data: bytes, start: Optional[float], end: Optional[float]) -> list:
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    first = int(max(0.0, start or 0.0) * rate)
    last = len(mono) if end is None else int(end * rate)
    if last - first < rate // 10:
        raise ValueError("The recording (after trimming) is shorter than 0.1 s")
    return pitch_track.notes(mono[first:last], rate)


@router.post("/images/{image_id}/audio/reference-score")
async def build_reference_score(
    image_id: int,
    at_sec: float = Form(...),
    mode: str = Form(ACE_MUSIC_REFERENCE_DEFAULTS["mode"]),
    level: str = Form(ACE_MUSIC_REFERENCE_DEFAULTS["level"]),
    transpose: bool = Form(ACE_MUSIC_REFERENCE_DEFAULTS["transpose"]),
    source_image_id: Optional[int] = Form(None),
    source_start_sec: Optional[float] = Form(None),
    source_end_sec: Optional[float] = Form(None),
    reference_audio: Optional[UploadFile] = File(None),
    reference_bpm: Optional[float] = Form(None),
    db: Session = Depends(get_gallery_db),
):
    return await _reference_score(image_id, at_sec, mode, level, transpose, source_image_id, source_start_sec,
                                  source_end_sec, reference_audio, reference_bpm, db)


@router.post("/audio/ace-music/reference-score")
async def build_reference_score_for_song(
    target_audio: UploadFile = File(...),
    at_sec: float = Form(...),
    mode: str = Form(ACE_MUSIC_REFERENCE_DEFAULTS["mode"]),
    level: str = Form(ACE_MUSIC_REFERENCE_DEFAULTS["level"]),
    transpose: bool = Form(ACE_MUSIC_REFERENCE_DEFAULTS["transpose"]),
    source_image_id: Optional[int] = Form(None),
    source_start_sec: Optional[float] = Form(None),
    source_end_sec: Optional[float] = Form(None),
    reference_audio: Optional[UploadFile] = File(None),
    reference_bpm: Optional[float] = Form(None),
    db: Session = Depends(get_gallery_db),
):
    """The same with the song sent as its file, matched to the gallery by content hash (as ACE Music edits are)."""
    from utils.image_utils import calculate_bytes_hash
    _check_reference_request(mode, level, source_image_id, reference_audio, (at_sec, source_start_sec, source_end_sec))
    digest = calculate_bytes_hash(await target_audio.read())
    row = (db.query(GeneratedImage).filter(GeneratedImage.image_hash == digest)
           .filter(GeneratedImage.generation_type.in_(["txt2aud", "outpaint_aud", "repaint"]))
           .order_by(GeneratedImage.created_at.asc()).first())
    if row is None:
        raise ValidationError("The song is not in the gallery",
                              detail="Send an ACE Music song from the gallery; a re-encoded copy cannot be matched")
    return await _reference_score(row.id, at_sec, mode, level, transpose, source_image_id, source_start_sec,
                                  source_end_sec, reference_audio, reference_bpm, db)


def _check_reference_request(mode, level, source_image_id, reference_audio, seconds) -> None:
    if (source_image_id is None) == (reference_audio is None):
        raise ValidationError("Give either source_image_id or reference_audio")
    if any(value is not None and not (math.isfinite(value) and value >= 0) for value in seconds):
        raise ValidationError("at_sec, source_start_sec and source_end_sec must be finite seconds >= 0")
    try:
        ace_music_reference.check(mode, level, recorded=reference_audio is not None)
    except ValueError as exc:
        raise ValidationError("Invalid reference request", detail=str(exc)) from exc


async def _reference_score(image_id, at_sec, mode, level, transpose, source_image_id, source_start_sec,
                           source_end_sec, reference_audio, reference_bpm, db):
    _check_reference_request(mode, level, source_image_id, reference_audio, (at_sec, source_start_sec, source_end_sec))
    kwargs = {"mode": mode, "level": level, "transpose": transpose}
    try:
        target_text, target_alignment = await asyncio.to_thread(_scored_song, image_id, db, "The reference target")
        if source_image_id is not None:
            source_text, source_alignment = await asyncio.to_thread(_scored_song, source_image_id, db,
                                                                   "The reference source")
            kwargs.update(source_text=source_text, source_alignment=source_alignment,
                          source_start_sec=source_start_sec or 0.0, source_end_sec=source_end_sec)
        else:
            data = await reference_audio.read()
            if reference_bpm is not None and not 20 <= reference_bpm <= 400:
                raise ValueError("reference_bpm must be from 20 to 400")
            kwargs.update(notes=await asyncio.to_thread(_recorded_notes, data, source_start_sec, source_end_sec),
                          notes_bpm=reference_bpm)
        result = await asyncio.to_thread(ace_music_reference.build, target_text, target_alignment, at_sec, **kwargs)
    except (ValueError, sf.LibsndfileError) as exc:
        raise ValidationError("The reference score could not be built", detail=str(exc)) from exc
    return {"image_id": image_id, "source_image_id": source_image_id, **result}


def media_cache_digest(image: GeneratedImage) -> Optional[str]:
    """The cache key of a gallery row, if known without hashing; call before its file is removed."""
    try:
        digest = _valid_digest(image.image_hash)
        if digest is not None:
            return digest
        path = _media_path(image)
        st = os.stat(path) if path else None
        if st is None:
            return None
        with _hash_memo_lock:
            return _hash_memo.get((path, st.st_size, st.st_mtime_ns))
    except Exception:
        return None


def forget_media_cache(db: Session, digest: Optional[str]) -> None:
    """Best effort after a gallery row is deleted: drop the cache unless another row has the same file hash."""
    try:
        if digest is None or digest in _pins:
            return
        if db.query(GeneratedImage).filter(GeneratedImage.image_hash == digest).count():
            return
        _remove_digest(digest)
    except Exception as exc:
        print(f"[MediaAnalysis] cache cleanup after delete skipped: {exc}")
