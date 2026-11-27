"""
Online Danbooru augmentation for IMAGE-GENERATION training (LoRA / Full FT).

This is the diffusion-side counterpart of the tagger's Danbooru augmentation.
Unlike the tagger — which has a fixed classification head and therefore grows
its vocabulary — image-generation conditioning accepts arbitrary text, so there
is NO vocabulary expansion here.  The mechanism reduces to: fetch extra training
images from Danbooru (by user-supplied static queries and/or auto-detected
under-represented tags) and feed them into training as ordinary samples.

Design (efficiency):
  - A background thread does only CPU/IO work: query selection, API fetch,
    in-memory image download, decode, and caption construction.  It never
    touches the GPU (the VAE / text-encoder are owned by the training thread
    and, in swap modes, are off-GPU during training).
  - Collected items are kept fully IN MEMORY as COMPRESSED bytes (no disk
    writes, no full-resolution decode held in the buffer).  The buffer is
    bounded; the training loop decodes one image at a time at encode time and
    frees the bytes immediately after, so CPU RAM stays bounded to roughly
    buffer_size compressed images (a few MB each).  VRAM is unaffected.
  - The training loop splices full same-bucket Danbooru batches into the
    epoch's batch list every N base batches (interrupt-batch injection).  Their
    latents/embeddings are encoded by the existing swap-buffer refill cycle
    (when VAE/TE are already resident on GPU), so no per-step encoder swap is
    incurred.

The two query paths:
  - static     : user-supplied Danbooru tag queries (newline separated).
  - deficiency : tags that are under-represented in the training dataset,
                 auto-detected from the dataset caption tag-frequency histogram
                 (and/or a user-supplied explicit list).  No per-tag F1 (there
                 is no such metric in diffusion training) — purely data-balance.
"""

from __future__ import annotations

import io
import json
import math
import os
import queue
import random
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from core.tagger.danbooru_client import DanbooruClient, _RATING_MAP


# Danbooru tag category codes
_CAT_GENERAL = 0
_CAT_ARTIST = 1
_CAT_COPYRIGHT = 3
_CAT_CHARACTER = 4
_CAT_META = 5

# Per-category source field on a post dict, in the order they are emitted into
# the constructed caption (general → character → copyright → artist → meta).
_CAPTION_CATEGORY_FIELDS: Tuple[Tuple[int, str], ...] = (
    (_CAT_GENERAL, "tag_string_general"),
    (_CAT_CHARACTER, "tag_string_character"),
    (_CAT_COPYRIGHT, "tag_string_copyright"),
    (_CAT_ARTIST, "tag_string_artist"),
    (_CAT_META, "tag_string_meta"),
)

# Danbooru category code → dataset-convention category NAME (matches the names
# used in tag_data / caption_config so per-category shuffle/dropout lines up).
_CATEGORY_CODE_TO_NAME: Dict[int, str] = {
    _CAT_GENERAL: "General",
    _CAT_ARTIST: "Artist",
    _CAT_COPYRIGHT: "Copyright",
    _CAT_CHARACTER: "Character",
    _CAT_META: "Meta",
}

_ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}


def _normalize_for_count(tag: str) -> str:
    """Lowercase + underscores→spaces, mirroring the tagger's normalize_tag so
    dataset-caption tags and Danbooru tags compare consistently."""
    return tag.strip().lower().replace("_", " ")



class DatasetTagFrequencyAnalyzer:
    """Build a tag-frequency histogram from the training dataset captions and
    surface under-represented tags as Danbooru collection queries.

    Deficiency for image-gen is defined by DATASET FREQUENCY (how many training
    images carry the tag), not by any model-quality metric.  Tags appearing in
    fewer than ``min_count`` images — capped to the ``top_k`` rarest — are
    returned as queries so augmentation can rebalance the data.
    """

    def __init__(self) -> None:
        self._counts: Dict[str, int] = {}

    def add_caption_tags(self, tags: Sequence[str]) -> None:
        """Accumulate one image's tags (deduplicated within the image)."""
        seen = set()
        for t in tags:
            n = _normalize_for_count(t)
            if not n or n in seen:
                continue
            seen.add(n)
            self._counts[n] = self._counts.get(n, 0) + 1

    @property
    def total_unique_tags(self) -> int:
        return len(self._counts)

    def deficient_queries(
        self,
        min_count: int,
        top_k: int,
        exclude_substrings: Sequence[str] = ("rating:", "score:"),
    ) -> List[str]:
        """Return Danbooru queries (underscored tag names) for tags whose image
        count is below ``min_count``, the rarest ``top_k`` first.

        Tags are emitted in ascending count order so the most-deficient tags are
        prioritised by the caller's pagination budget.
        """
        cand = [
            (tag, c)
            for tag, c in self._counts.items()
            if c < min_count
            and not any(sub in tag for sub in exclude_substrings)
        ]
        cand.sort(key=lambda x: x[1])  # rarest first
        if top_k > 0:
            cand = cand[:top_k]
        # Danbooru queries use underscores for spaces
        return [tag.replace(" ", "_") for tag, _c in cand]



class _ReadyItem:
    """One collected image ready for injection.  Holds the COMPRESSED image
    bytes (not a decoded PIL) so the buffer stays bounded to a few MB/image;
    the training loop decodes lazily, one at a time, at encode time.

    ``tag_data`` is the per-category tag list (``[{"tag","category"}]``); the
    final caption string is built per-epoch in the training loop so the same
    shuffle / dropout the dataset uses can be applied.  ``tags`` is the flat
    name list kept only for metrics display."""

    __slots__ = ("post_id", "image_bytes", "tag_data", "bucket_w", "bucket_h", "tags")

    def __init__(self, post_id: int, image_bytes: bytes, tag_data: List[Dict[str, str]],
                 bucket_w: int, bucket_h: int, tags: List[str]) -> None:
        self.post_id = post_id
        self.image_bytes = image_bytes
        self.tag_data = tag_data
        self.bucket_w = bucket_w
        self.bucket_h = bucket_h
        self.tags = tags


def caption_processing_config(config):
    from api.param_defaults import TRAINING_DEFAULTS as D
    def option(key):return config.get(key,D[key])
    keep=max(int(option('danbooru_aug_keep_tokens')),int(option('danbooru_aug_tag_dropout_keep_first_n')))
    return dict(caption_dropout_rate=float(option('danbooru_aug_caption_dropout_rate')),
        keep_tokens=int(option('danbooru_aug_keep_tokens')),shuffle_tokens=bool(option('danbooru_aug_shuffle_tags')),
        shuffle_per_epoch=True,shuffle_keep_first_n=int(option('danbooru_aug_shuffle_keep_first_n')),
        shuffle_tag_groups=['General','Character','Copyright','Artist','Meta'],shuffle_groups_together=False,
        exclude_person_count_from_shuffle=True,tag_dropout_rate=float(option('danbooru_aug_tag_dropout_rate')),
        tag_dropout_per_epoch=True,tag_dropout_keep_first_n=keep,tag_dropout_category_rates={},
        tag_dropout_exclude_person_count=True,category_order=['Rating','General','Character','Copyright','Artist','Meta'])


class DanbooruImageCollector:
    """Background-threaded Danbooru image collector for diffusion training.

    Produces decoded, bucket-assigned PIL images grouped by bucket so the
    training loop can drain full same-bucket batches (collate-compatible).
    """

    def __init__(
        self,
        *,
        static_queries: List[str],
        deficiency_queries: Optional[List[str]] = None,
        bucket_resolutions: Sequence[Tuple[int, int]],
        weight_static: float = 1.0,
        weight_deficiency: float = 1.0,
        min_score: int = 0,
        max_posts_per_query: int = 200,
        api_interval: float = 1.4,
        dl_speed_kbps: int = 500,
        buffer_size: int = 64,
        include_rating_tag: bool = False,
        max_caption_tags: int = 0,
        quality_tag_enable: bool = False,
        quality_tag_thresholds: str = "",
        quality_tag_attach_negative: bool = False,
        control_dir: Optional[str] = None,
        query_rng: Optional[random.Random] = None,
    ) -> None:
        self._query_rng = random if query_rng is None else query_rng
        # Manual-resume control channel ({control_dir}/danbooru_control.json).
        self._control_dir = control_dir
        self._control_seen_mtime = 0.0
        self._static_queries = [q.strip() for q in static_queries if q.strip()]
        self._deficiency_queries = [q.strip() for q in (deficiency_queries or []) if q.strip()]
        self._bucket_resolutions = list(bucket_resolutions) or [(1024, 1024)]
        self._weight_static = max(0.0, float(weight_static))
        self._weight_deficiency = max(0.0, float(weight_deficiency))
        self._min_score = int(min_score)
        self._max_posts_per_query = max(1, int(max_posts_per_query))
        self._buffer_size = max(1, int(buffer_size))
        self._include_rating_tag = bool(include_rating_tag)
        self._max_caption_tags = max(0, int(max_caption_tags))
        # Score-based quality tag (appended to the injected caption when enabled).
        self._quality_tag_enable = bool(quality_tag_enable)
        self._quality_tag_attach_negative = bool(quality_tag_attach_negative)
        if self._quality_tag_enable:
            from core.tagger.quality_score import parse_quality_thresholds
            self._quality_thresholds = parse_quality_thresholds(quality_tag_thresholds or "")
        else:
            self._quality_thresholds = None

        self._client = DanbooruClient(api_interval=api_interval, dl_speed_kbps=dl_speed_kbps)

        # Ready items grouped by bucket key "WxH" → deque of _ReadyItem.
        self._lock = threading.Lock()
        self._buckets: Dict[str, deque] = {}
        self._ready_count = 0

        # Per-query pagination state and per-epoch dedup.
        self._query_pages: Dict[str, int] = {}
        self._query_post_counts: Dict[str, int] = {}
        self._cycle_generation = 0
        self._cycle_lock = threading.Lock()
        self._downloaded_ids: set = set()
        self._exhausted_queries: set = set()

        # Metrics
        self._metrics_lock = threading.Lock()
        self._total_collected = 0
        self._total_injected_batches = 0
        self._buffer_starvation = 0
        self._tag_freq: Dict[str, int] = {}
        self._static_collected = 0
        self._deficiency_collected = 0
        self._recent_posts: deque = deque(maxlen=100)

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None


    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, name="DanbooruImageCollector", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def reset_download_cycle(self) -> None:
        """Begin a new collection cycle (called at each epoch boundary) so every
        query may collect again this epoch (mirrors the base dataset re-reading
        each image once per epoch)."""
        with self._cycle_lock:
            self._downloaded_ids.clear()
            self._exhausted_queries.clear()
            self._query_pages.clear()
            self._query_post_counts.clear()
            self._cycle_generation += 1

    def update_deficiency_queries(self, queries: List[str]) -> None:
        """Replace the auto-detected deficiency query list (thread-safe)."""
        with self._cycle_lock:
            self._deficiency_queries = [q.strip() for q in queries if q.strip()]


    def has_full_batch(self, n: int) -> bool:
        with self._lock:
            return any(len(dq) >= n for dq in self._buckets.values())

    def drain_batch(self, n: int) -> Optional[List[_ReadyItem]]:
        """Return ``n`` ready items from a SINGLE bucket (all-or-nothing), or
        None if no bucket currently holds ``n`` items.  Picking from one bucket
        guarantees the injected batch is collate-compatible (uniform latent
        shape)."""
        with self._lock:
            # Prefer the fullest bucket to keep memory turning over.
            best_key = None
            best_len = 0
            for key, dq in self._buckets.items():
                if len(dq) >= n and len(dq) > best_len:
                    best_key = key
                    best_len = len(dq)
            if best_key is None:
                with self._metrics_lock:
                    self._buffer_starvation += 1
                return None
            dq = self._buckets[best_key]
            items = [dq.popleft() for _ in range(n)]
            self._ready_count -= n
        with self._metrics_lock:
            self._total_injected_batches += 1
        return items

    def get_metrics(self) -> Dict[str, Any]:
        from core.tagger.download_speed_monitor import get_speed_monitor
        _speed_metrics = get_speed_monitor().metrics()
        with self._lock:
            buffer_current = self._ready_count
            bucket_dist = {k: len(v) for k, v in self._buckets.items()}
        with self._metrics_lock:
            top_tags = sorted(self._tag_freq.items(), key=lambda x: -x[1])[:100]
            return {
                "enabled": True,
                "total_collected": self._total_collected,
                "total_injected_batches": self._total_injected_batches,
                "buffer_starvation_count": self._buffer_starvation,
                "buffer_capacity": self._buffer_size,
                "buffer_current": buffer_current,
                "unique_tags_seen": len(self._tag_freq),
                "static_collected": self._static_collected,
                "deficiency_collected": self._deficiency_collected,
                "deficiency_query_count": len(self._deficiency_queries),
                "bucket_distribution": bucket_dist,
                "top_tags": [{"tag": t, "count": c} for t, c in top_tags],
                "recent_posts": list(self._recent_posts),
                **_speed_metrics,
            }


    def _pick_path(self) -> Optional[str]:
        """Weighted random choice of collection path among those with at least
        one non-exhausted query.  Returns 'static' / 'deficiency' / None."""
        with self._cycle_lock:
            static_avail = any(q not in self._exhausted_queries for q in self._static_queries)
            defic_avail = any(q not in self._exhausted_queries for q in self._deficiency_queries)
        paths: List[Tuple[str, float]] = []
        if static_avail and self._weight_static > 0:
            paths.append(("static", self._weight_static))
        if defic_avail and self._weight_deficiency > 0:
            paths.append(("deficiency", self._weight_deficiency))
        if not paths:
            return None
        total = sum(w for _, w in paths)
        r = self._query_rng.random() * total
        upto = 0.0
        for name, w in paths:
            upto += w
            if r <= upto:
                return name
        return paths[-1][0]

    def _pick_query(self, path: str) -> Optional[str]:
        with self._cycle_lock:
            pool = self._static_queries if path == "static" else list(self._deficiency_queries)
            avail = [q for q in pool if q not in self._exhausted_queries]
        if not avail:
            return None
        return self._query_rng.choice(avail)

    def _check_resume_control(self, monitor) -> None:
        """Honor a manual resume written to ``{control_dir}/danbooru_control.json``
        (cross-process channel used by the API resume endpoint)."""
        if not self._control_dir:
            return
        try:
            path = os.path.join(self._control_dir, "danbooru_control.json")
            if not os.path.isfile(path):
                return
            mt = os.path.getmtime(path)
            if mt <= self._control_seen_mtime:
                return
            self._control_seen_mtime = mt
            with open(path, "r", encoding="utf-8") as f:
                ctl = json.load(f)
            if ctl.get("resume_requested_at"):
                monitor.request_resume()
        except Exception:
            pass

    def _worker(self) -> None:
        from core.tagger.download_speed_monitor import get_speed_monitor
        _speed_mon = get_speed_monitor()
        while not self._stop.is_set():
            # Speed-degradation cooldown (Danbooru throttle/ban avoidance): pause
            # all collection until it expires or a manual resume arrives via the
            # control file. Training continues on the local dataset meanwhile.
            if _speed_mon.is_in_cooldown():
                self._check_resume_control(_speed_mon)
                if _speed_mon.is_in_cooldown():
                    if self._stop.wait(5.0):
                        break
                    continue

            # Back off when the buffer is full — keep memory bounded.
            with self._lock:
                full = self._ready_count >= self._buffer_size
            if full:
                if self._stop.wait(0.5):
                    break
                continue

            path = self._pick_path()
            if path is None:
                # Nothing left to collect this cycle; idle until reset.
                if self._stop.wait(1.0):
                    break
                continue

            query = self._pick_query(path)
            if query is None:
                continue

            try:
                self._collect_one_page(path, query)
            except Exception as exc:  # noqa: BLE001 — never let the worker die
                print(f"[DanbooruImageCollector] collect error for {query!r}: {exc}")
                if self._stop.wait(1.0):
                    break

    def _collect_one_page(self, path: str, query: str) -> None:
        with self._cycle_lock:
            page=self._query_pages.get(query,1);generation=self._cycle_generation
            remaining=self._max_posts_per_query-self._query_post_counts.get(query,0)
            if remaining<=0:
                self._exhausted_queries.add(query);return
        posts=self._client.fetch_posts(query,page=page,min_score=self._min_score)
        with self._cycle_lock:
            if generation!=self._cycle_generation:return
            selected=posts[:remaining]
            self._query_post_counts[query]=self._query_post_counts.get(query,0)+len(selected)
            self._query_pages[query]=page+1
            if not posts or self._query_post_counts[query]>=self._max_posts_per_query:
                self._exhausted_queries.add(query)
        for post in selected:
            if self._stop.is_set():return
            with self._lock:
                if self._ready_count>=self._buffer_size:return
            pid=post.get('id')
            if pid is None:continue
            with self._cycle_lock:
                if generation!=self._cycle_generation:return
                if pid in self._downloaded_ids:continue
                self._downloaded_ids.add(pid)
            item=self._process_post(post)
            if item is None:continue
            key=f'{item.bucket_w}x{item.bucket_h}'
            with self._cycle_lock:
                if generation!=self._cycle_generation:return
                with self._lock:
                    self._buckets.setdefault(key,deque()).append(item);self._ready_count+=1
            with self._metrics_lock:
                self._total_collected+=1
                if path=='static':self._static_collected+=1
                else:self._deficiency_collected+=1
                for tag in item.tags:
                    tag=_normalize_for_count(tag)
                    if tag:self._tag_freq[tag]=self._tag_freq.get(tag,0)+1
                self._recent_posts.append(dict(post_id=pid,tag_count=len(item.tags),tags=item.tags[:20],path=path))

    def _process_post(self, post: dict) -> Optional[_ReadyItem]:
        file_ext = (post.get("file_ext") or "").lower()
        if file_ext not in _ALLOWED_EXTENSIONS:
            return None
        result = self._client.download_inmemory(post)
        if result is None:
            return None
        img_bytes, _ext, _flat_tags = result
        # Header-only size read (no full pixel decode) so the buffer holds only
        # the compressed bytes — keeps CPU RAM bounded.  Full decode + any mode
        # conversion happens later in the training loop (same as a normal
        # on-disk image), one image at a time.
        try:
            with Image.open(io.BytesIO(img_bytes)) as _im:
                w, h = _im.size
        except (OSError, Image.DecompressionBombError) as exc:
            print(f"[DanbooruImageCollector] header read error (post {post.get('id')}): {exc}")
            return None
        if not w or not h:
            return None

        bucket_w, bucket_h = self._assign_bucket(int(w), int(h))
        tag_data, tags = self._build_tag_data(post)
        return _ReadyItem(
            post_id=int(post.get("id")),
            image_bytes=img_bytes,
            tag_data=tag_data,
            bucket_w=bucket_w,
            bucket_h=bucket_h,
            tags=tags,
        )

    def _assign_bucket(self, w: int, h: int) -> Tuple[int, int]:
        """Pick the configured bucket whose aspect ratio is closest to the
        image.  The actual resize/crop happens later in encode_image()."""
        if h <= 0 or w <= 0:
            return self._bucket_resolutions[0]
        ar = w / h
        best = self._bucket_resolutions[0]
        best_d = float("inf")
        for (bw, bh) in self._bucket_resolutions:
            if bh <= 0:
                continue
            d = abs(math.log((bw / bh) / ar))
            if d < best_d:
                best_d = d
                best = (bw, bh)
        return best

    def _build_tag_data(self, post: dict) -> Tuple[List[Dict[str, str]], List[str]]:
        """Build the per-category tag_data list ([{"tag","category"}]) from the
        post's tag_string_<category> fields, plus the flat name list (metrics).

        Category names match the dataset convention (General/Character/
        Copyright/Artist/Meta/Rating) so the training loop can run the same
        per-category shuffle / dropout via process_caption_with_tag_data().
        """
        return post_tag_data(post, include_rating=self._include_rating_tag, max_tags=self._max_caption_tags,
                             quality_thresholds=self._quality_thresholds if self._quality_tag_enable else None,
                             quality_attach_negative=self._quality_tag_attach_negative)


def cache_root(config) -> Optional[str]:
    """Configured Danbooru image cache root, or None for the run-directory default."""
    from api.param_defaults import TRAINING_DEFAULTS as D
    value = config.get("danbooru_cache_dir", D["danbooru_cache_dir"])
    if not isinstance(value, str):
        raise ValueError("danbooru_cache_dir must be a string")
    return value or None


def fetch_post_bytes(post_id: int, *, api_interval: float, dl_speed_kbps: int) -> Optional[bytes]:
    """Original file bytes of a Danbooru post, or None when the post or its file is unavailable."""
    from core.tagger.danbooru_client import DanbooruClient
    client = DanbooruClient(api_interval=api_interval, dl_speed_kbps=dl_speed_kbps)
    post = next((p for p in client.fetch_posts(f"id:{int(post_id)}") if int(p.get("id", -1)) == int(post_id)), None)
    if post is None:
        return None
    got = client.download_inmemory(post)
    return got[0] if got else None


def caption_tag_options(config) -> Dict[str, Any]:
    """post_tag_data() keyword arguments from the danbooru_aug_* caption keys."""
    from api.param_defaults import TRAINING_DEFAULTS as D
    def option(key): return config.get(key, D[key])
    thresholds = None
    if option("danbooru_quality_tag_enable"):
        from core.tagger.quality_score import parse_quality_thresholds
        thresholds = parse_quality_thresholds(option("danbooru_quality_tag_thresholds") or "")
    return dict(include_rating=bool(option("danbooru_aug_include_rating_tag")),
                max_tags=max(0, int(option("danbooru_aug_max_caption_tags"))),
                quality_thresholds=thresholds,
                quality_attach_negative=bool(option("danbooru_quality_tag_attach_negative")))


def post_tag_data(post: dict, *, include_rating: bool, max_tags: int, quality_thresholds,
                  quality_attach_negative: bool) -> Tuple[List[Dict[str, str]], List[str]]:
    """Per-category tag_data ([{"tag","category"}]) and the flat name list of a post.

    Category names match the dataset convention (General/Character/Copyright/
    Artist/Meta/Rating) so process_caption_with_tag_data() applies the same
    per-category shuffle / dropout. ``quality_thresholds`` None disables the
    score-derived quality tag.
    """
    tag_data: List[Dict[str, str]] = []
    flat: List[str] = []
    if include_rating:
        rating_short = post.get("rating")
        if rating_short in _RATING_MAP:
            _r = _RATING_MAP[rating_short]
            tag_data.append({"tag": _r, "category": "Rating"})
            flat.append(_r)
    for cat_code, field in _CAPTION_CATEGORY_FIELDS:
        cname = _CATEGORY_CODE_TO_NAME.get(cat_code, "General")
        for tok in (post.get(field) or "").split():
            t = tok.replace("_", " ")
            tag_data.append({"tag": t, "category": cname})
            flat.append(t)
    if max_tags > 0 and len(tag_data) > max_tags:
        tag_data = tag_data[:max_tags]
        flat = flat[:max_tags]
    # Append quality after the caption cap and outside the shuffle groups.
    if quality_thresholds is not None:
        from core.tagger.quality_score import score_to_quality_tag
        qtag = score_to_quality_tag(post.get("score"), thresholds=quality_thresholds,
                                    attach_negative=quality_attach_negative)
        if qtag:
            tag_data.append({"tag": qtag, "category": "Quality"})
            flat.append(qtag)
    return tag_data, flat
