"""Per-run booru supplement for concepts with too few dataset images.

The journal is the authoritative, append-only record of accepted posts: one JSON
line per post in <output_dir>/concept_supplement/entries.jsonl, with the per-concept
summary in journal.json and the source tag listing in popularity.json, so each
write stays small however large the journal grows. Training streams entries into
the running epoch (``concept_append``) and records the position it consumed in the
run's history DB (``read_stream``) and the entries it finished in retired.jsonl. Image files live in a
disposable cache: missing ones are re-downloaded and md5-verified unless retired,
and retired ones are deleted (evicted.jsonl) when the cache reaches its cap.
Concept injections keep their posts in inject.jsonl, under the same cache and cap.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Iterable

from api.param_defaults import TRAINING_DEFAULTS

FORMAT = "concept-supplement-v2"
DATASET_ID = "concept_supplement"
_ALLOWED_EXT = {"jpg", "jpeg", "png", "webp"}
_RATINGS = {"g", "s", "q", "e"}
# Danbooru tag category codes; model, rating and quality have no Danbooru tag category.
SOURCE_CATEGORIES = {"general": 0, "artist": 1, "copyright": 3, "character": 4, "meta": 5}
_HEARTBEAT_STALE_SECONDS = 120
_MD5_STEM = re.compile(r"^[0-9a-f]{32}$")
_PIXIV_STEM = re.compile(r"^(\d+)_p\d+$")
_DIGIT_STEM = re.compile(r"^\d+$")
# Caption fields kept verbatim so captions follow the caption settings at training time.
_POST_FIELDS = ("tag_string_general", "tag_string_character", "tag_string_copyright",
                "tag_string_artist", "tag_string_meta", "rating", "score")
# Dataset caption_processing keys that apply to supplement captions (no caption types:
# entries carry one tags caption).
CAPTION_KEYS = ("normalize_tags", "category_order", "caption_dropout_rate", "token_dropout_rate", "keep_tokens",
                "shuffle_tokens", "shuffle_per_epoch", "shuffle_keep_first_n", "shuffle_tag_groups",
                "shuffle_groups_together", "tag_group_dir", "exclude_person_count_from_shuffle", "tag_dropout_rate",
                "tag_dropout_per_epoch", "tag_dropout_keep_first_n", "tag_dropout_category_rates",
                "tag_dropout_exclude_person_count")
QUALITY_TAG_MODES = ("off", "score")


def settings(train_config: dict) -> dict | None:
    """Validated supplement settings, or None when disabled or without concept order."""
    raw = train_config.get("concept_supplement")
    concept = train_config.get("concept_batch_order") or {}
    if not isinstance(raw, dict) or not raw.get("enabled") or not concept.get("enabled"):
        return None
    defaults = TRAINING_DEFAULTS["concept_supplement"]
    unknown = set(raw) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown concept_supplement fields: {sorted(unknown)}")
    cfg = {**defaults, **raw}
    for key, low in (("target_count", 1), ("min_dataset_count", 0), ("min_source_posts", 0),
                     ("max_concepts", 0), ("max_pages_per_concept", 1), ("dl_speed_kbps", 0),
                     ("refresh_posts_per_concept", 0), ("pending_limit", 1), ("insert_horizon_batches", 1)):
        if type(cfg[key]) is not int or cfg[key] < low:
            raise ValueError(f"concept_supplement.{key} must be an integer >= {low}")
    for key in ("max_cache_gb", "api_interval"):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"concept_supplement.{key} must be a positive number")
    share = cfg["refresh_download_share"]
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not math.isfinite(share) or not 0 <= share <= 1:
        raise ValueError("concept_supplement.refresh_download_share must be a number in [0, 1]")
    share = cfg["stream_share"]
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not math.isfinite(share) or not 0 < share < 1:
        raise ValueError("concept_supplement.stream_share must be a number in (0, 1)")
    if not cfg["ratings"] or not set(cfg["ratings"]) <= _RATINGS:
        raise ValueError("concept_supplement.ratings must be a nonempty subset of g/s/q/e")
    if cfg["sources"] != ["danbooru"]:
        raise ValueError("concept_supplement.sources currently supports only ['danbooru']")
    for key in ("manual_concepts", "exclude_concepts", "exclude_tags"):
        if not isinstance(cfg[key], list) or not all(isinstance(x, str) for x in cfg[key]):
            raise ValueError(f"concept_supplement.{key} must be a list of strings")
    if type(cfg["build_during_training"]) is not bool:
        raise ValueError("concept_supplement.build_during_training must be a boolean")
    captions = cfg["caption_processing"]
    if not isinstance(captions, dict) or set(captions) - set(CAPTION_KEYS):
        raise ValueError(f"concept_supplement.caption_processing accepts only {', '.join(CAPTION_KEYS)}")
    if cfg["quality_tag_mode"] not in QUALITY_TAG_MODES:
        raise ValueError(f"concept_supplement.quality_tag_mode must be one of {', '.join(QUALITY_TAG_MODES)}")
    if not isinstance(cfg["quality_tag_thresholds"], str) or type(cfg["quality_tag_attach_negative"]) is not bool:
        raise ValueError("concept_supplement.quality_tag_thresholds must be a string and "
                         "quality_tag_attach_negative a boolean")
    from core.training.danbooru_image_augment import cache_root
    category = concept.get("category", TRAINING_DEFAULTS["concept_batch_order"]["category"])
    if category not in SOURCE_CATEGORIES:
        raise ValueError(f"concept_supplement supports categories {', '.join(SOURCE_CATEGORIES)}; "
                         f"Danbooru has no {category} tag category")
    refresh_pool = (concept.get("refresh_mode") == "on" and cfg["refresh_posts_per_concept"] > 0
                    and cfg["refresh_download_share"] > 0)
    return {**cfg, "category": category, "cache_root": cache_root(train_config), "refresh_pool": refresh_pool,
            "concept_include": list(concept.get("include") or []),
            "concept_exclude": list(concept.get("exclude") or [])}


def caption_config(cfg: dict) -> dict:
    """Caption processing of supplement entries; empty settings mean the dataset default."""
    from core.training.caption_processor import get_default_caption_processing_config
    return dict(cfg["caption_processing"]) or get_default_caption_processing_config()


def _tag_options(cfg: dict, train_config: dict) -> dict:
    """post_tag_data() options: rating and caption cap from danbooru_aug_*, quality from the supplement's own mode."""
    from core.training.danbooru_image_augment import caption_tag_options
    options = caption_tag_options(train_config)
    thresholds = None
    if cfg["quality_tag_mode"] == "score":
        from core.tagger.quality_score import parse_quality_thresholds
        thresholds = parse_quality_thresholds(cfg["quality_tag_thresholds"])
    return {**options, "quality_thresholds": thresholds,
            "quality_attach_negative": cfg["quality_tag_attach_negative"]}


def store_dir(output_dir) -> Path:
    return Path(output_dir) / "concept_supplement"


def cache_dir(output_dir, cfg) -> Path:
    """Shared across runs under danbooru_cache_dir: files are named by post id and md5-checked."""
    return Path(cfg["cache_root"]) / "concept_supplement" if cfg["cache_root"] else store_dir(output_dir) / "cache"


def _name(value: str) -> str:
    from .concept_matching import concept_name
    return concept_name(value)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _replace(tmp: Path, path: Path) -> None:
    # Windows refuses the replace while a reader (the status endpoint) has the target open.
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1 * (attempt + 1))


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    _replace(tmp, path)


def _read_entries(path: Path, *, repair: bool = False) -> list[dict]:
    """Entries of the append-only log up to the first incomplete line.

    Only the builder holding the lock repairs: it drops a line cut short by a crash.
    Other readers may see a line still being written and must leave it alone.
    """
    if not path.exists():
        return []
    raw = path.read_bytes()
    entries, good = [], 0
    for line in raw.split(b"\n")[:-1]:
        if line.strip():
            try:
                entries.append(json.loads(line))
            except ValueError:
                break
        good += len(line) + 1
    if repair and good < len(raw):
        with path.open("r+b") as stream:
            stream.truncate(good)
    return entries


def load_journal(output_dir, *, repair: bool = False) -> dict:
    root = store_dir(output_dir)
    path = root / "journal.json"
    data = {"format": FORMAT, "concepts": {}}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"Unsupported concept supplement journal: {path}")
    data["entries"] = _read_entries(root / "entries.jsonl", repair=repair)
    popularity = root / "popularity.json"
    data["popularity"] = json.loads(popularity.read_text(encoding="utf-8")) if popularity.exists() else None
    return _canonical_names(data)


def _canonical_names(data: dict) -> dict:
    """Concept keys in their current form; earlier journals stored unescaped parentheses.

    Two rows of one concept keep the later one; listings keep the larger post count.
    """
    rows = {}
    for name, row in sorted(data.get("concepts", {}).items(), key=lambda pair: str(pair[1].get("updated_at", ""))):
        rows[_name(name)] = row
    data["concepts"] = rows
    for entry in data["entries"]:
        entry["concepts"] = sorted({_name(name) for name in entry.get("concepts", ())})
    if data.get("popularity") and isinstance(data["popularity"].get("tags"), dict):
        tags = {}
        for name, count in data["popularity"]["tags"].items():
            key = _name(name)
            tags[key] = max(count, tags.get(key, 0))
        data["popularity"]["tags"] = tags
    return data


def save_journal(output_dir, journal: dict) -> None:
    """Writes the summary only; entries are appended one by one and the listing is stored once."""
    _atomic_json(store_dir(output_dir) / "journal.json",
                 {k: v for k, v in journal.items() if k not in ("entries", "popularity")})


def save_popularity(output_dir, popularity: dict) -> None:
    _atomic_json(store_dir(output_dir) / "popularity.json", popularity)


STREAM_DOC = "concept_stream"


def _read_stream_file(output_dir) -> dict:
    path = store_dir(output_dir) / "stream.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def read_stream(output_dir, run_id: int | None) -> dict:
    """Trainer-written stream position: ``consumed`` (journal position fed to training) and ``epoch_start``.

    Kept in the run's history DB; stream.json is read only until the DB holds the document
    (runs that streamed before the move) and serves runs without an id.
    """
    if run_id is None:
        return _read_stream_file(output_dir)
    from core.training.status_store import read_doc
    doc = read_doc(run_id, STREAM_DOC)
    return _read_stream_file(output_dir) if doc is None else doc


def write_stream(output_dir, run_id: int | None, **fields) -> None:
    if run_id is None:
        store_dir(output_dir).mkdir(parents=True, exist_ok=True)
        _atomic_json(store_dir(output_dir) / "stream.json", {**_read_stream_file(output_dir), **fields})
        return
    from core.training.status_store import read_doc, write_doc
    if read_doc(run_id, STREAM_DOC) is None:
        fields = {**_read_stream_file(output_dir), **fields}
    write_doc(run_id, STREAM_DOC, fields)


def load_retired(output_dir) -> dict:
    """Journal position -> global step of the checkpoint that recorded the entry as fully trained.

    A row with step null withdraws an earlier retirement (the entry is planned for training again).
    """
    retired = {}
    for row in _read_entries(store_dir(output_dir) / "retired.jsonl"):
        if row["step"] is None:
            retired.pop(row["seq"], None)
        else:
            retired[row["seq"]] = row["step"]
    return retired


def _append_retired_rows(output_dir, rows) -> None:
    path = store_dir(output_dir) / "retired.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
        stream.flush()


def append_retired(output_dir, seqs, step: int) -> None:
    _append_retired_rows(output_dir, [{"seq": seq, "step": step} for seq in seqs])


def unretire(output_dir, seqs) -> None:
    """Withdraw retirements so the builder keeps these entries' files until they are trained again."""
    _append_retired_rows(output_dir, [{"seq": seq, "step": None} for seq in seqs])


def load_evicted(output_dir) -> set:
    """Journal positions whose cache files were deleted and not restored since."""
    evicted = set()
    for row in _read_entries(store_dir(output_dir) / "evicted.jsonl"):
        if row.get("restored"):
            evicted.discard(row["seq"])
        else:
            evicted.add(row["seq"])
    return evicted


def append_evicted(output_dir, seq: int, *, restored: bool = False) -> None:
    with (store_dir(output_dir) / "evicted.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"seq": seq, "restored": True} if restored else {"seq": seq}) + "\n")
        stream.flush()


def restore_files(output_dir, cfg: dict, seqs, *, log: Callable[[str], None] = print) -> list[int]:
    """Download the missing cache files of journal entries ``seqs`` (md5-checked); returns those unavailable."""
    journal = load_journal(output_dir)["entries"]
    files = cache_dir(output_dir, cfg)
    files.mkdir(parents=True, exist_ok=True)
    source, unavailable, restored = None, [], 0
    for seq in sorted(set(seqs)):
        entry = journal[seq]
        path = files / f"{entry['id']}.{entry['ext']}"
        if path.exists() and path.stat().st_size == entry["bytes"]:
            continue
        source = source or make_source(cfg)
        data = source.download(entry)
        if data is None:
            unavailable.append(seq)
            continue
        path.write_bytes(data)
        append_evicted(output_dir, seq, restored=True)
        restored += 1
    log(f"[ConceptSupplement] Restored {restored} cache file(s); {len(unavailable)} unavailable")
    return unavailable


def append_entry(output_dir, entry: dict) -> None:
    path = store_dir(output_dir) / "entries.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()


# ---------------------------------------------------------------------------
# Concept injection posts (concept_injection.py): a ledger beside the journal,
# sharing the cache and its cap but never streamed or counted toward targets.
# ---------------------------------------------------------------------------

def load_injections(output_dir) -> list[dict]:
    """Injected posts in arrival order; the position is the ledger seq."""
    return _read_entries(store_dir(output_dir) / "inject.jsonl")


def append_injection(output_dir, entry: dict) -> None:
    store_dir(output_dir).mkdir(parents=True, exist_ok=True)
    with (store_dir(output_dir) / "inject.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()


def mark_injections(output_dir, seqs, state: str) -> None:
    """``done``: trained or dropped, so the file may be evicted; ``evicted``: the file was deleted."""
    seqs = sorted(set(seqs))
    if not seqs:
        return
    store_dir(output_dir).mkdir(parents=True, exist_ok=True)
    with (store_dir(output_dir) / "inject_state.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("".join(json.dumps({"seq": seq, "state": state}) + "\n" for seq in seqs))
        stream.flush()


def injection_state(output_dir) -> tuple[set, set]:
    done, evicted = set(), set()
    for row in _read_entries(store_dir(output_dir) / "inject_state.jsonl"):
        (done if row["state"] == "done" else evicted).add(row["seq"])
    return done, evicted


def finish_injections(output_dir) -> int:
    """Mark every unfinished injected post done (a stopped run drops its injections)."""
    done, _ = injection_state(output_dir)
    open_seqs = [seq for seq in range(len(load_injections(output_dir))) if seq not in done]
    mark_injections(output_dir, open_seqs, "done")
    return len(open_seqs)


def _injection_files(output_dir) -> tuple[dict, set]:
    """Post id -> (bytes, seqs) of injected posts whose file is kept, and the ids still awaiting training."""
    done, evicted = injection_state(output_dir)
    files, open_ids = {}, set()
    for seq, row in enumerate(load_injections(output_dir)):
        if seq in evicted:
            continue
        files.setdefault(row["id"], [int(row.get("bytes", 0)), []])[1].append(seq)
        if seq not in done:
            open_ids.add(row["id"])
    return files, open_ids


def injection_bytes(output_dir) -> int:
    return sum(size for size, _ in _injection_files(output_dir)[0].values())


def open_injection_ids(output_dir) -> set:
    """Post ids of injections not trained yet: their files must stay."""
    return _injection_files(output_dir)[1]


def evict_injections(output_dir, cfg: dict, excess: int, *, keep_ids=frozenset()) -> int:
    """Delete files of trained injections, oldest first, until ``excess`` bytes are freed; returns the bytes freed.

    A file still awaiting an injection or in ``keep_ids`` (live journal posts) stays.
    """
    files, open_ids = _injection_files(output_dir)
    rows = load_injections(output_dir)
    freed = 0
    for post_id, (size, seqs) in sorted(files.items(), key=lambda pair: max(pair[1][1])):
        if freed >= excess:
            break
        if post_id in open_ids or post_id in keep_ids:
            continue
        row = rows[seqs[0]]
        (cache_dir(output_dir, cfg) / f"{row['id']}.{row['ext']}").unlink(missing_ok=True)
        mark_injections(output_dir, seqs, "evicted")
        freed += size
    return freed


# ---------------------------------------------------------------------------
# Dataset side: concept counts and duplicate keys
# ---------------------------------------------------------------------------

def dataset_concept_counts(db, dataset_ids: Iterable[int], category: str) -> tuple[Counter, set]:
    """Items per concept of ``category`` from tag_data, plus duplicate keys of the dataset files.

    Mirrors the concept planner's tag path: tag_data categories when present,
    otherwise the shared tag-group resolver over a tags-format caption. An item
    counts once per concept; natural-language caption matching is not counted.
    """
    from database.models import DatasetCaption, DatasetItem
    from core.training.tag_group_utils import get_tag_group_manager
    resolver = get_tag_group_manager()
    counts: Counter = Counter()
    keys: set = set()
    ids = list(dataset_ids)
    rows = (db.query(DatasetItem.id, DatasetItem.image_path, DatasetCaption.content, DatasetCaption.tag_data,
                     DatasetCaption.is_tags_format)
            .outerjoin(DatasetCaption, DatasetCaption.item_id == DatasetItem.id)
            .filter(DatasetItem.dataset_id.in_(ids)).order_by(DatasetItem.id).yield_per(2048))
    current, names = None, set()
    for item_id, image_path, content, tag_data, is_tags in rows:
        if item_id != current:
            counts.update(names)
            current, names = item_id, set()
            keys.update(file_keys(image_path))
        data = None
        if tag_data:
            try:
                data = json.loads(tag_data) if isinstance(tag_data, str) else tag_data
            except ValueError:
                data = None
        if isinstance(data, list):
            names.update(_name(t["tag"]) for t in data if isinstance(t, dict) and t.get("tag")
                         and str(t.get("category", "")).casefold() == category)
        elif is_tags and content:
            names.update(_name(t) for t in (x.strip() for x in content.split(","))
                         if t and str(resolver.get_tag_group(t) or "").casefold() == category)
    counts.update(names)
    return counts, keys


def file_keys(path: str) -> set:
    stem = Path(str(path)).stem.lower()
    if _MD5_STEM.match(stem):
        return {("md5", stem)}
    match = _PIXIV_STEM.match(stem)
    if match:
        return {("pixiv", int(match.group(1)))}
    if _DIGIT_STEM.match(stem):
        return {("post", int(stem)), ("pixiv", int(stem))}
    return set()


def post_keys(post: dict) -> set:
    keys = {("post", int(post["id"]))}
    if post.get("md5"):
        keys.add(("md5", str(post["md5"]).lower()))
    if post.get("pixiv_id"):
        keys.add(("pixiv", int(post["pixiv_id"])))
    return keys


def select_targets(counts: Counter, popularity: dict, cfg: dict) -> list[tuple[str, int]]:
    """(concept, dataset count) below target, most source posts first.

    ``popularity`` maps normalized source tag names to post counts and holds only
    tags at or above min_source_posts, so it doubles as that filter. Source post
    count stands in for how well the base model knows a concept; manual concepts
    are kept regardless and ranked first.
    """
    include = {_name(x) for x in cfg["concept_include"]}
    exclude = {_name(x) for x in (*cfg["concept_exclude"], *cfg["exclude_concepts"])}
    manual = {_name(x) for x in cfg["manual_concepts"]} - {""}
    # Every listed source tag is a candidate, so min_dataset_count 0 also selects
    # concepts the dataset does not contain.
    names = {n for n in popularity if cfg["min_dataset_count"] <= counts[n] < cfg["target_count"]}
    names |= {n for n in manual if counts[n] < cfg["target_count"]}
    if include:
        names &= include | manual
    names -= exclude
    names.discard("")
    ranked = sorted(names, key=lambda n: (n not in manual, -popularity.get(n, 0), n))
    if cfg["max_concepts"]:
        ranked = ranked[:cfg["max_concepts"]]
    return [(n, counts[n]) for n in ranked]


# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------

class DanbooruSource:
    name = "danbooru"

    def __init__(self, cfg: dict):
        from core.tagger.danbooru_client import DanbooruClient
        self.client = DanbooruClient(api_interval=float(cfg["api_interval"]), dl_speed_kbps=int(cfg["dl_speed_kbps"]))

    @staticmethod
    def query(concept: str) -> str:
        """Danbooru tag of a concept key: parentheses unescaped, spaces as underscores."""
        return concept.replace("\\(", "(").replace("\\)", ")").replace(" ", "_")

    def popularity(self, category: str, min_posts: int, stop: threading.Event) -> dict | None:
        """Normalized tag name -> post count for tags of ``category`` with at least min_posts posts.

        An empty first page is returned as an empty listing (the client reports
        errors and empty results alike); None when a later page fails or the
        build is stopped.
        """
        code = SOURCE_CATEGORIES[category]
        result, page = {}, 1
        while not stop.is_set():
            rows = self.client.fetch_tags("2000-01-01", max(1, min_posts), code, page=page)
            if not rows:
                return None if page > 1 else result
            result.update((_name(r["name"]), int(r.get("post_count") or 0)) for r in rows)
            if len(rows) < 200:
                return result
            page += 1
        return None

    def post_count(self, concept: str) -> int | None:
        """None when the tag is unknown or the request failed (the client cannot tell them apart)."""
        tag = self.query(concept)
        for row in self.client.fetch_tags_by_name(tag, limit=5):
            if row.get("name") == tag:
                return int(row.get("post_count") or 0)
        return None

    def posts(self, concept: str, page: int) -> list[dict]:
        return self.client.fetch_posts(self.query(concept), page=page)

    def download(self, entry: dict) -> bytes | None:
        post = {"id": entry["id"], "file_url": entry["file_url"], "file_ext": entry["ext"]}
        got = self.client.download_inmemory(post)
        if not got:
            return None
        data = got[0]
        return data if hashlib.md5(data).hexdigest() == entry["md5"] else None


def make_source(cfg: dict):
    return DanbooruSource(cfg)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

class _Lock:
    """Single builder per run directory, with a heartbeat so a dead holder expires."""

    def __init__(self, output_dir, owner: str):
        self.path = store_dir(output_dir) / "builder.lock"
        self.owner = owner

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        holder = read_lock(self.path.parent.parent)
        if holder and holder.get("owner") != self.owner:
            return False
        self.beat()
        return True

    def beat(self, **extra) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"owner": self.owner, "pid": os.getpid(), "heartbeat": time.time(), **extra}),
                       encoding="utf-8")
        _replace(tmp, self.path)

    def release(self) -> None:
        holder = read_lock(self.path.parent.parent)
        if holder and holder.get("owner") == self.owner:
            self.path.unlink(missing_ok=True)


def read_lock(output_dir) -> dict | None:
    path = store_dir(output_dir) / "builder.lock"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if time.time() - float(data.get("heartbeat", 0)) < _HEARTBEAT_STALE_SECONDS else None


def request_stop(output_dir) -> None:
    root = store_dir(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "stop").write_text(_now(), encoding="utf-8")


def build(output_dir, cfg: dict, counts: Counter, dataset_keys: set, *, owner: str, run_id: int | None,
          stop: threading.Event | None = None, log: Callable[[str], None] = print) -> dict:
    """Keep every target concept at ``target_count`` with posts training has not retired, until stopped.

    A concept counts its dataset images plus supplement entries not yet retired, so
    retired entries are replaced by unused posts. Supplement downloads wait while
    ``pending_limit`` entries are unconsumed; at ``max_cache_gb`` the files of the
    earliest retired entries are deleted. Posts already in the journal are never
    taken again, so an interrupted build continues where it left off.
    """
    from core.tagger.download_speed_monitor import get_speed_monitor
    lock = _Lock(output_dir, owner)
    if not lock.acquire():
        raise RuntimeError("Another concept supplement builder holds this run")
    stop_file = store_dir(output_dir) / "stop"
    stop_file.unlink(missing_ok=True)
    stop = stop or threading.Event()
    monitor = get_speed_monitor()
    source = make_source(cfg)
    files = cache_dir(output_dir, cfg)
    files.mkdir(parents=True, exist_ok=True)
    journal = load_journal(output_dir, repair=True)
    journal.update(category=cfg["category"], target_count=cfg["target_count"], source=source.name)
    pop = journal.get("popularity") or {}
    if pop.get("min_posts") != cfg["min_source_posts"] or pop.get("category") != cfg["category"]:
        log(f"[ConceptSupplement] Listing {cfg['category']} tags with >= {cfg['min_source_posts']} source posts")
        listing = source.popularity(cfg["category"], cfg["min_source_posts"], stop)
        if listing is None:
            lock.release()
            raise RuntimeError("Source tag listing failed or was stopped; nothing was selected")
        pop = {"category": cfg["category"], "min_posts": cfg["min_source_posts"], "tags": listing, "fetched_at": _now()}
        if listing:
            journal["popularity"] = pop
            save_popularity(output_dir, pop)
        else:
            # Not stored: an empty answer may be a failed request, so the next build asks again.
            log("[ConceptSupplement] Source listed no tags at this threshold; only manual concepts are selected")
    popularity = pop["tags"]
    known = {e["id"] for e in journal["entries"]}
    taken = set(dataset_keys)
    for e in journal["entries"]:
        taken |= post_keys(e)
    evicted = load_evicted(output_dir)
    total_bytes = sum(int(e.get("bytes", 0)) for seq, e in enumerate(journal["entries"]) if seq not in evicted)
    collected = Counter(c for e in journal["entries"] if e.get("role") != "refresh" for c in e["concepts"])
    retired, active = {}, Counter()

    def refresh_retired():
        """Reload what training has retired; ``active`` counts entries still to be trained."""
        retired.clear()
        retired.update(load_retired(output_dir))
        active.clear()
        active.update(c for seq, e in enumerate(journal["entries"])
                      if e.get("role") != "refresh" and seq not in retired for c in e["concepts"])

    refresh_retired()
    pooled = Counter(c for e in journal["entries"] if e.get("role") == "refresh" for c in e["concepts"])
    role_counts = Counter(e.get("role", "supplement") for e in journal["entries"])
    targets = select_targets(counts, popularity, cfg)
    log(f"[ConceptSupplement] {len(targets)} concept(s) below {cfg['target_count']} images selected")
    target_names = {n for n, _ in targets}
    manual = {_name(x) for x in cfg["manual_concepts"]}
    cap = int(cfg["max_cache_gb"] * 1024 ** 3)
    excluded_tags = {t.replace(" ", "_") for t in cfg["exclude_tags"]}
    exclude = {_name(x) for x in (*cfg["concept_exclude"], *cfg["exclude_concepts"])}
    include = {_name(x) for x in cfg["concept_include"]}
    # Refresh pool candidates: listed concepts already at target, most source posts first.
    refresh_queue = [] if not cfg["refresh_pool"] else sorted(
        (n for n in popularity if counts[n] + collected[n] >= cfg["target_count"] and counts[n] >= 1
         and n not in exclude and (not include or n in include)
         and pooled[n] < cfg["refresh_posts_per_concept"]),
        key=lambda n: (-popularity[n], n))

    def halted() -> bool:
        if stop_file.exists():
            stop.set()
        return stop.is_set()

    def summary(name, state, **extra):
        row = journal["concepts"].setdefault(name, {})
        row.update(dataset_count=counts[name], collected=collected[name], state=state, updated_at=_now(), **extra)

    def pending() -> int:
        consumed = int(read_stream(output_dir, run_id).get("consumed", 0))
        return sum(1 for e in journal["entries"][consumed:] if e.get("role") != "refresh")

    def make_room() -> bool:
        """Delete files of trained injections, then of the earliest retired entries, until the cache is below its cap."""
        nonlocal total_bytes
        injected = injection_bytes(output_dir)
        if total_bytes + injected < cap:
            return True
        live = {e["id"] for seq, e in enumerate(journal["entries"]) if seq not in evicted}
        injected -= evict_injections(output_dir, cfg, total_bytes + injected - cap + 1, keep_ids=live)
        awaiting = open_injection_ids(output_dir)
        for _, seq in sorted((step, seq) for seq, step in retired.items() if seq not in evicted):
            if total_bytes + injected < cap:
                break
            if seq >= len(journal["entries"]) or journal["entries"][seq]["id"] in awaiting:
                continue
            entry = journal["entries"][seq]
            (files / f"{entry['id']}.{entry['ext']}").unlink(missing_ok=True)
            append_evicted(output_dir, seq)
            evicted.add(seq)
            total_bytes -= int(entry.get("bytes", 0))
        return total_bytes + injected < cap

    def collect(concept, have, index, total, role, posts_total, satisfied):
        """Download posts of ``concept`` until ``satisfied()``; returns the end state."""
        nonlocal total_bytes, taken
        pages = min(cfg["max_pages_per_concept"], max(1, math.ceil(posts_total / 200)))
        beat = dict(concept=concept, index=index, total=total, dataset_count=have, role=role)
        for page in range(1, pages + 1):
            if halted():
                return "partial"
            posts = source.posts(concept, page)
            if not posts:
                break
            for post in posts:
                while monitor.is_in_cooldown() and not halted():
                    stop.wait(5.0)
                    lock.beat(**beat, cooldown=True)
                if halted():
                    return "partial"
                if satisfied():
                    return "reached"
                while role != "refresh" and pending() >= cfg["pending_limit"] and not halted():
                    lock.beat(**beat, waiting="pending_limit")
                    stop.wait(30.0)
                    refresh_retired()
                while not make_room() and not halted():
                    lock.beat(**beat, waiting="cache_full")
                    stop.wait(60.0)
                    refresh_retired()
                if halted():
                    return "partial"
                ext = (post.get("file_ext") or "").lower()
                tags = set((post.get("tag_string") or "").split())
                if (post.get("id") in known or ext not in _ALLOWED_EXT or post.get("rating") not in cfg["ratings"]
                        or not post.get("file_url") or not post.get("md5") or tags & excluded_tags
                        or post_keys(post) & taken or not post.get("image_width")):
                    continue
                entry = {"id": int(post["id"]), "md5": str(post["md5"]).lower(), "ext": ext,
                         "file_url": post["file_url"], "width": int(post["image_width"]),
                         "height": int(post["image_height"]), "rating": post.get("rating"),
                         "pixiv_id": int(post["pixiv_id"]) if post.get("pixiv_id") else None}
                data = source.download(entry)
                if data is None:
                    continue
                (files / f"{entry['id']}.{ext}").write_bytes(data)
                if role == "refresh":
                    concepts = [concept]
                else:
                    characters = {_name(t) for t in (post.get(f"tag_string_{cfg['category']}") or "").split()}
                    concepts = sorted(characters & target_names | {concept})
                entry.update(bytes=len(data), post={k: post.get(k) for k in _POST_FIELDS}, added_at=_now(),
                             concepts=concepts, role=role)
                append_entry(output_dir, entry)
                journal["entries"].append(entry)
                known.add(entry["id"])
                taken |= post_keys(entry)
                total_bytes += len(data)
                role_counts[role] += 1
                (pooled if role == "refresh" else collected).update(concepts)
                if role != "refresh":
                    active.update(concepts)
                lock.beat(**beat)
        return "reached" if satisfied() else "exhausted"

    def resolve_posts(concept, row):
        posts_total = popularity.get(concept, row.get("source_posts"))
        return source.post_count(concept) if posts_total is None else posts_total

    def run_deficit(index, concept, have):
        row = journal["concepts"].get(concept, {})
        if row.get("state") in ("exhausted", "rare", "unresolved") and row.get("target_count") == cfg["target_count"]:
            return
        if cfg["target_count"] - have - active[concept] <= 0:
            if row.get("state") != "reached":
                summary(concept, "reached", target_count=cfg["target_count"])
            return
        lock.beat(concept=concept, index=index, total=len(targets), dataset_count=have, role="supplement")
        posts_total = resolve_posts(concept, row)
        if posts_total is None:
            summary(concept, "unresolved", target_count=cfg["target_count"])
            save_journal(output_dir, journal)
            return
        if posts_total < cfg["min_source_posts"] and concept not in manual:
            summary(concept, "rare", source_posts=posts_total, target_count=cfg["target_count"])
            save_journal(output_dir, journal)
            return
        state = collect(concept, have, index, len(targets), "supplement", posts_total,
                        lambda: active[concept] + have >= cfg["target_count"])
        summary(concept, state, source_posts=posts_total, target_count=cfg["target_count"])
        save_journal(output_dir, journal)
        log(f"[ConceptSupplement] {concept}: dataset {have} + supplement {collected[concept]} "
            f"({state}, {posts_total} source posts)")
        if (cfg["refresh_pool"] and state == "reached" and concept not in refresh_queue
                and pooled[concept] < cfg["refresh_posts_per_concept"]):
            refresh_queue.append(concept)

    def run_refresh(concept):
        row = journal["concepts"].get(concept, {})
        posts_total = resolve_posts(concept, row)
        if not posts_total:
            return
        lock.beat(concept=concept, index=0, total=len(refresh_queue) + 1, dataset_count=counts[concept], role="refresh")
        state = collect(concept, counts[concept], 0, len(refresh_queue) + 1, "refresh", posts_total,
                        lambda: pooled[concept] >= cfg["refresh_posts_per_concept"])
        row = journal["concepts"].setdefault(concept, {"dataset_count": counts[concept], "collected": collected[concept],
                                                       "state": "reached"})
        row.update(refresh_pool=pooled[concept], refresh_state=state, source_posts=posts_total, updated_at=_now())
        save_journal(output_dir, journal)
        log(f"[ConceptSupplement] {concept}: refresh pool {pooled[concept]} ({state})")

    try:
        while not halted():
            deficits = list(enumerate(targets))
            while (deficits or refresh_queue) and not halted():
                taken_total = role_counts["supplement"] + role_counts["refresh"]
                want_refresh = bool(refresh_queue) and (
                    not deficits or role_counts["refresh"] < cfg["refresh_download_share"] * (taken_total + 1))
                if want_refresh:
                    run_refresh(refresh_queue.pop(0))
                else:
                    index, (concept, have) = deficits.pop(0)
                    run_deficit(index, concept, have)
            # Concepts reopen as training retires their entries.
            lock.beat(waiting="retirements")
            stop.wait(60.0)
            refresh_retired()
    finally:
        journal["updated_at"] = _now()
        save_journal(output_dir, journal)
        lock.release()
    return journal


# ---------------------------------------------------------------------------
# Training side
# ---------------------------------------------------------------------------

def training_raw_items(output_dir, cfg: dict, train_config: dict, *, log: Callable[[str], None] = print,
                       check_stop: Callable[[], None] | None = None, start: int = 0,
                       retired=frozenset()) -> list[dict]:
    """Raw dataset items for the journal entries from position ``start`` on, plus every refresh-pool entry.

    Missing cache files are restored, except for ``retired`` positions: those are
    fully trained and only their records are needed.

    tag_data is built here from the stored post fields with the current
    danbooru_aug_* caption settings.
    """
    caption = _tag_options(cfg, train_config)
    journal = load_journal(output_dir)
    files = cache_dir(output_dir, cfg)
    files.mkdir(parents=True, exist_ok=True)
    source = None
    items, dropped, restored = [], 0, 0
    for seq, entry in enumerate(journal["entries"]):
        if seq < start and entry.get("role") != "refresh":
            continue
        if check_stop is not None:
            check_stop()
        path = files / f"{entry['id']}.{entry['ext']}"
        if seq not in retired and (not path.exists() or path.stat().st_size != entry["bytes"]):
            source = source or make_source(cfg)
            data = source.download(entry)
            if data is None:
                dropped += 1
                continue
            path.write_bytes(data)
            restored += 1
        # Journal position: the plan of a running epoch covers a prefix of the journal.
        item = {**post_raw_item(entry, path, caption), "_concept_supplement_seq": seq}
        if entry.get("role") == "refresh":
            item.update(_concept_refresh_only=True, _concept_refresh_concept=entry["concepts"][0])
        items.append(item)
    if restored or dropped:
        log(f"[ConceptSupplement] Cache restored {restored} file(s); {dropped} entry(ies) unavailable and skipped")
    return items


def post_raw_item(entry: dict, path, caption: dict) -> dict:
    """Raw dataset item of a stored post; ``caption`` are the _tag_options() of the run."""
    from core.training.danbooru_image_augment import post_tag_data
    tag_data, flat = post_tag_data(entry["post"], **caption)
    return {"image_path": str(path), "raw_caption": ", ".join(flat),
            "tag_data": json.dumps(tag_data, ensure_ascii=False),
            "is_tags_format": True, "width": entry["width"], "height": entry["height"], "related_images": None}


def journal_tag_data(output_dir, cfg: dict, train_config: dict, *, start: int = 0,
                     concept_weight: float = 1.0) -> list[tuple[list, float]]:
    """``(tag_data, weight)`` of the journal entries from ``start`` on, built as training_raw_items builds them.

    Entries with concepts weigh ``concept_weight`` (their expected exposures).
    """
    from core.training.danbooru_image_augment import post_tag_data
    caption = _tag_options(cfg, train_config)
    return [(post_tag_data(entry["post"], **caption)[0], concept_weight if entry.get("concepts") else 1.0)
            for entry in load_journal(output_dir)["entries"][start:]]


STATUS_ORDERS = ("latest", "remaining", "collected")


def status(output_dir, train_config: dict | None, *, run_id: int | None, order: str = "latest", limit: int = 50,
           q: str = "") -> dict:
    """Journal summary with one page of concept rows.

    Collected counts come from the entry log, so the concept being collected shows
    its progress before its summary row is written. ``latest`` puts that concept
    first, then the most recently finished; ``remaining`` the largest shortfall;
    ``collected`` the most supplement posts.
    """
    if order not in STATUS_ORDERS:
        raise ValueError(f"order must be one of {', '.join(STATUS_ORDERS)}")
    journal = load_journal(output_dir)
    cfg = settings(train_config or {}) if train_config else None
    target = journal.get("target_count") or (cfg or {}).get("target_count")
    collected = Counter(c for e in journal["entries"] if e.get("role") != "refresh" for c in e["concepts"])
    pooled = Counter(c for e in journal["entries"] if e.get("role") == "refresh" for c in e["concepts"])
    retired, evicted = load_retired(output_dir), load_evicted(output_dir)
    stream = read_stream(output_dir, run_id)
    # Trained since the last checkpoint counts here too; the builder waits for the checkpoint record.
    trained = set(retired) | set(stream.get("trained", ()))
    active = Counter(c for seq, e in enumerate(journal["entries"])
                     if e.get("role") != "refresh" and seq not in trained for c in e["concepts"])
    consumed = int(stream.get("consumed", 0))
    rows = {name: {**row, "name": name, "collected": collected[name], "active": active[name],
                   "refresh_pool": pooled[name]}
            for name, row in journal.get("concepts", {}).items()}
    builder = read_lock(output_dir)
    current = (builder or {}).get("concept")
    if current:
        row = rows.setdefault(current, {"name": current, "state": "collecting", "updated_at": None,
                                        "dataset_count": builder.get("dataset_count"), "collected": collected[current],
                                        "active": active[current], "refresh_pool": pooled[current]})
        row["state"] = "collecting"
    states = Counter(row.get("state") for row in rows.values())
    from .concept_matching import caption_text
    needle = caption_text(q) if q else ""
    matched = [row for name, row in rows.items() if not needle or needle in caption_text(name)]

    def remaining(row):
        return (target or 0) - (row.get("dataset_count") or 0) - row["active"]

    if order == "latest":
        latest = sorted((r for r in matched if r["state"] != "collecting" and r.get("updated_at")),
                        key=lambda r: r["updated_at"], reverse=True)
        matched = ([r for r in matched if r["state"] == "collecting"] + latest
                   + sorted((r for r in matched if r["state"] != "collecting" and not r.get("updated_at")),
                            key=lambda r: r["name"]))
    elif order == "remaining":
        matched.sort(key=lambda r: (-remaining(r), r["name"]))
    else:
        matched.sort(key=lambda r: (-r["collected"], r["name"]))
    return {"enabled": cfg is not None, "category": journal.get("category"), "target_count": target,
            "entries": len(journal["entries"]),
            "cache_bytes": sum(int(e.get("bytes", 0)) for seq, e in enumerate(journal["entries"]) if seq not in evicted),
            "cache_limit_bytes": int(cfg["max_cache_gb"] * 1024 ** 3) if cfg else None,
            "pending": sum(1 for e in journal["entries"][consumed:] if e.get("role") != "refresh"),
            "retired": len(retired), "trained": len(trained), "evicted": len(evicted),
            "refresh_entries": sum(pooled.values()),
            "total_concepts": len(rows), "matched_concepts": len(matched), "order": order, "query": q.strip(),
            "rows": matched[:limit], "concept_states": dict(states),
            "builder": builder, "updated_at": journal.get("updated_at")}
