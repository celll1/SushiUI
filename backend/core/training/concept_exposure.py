"""Count completed sample passes for focused training groups."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import math
import json
from pathlib import Path
import threading
import time


# Versioned storage geometry, with finer coverage near pure noise.
TIMESTEP_BIN_EDGES = tuple(i / 20 for i in range(17)) + tuple(i / 100 for i in range(81, 101))
LOSS_METRIC = "qwen_prediction_reconstruction_v1"


def loss_histogram(saved, key, timestep_counts):
    """Validate additive loss coverage independently of historical exposure."""
    size = len(TIMESTEP_BIN_EDGES) - 1
    if ((key in saved.get("timestep_loss_sums", {}))
            != (key in saved.get("timestep_loss_counts", {}))):
        raise ValueError("Incomplete concept exposure loss histogram")
    sums = list(saved.get("timestep_loss_sums", {}).get(key, [0.0] * size))
    counts = list(saved.get("timestep_loss_counts", {}).get(key, [0] * size))
    if (saved.get("timestep_loss_metric", LOSS_METRIC) != LOSS_METRIC
            or len(sums) != size or len(counts) != size):
        raise ValueError("Invalid concept exposure loss histogram geometry or metric")
    for total, count, exposed in zip(sums, counts, timestep_counts):
        if (not isinstance(count, int) or not 0 <= count <= exposed
                or not isinstance(total, (float, int)) or not math.isfinite(total)
                or total < 0 or (count == 0 and total != 0)):
            raise ValueError("Invalid concept exposure loss histogram")
    return sums, counts


def loss_moments(saved, key, loss_counts):
    """Mean-only history cannot supply a variance cohort."""
    fields = ("timestep_loss_variance_counts", "timestep_loss_variance_means", "timestep_loss_m2")
    present = [key in saved.get(field, {}) for field in fields]
    if any(present) and not all(present):
        raise ValueError("Incomplete concept exposure loss moments")
    size = len(TIMESTEP_BIN_EDGES) - 1
    counts, means, m2s = (list(saved.get(field, {}).get(key, [0] * size)) for field in fields)
    if any(len(values) != size for values in (counts, means, m2s)):
        raise ValueError("Invalid concept exposure loss moments geometry")
    for count, mean, m2, total_count in zip(counts, means, m2s, loss_counts):
        if (not isinstance(count, int) or not 0 <= count <= total_count
                or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                       or value < 0 for value in (mean, m2))
                or (count == 0 and mean != 0) or (count < 2 and m2 != 0)):
            raise ValueError("Invalid concept exposure loss moments")
    return counts, means, m2s


class SeenImages:
    """Every image identity that has completed a training pass, as 48-bit hashes.

    Kept as a sorted array plus a small pending set. Serialized as zlib-compressed
    gaps of the sorted hashes; 48 bits keep the expected number of colliding
    pairs near 0.04 at five million images.
    """

    VERSION = 1
    _MERGE_AT = 4096

    def __init__(self, saved: dict | None = None):
        import numpy as np
        self._sorted = np.zeros(0, dtype=np.uint64)
        self._pending = set()
        if saved is not None:
            if (not isinstance(saved, dict) or saved.get("version") != self.VERSION
                    or type(saved.get("count")) is not int or not isinstance(saved.get("data"), str)):
                raise ValueError("Invalid concept seen-image record")
            self._sorted = self._decode(saved)

    @staticmethod
    def key(item, dataset) -> int:
        from .concept_priority import history_item_key
        return int(history_item_key(item, dataset)[:12], 16)

    def add(self, key: int) -> bool:
        """True when ``key`` was not seen before."""
        import numpy as np
        if key in self._pending:
            return False
        # A Python int against uint64 would promote and copy the whole array.
        index = int(np.searchsorted(self._sorted, np.uint64(key)))
        if index < len(self._sorted) and int(self._sorted[index]) == key:
            return False
        self._pending.add(key)
        if len(self._pending) >= self._MERGE_AT:
            self._merge()
        return True

    def __len__(self):
        return len(self._sorted) + len(self._pending)

    def _merge(self):
        import numpy as np
        if self._pending:
            pending = np.sort(np.fromiter(self._pending, dtype=np.uint64, count=len(self._pending)))
            self._sorted = np.insert(self._sorted, np.searchsorted(self._sorted, pending), pending)
            self._pending.clear()

    def state(self) -> dict:
        import base64, zlib
        import numpy as np
        self._merge()
        gaps = np.diff(self._sorted, prepend=np.uint64(0)).astype("<u8")
        return {"version": self.VERSION, "count": len(self._sorted),
                "data": base64.b64encode(zlib.compress(gaps.tobytes(), 6)).decode("ascii")}

    @classmethod
    def _decode(cls, saved):
        import base64, zlib
        import numpy as np
        gaps = np.frombuffer(zlib.decompress(base64.b64decode(saved["data"])), dtype="<u8")
        values = np.cumsum(gaps, dtype=np.uint64)
        if len(values) != saved["count"] or (len(values) > 1 and not (np.diff(values) > 0).all()):
            raise ValueError("Invalid concept seen-image record")
        return values


def item_key(item, dataset):
    return (str(getattr(dataset, "unique_id", item.get("dataset_unique_id", ""))),
            str(item["image_path"]))


_SUMMED = ("counts", "image_exposures", "distinct_images", "target_items")
_BINNED = ("timestep_counts", "timestep_loss_sums", "timestep_loss_counts")
_MOMENTS = ("timestep_loss_variance_counts", "timestep_loss_variance_means", "timestep_loss_m2")


def canonical_concept_history(saved: dict) -> dict:
    """Concept keys in their current form, merging rows recorded under an earlier form.

    Counts and histograms add, the last step is the later one, and loss moments
    combine as parallel variances.
    """
    from .concept_matching import concept_name
    fields = (*_SUMMED, *_BINNED, *_MOMENTS, "last_step", "names")
    rename = {key: concept_name(key) for field in fields for key in saved.get(field, {})}
    rename = {key: name for key, name in rename.items() if name != key}
    if not rename:
        return saved
    out = dict(saved)

    def merge(field, combine):
        values = {}
        for key, value in saved.get(field, {}).items():
            key = rename.get(key, key)
            values[key] = combine(values[key], value) if key in values else value
        return values

    for field in _SUMMED:
        out[field] = merge(field, lambda a, b: a + b)
    for field in _BINNED:
        out[field] = merge(field, lambda a, b: [x + y for x, y in zip(a, b)])
    out["last_step"] = merge("last_step", max)
    out["names"] = {rename.get(key, key): rename.get(key, value) for key, value in saved.get("names", {}).items()}
    moments = {}
    first = saved.get(_MOMENTS[0], {})
    for original, counts in first.items():
        means = saved.get(_MOMENTS[1], {}).get(original)
        m2s = saved.get(_MOMENTS[2], {}).get(original)
        if means is None or m2s is None:
            raise ValueError("Incomplete concept exposure loss moments")
        key = rename.get(original, original)
        if key not in moments:
            moments[key] = [list(counts), list(means), list(m2s)]
            continue
        merged = moments[key]
        for index, (n_b, mean_b, m2_b) in enumerate(zip(counts, means, m2s)):
            n_a, mean_a, m2_a = merged[0][index], merged[1][index], merged[2][index]
            total = n_a + n_b
            if n_b == 0:
                continue
            delta = mean_b - mean_a
            merged[0][index] = total
            merged[1][index] = mean_a + delta * n_b / total
            merged[2][index] = m2_a + m2_b + delta * delta * n_a * n_b / total
    if moments:
        for position, field in enumerate(_MOMENTS):
            out[field] = {key: values[position] for key, values in moments.items()}
    return out


# Seconds between published snapshots (each rewrites the whole file); checkpoints publish too.
PUBLISH_INTERVAL = 120.0


class ConceptExposure:
    def __init__(self, output_dir: Path, mode: str, saved: dict | None = None, *, track_items=False, start_step=0, category=None):
        if saved is not None and saved.get("mode") != mode:
            raise ValueError("Cannot resume exposure counts after changing training mode")
        if saved is not None and mode == "concept":
            saved = canonical_concept_history(saved)
        self.path = Path(output_dir) / "concept_exposure.json"
        self.mode = mode
        self.counts = Counter((saved or {}).get("counts", {}))
        self.last_step = dict((saved or {}).get("last_step", {}))
        self.target_items = dict((saved or {}).get("target_items", {}))
        self.names = dict((saved or {}).get("names", {}))
        edges = (saved or {}).get("timestep_bin_edges")
        if edges is not None and tuple(edges) != TIMESTEP_BIN_EDGES:
            raise ValueError("Cannot resume exposure histogram with incompatible bin edges")
        self.timestep_counts = {
            key: list(values) for key, values in (saved or {}).get("timestep_counts", {}).items()
        }
        for values in self.timestep_counts.values():
            if len(values) != len(TIMESTEP_BIN_EDGES) - 1 or any(
                not isinstance(value, int) or value < 0 for value in values
            ):
                raise ValueError("Invalid saved concept exposure timestep histogram")
        self.timestep_loss_sums = {}
        self.timestep_loss_counts = {}
        loss_keys = set((saved or {}).get("timestep_loss_sums", {})) | set(
            (saved or {}).get("timestep_loss_counts", {}))
        for key in loss_keys:
            sums, counts = loss_histogram(saved, key, self.timestep_counts.get(
                key, [0] * (len(TIMESTEP_BIN_EDGES) - 1)))
            self.timestep_loss_sums[key] = sums
            self.timestep_loss_counts[key] = counts
        self.timestep_loss_variance_counts = {}
        self.timestep_loss_variance_means = {}
        self.timestep_loss_m2 = {}
        moment_fields = ("timestep_loss_variance_counts", "timestep_loss_variance_means", "timestep_loss_m2")
        moment_keys = set().union(*(set((saved or {}).get(field, {})) for field in moment_fields))
        for key in moment_keys:
            counts, means, m2s = loss_moments(saved, key, self.timestep_loss_counts.get(
                key, [0] * (len(TIMESTEP_BIN_EDGES) - 1)))
            self.timestep_loss_variance_counts[key] = counts
            self.timestep_loss_variance_means[key] = means
            self.timestep_loss_m2[key] = m2s
        self.item_counts = Counter()
        self.item_history_start_step = None
        self.item_history_category = category
        history = (saved or {}).get("item_history")
        if history is not None:
            import re
            if (not isinstance(history, dict) or set(history) - {"version", "start_step", "counts", "category"}
                    or not {"version", "start_step", "counts"} <= set(history)
                    or type(history["version"]) is not int or history["version"] != 1
                    or type(history["start_step"]) is not int or history["start_step"] < 0
                    or not isinstance(history["counts"], dict)
                    or any(not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key)
                           or type(count) is not int or count < 0 for key, count in history["counts"].items())):
                raise ValueError("Invalid concept sample exposure history")
            saved_category = history.get("category")
            from .concept_batch_order import CONCEPT_CATEGORIES
            if saved_category is not None and saved_category not in CONCEPT_CATEGORIES:
                raise ValueError("Invalid concept sample history category")
            if category is not None and saved_category is not None and category != saved_category:
                raise ValueError("Cannot resume concept sample history after changing category")
            self.item_history_category = category or saved_category
            self.item_counts.update(history["counts"])
            self.item_history_start_step = history["start_step"]
        elif track_items:
            if type(start_step) is not int or start_step < 0:
                raise ValueError("Invalid concept sample history start step")
            self.item_history_start_step = start_step
        # Image exposures count each sample once per training step, so the
        # multi-noise passes above stay separate from how often an image is shown.
        self.image_exposures = Counter((saved or {}).get("image_exposures", {}))
        self.distinct_images = Counter((saved or {}).get("distinct_images", {}))
        seen = (saved or {}).get("seen_images")
        self.seen = SeenImages(seen)
        self.distinct_start_step = (saved or {}).get("distinct_start_step", start_step if seen is None else None)
        if seen is None and saved is not None:
            # Earlier histories have no image identities; distinct counts start here.
            self.image_exposures.clear()
            self.distinct_images.clear()
        self.completed_batches = 0
        self._writer = None
        self._published_at = time.monotonic()

    def set_epoch(self, target_items: dict, names: dict):
        for key, name in names.items():
            if key in self.names and self.names[key] != name:
                raise ValueError(f"Cannot resume exposure counts after changing group {key}")
        self.names.update(names)
        self.target_items = dict.fromkeys(self.target_items, 0)
        self.target_items.update(target_items)

    def record(self, batch, step: int, passes: int, timesteps=None, *, convention="t0", losses=None,
               count_images=True):
        """``count_images`` is True for the first recorded pass of a batch within its step."""
        if passes <= 0:
            return
        if count_images:
            for item, dataset in batch:
                groups = item.get("_concept_exposure_groups")
                if groups is None:
                    group = item.get("_concept_exposure_group")
                    groups = (group,) if group is not None else ()
                if not groups:
                    continue
                new = self.seen.add(SeenImages.key(item, dataset))
                for group in groups:
                    self.image_exposures[group] += 1
                    if new:
                        self.distinct_images[group] += 1
        if timesteps is not None and len(timesteps) != len(batch):
            raise ValueError("Exposure timesteps must match the completed sample batch")
        if losses is not None and len(losses) != len(batch):
            raise ValueError("Exposure losses must match the completed sample batch")
        for index, (item, _dataset) in enumerate(batch):
            if self.item_history_start_step is not None:
                from .concept_priority import history_item_key
                self.item_counts[history_item_key(item, _dataset)] += passes
            bin_index = None
            if timesteps is not None:
                value = float(timesteps[index])
                value = value if convention == "t0" else 1 - value
                if math.isfinite(value) and 0 <= value <= 1:
                    bin_index = min(bisect_right(TIMESTEP_BIN_EDGES, value) - 1,
                                    len(TIMESTEP_BIN_EDGES) - 2)
            groups = item.get("_concept_exposure_groups")
            if groups is None:
                group = item.get("_concept_exposure_group")
                groups = (group,) if group is not None else ()
            for group in groups:
                self.counts[group] += passes
                self.last_step[group] = step
                if bin_index is not None:
                    bins = self.timestep_counts.get(group)
                    if bins is None:
                        bins = self.timestep_counts[group] = [0] * (len(TIMESTEP_BIN_EDGES) - 1)
                    bins[bin_index] += passes
                    loss = float(losses[index]) if losses is not None else None
                    if loss is not None and math.isfinite(loss) and loss >= 0:
                        if group not in self.timestep_loss_counts:
                            self.timestep_loss_counts[group] = [0] * len(bins)
                            self.timestep_loss_sums[group] = [0.0] * len(bins)
                        self.timestep_loss_counts[group][bin_index] += passes
                        self.timestep_loss_sums[group][bin_index] += loss * passes
                        if group not in self.timestep_loss_variance_counts:
                            self.timestep_loss_variance_counts[group] = [0] * len(bins)
                            self.timestep_loss_variance_means[group] = [0.0] * len(bins)
                            self.timestep_loss_m2[group] = [0.0] * len(bins)
                        n = self.timestep_loss_variance_counts[group][bin_index]
                        delta = loss - self.timestep_loss_variance_means[group][bin_index]
                        new_n = n + passes
                        if n == 0:
                            self.timestep_loss_variance_means[group][bin_index] = loss
                        else:
                            self.timestep_loss_variance_means[group][bin_index] += delta * (passes / new_n)
                            self.timestep_loss_m2[group][bin_index] += delta * delta * (n * passes / new_n)
                        self.timestep_loss_variance_counts[group][bin_index] = new_n
        self.completed_batches += 1
        if time.monotonic() - self._published_at >= PUBLISH_INTERVAL:
            self.publish()

    def state(self, *, include_seen=True):
        """``include_seen`` False leaves out the image identities (tens of MB), for the published snapshot."""
        state = {"mode": self.mode, "counts": dict(self.counts),
                "image_exposures": dict(self.image_exposures),
                "distinct_images": dict(self.distinct_images),
                "distinct_start_step": self.distinct_start_step,
                "last_step": dict(self.last_step),
                "target_items": dict(self.target_items),
                "names": dict(self.names),
                "timestep_bin_edges": list(TIMESTEP_BIN_EDGES),
                "timestep_counts": {key: list(values) for key, values in self.timestep_counts.items()},
                "timestep_loss_metric": LOSS_METRIC,
                "timestep_loss_sums": {key: list(values) for key, values in self.timestep_loss_sums.items()},
                "timestep_loss_counts": {key: list(values) for key, values in self.timestep_loss_counts.items()},
                "timestep_loss_variance_counts": {key: list(values) for key, values in self.timestep_loss_variance_counts.items()},
                "timestep_loss_variance_means": {key: list(values) for key, values in self.timestep_loss_variance_means.items()},
                "timestep_loss_m2": {key: list(values) for key, values in self.timestep_loss_m2.items()}}
        if self.item_history_start_step is not None:
            state["item_history"] = dict(version=1, start_step=self.item_history_start_step,
                                         counts=dict(self.item_counts))
            if self.item_history_category is not None:
                state["item_history"]["category"] = self.item_history_category
        if include_seen:
            state["seen_images"] = self.seen.state()
        return state

    def publish(self, *, wait: bool = False):
        if self._writer is not None and self._writer.is_alive():
            if not wait:
                return
            self._writer.join()
        self._published_at = time.monotonic()
        # The monitor reads per-group rows; the per-item history lives in the training state only.
        payload = {"version": 4, **self.state(include_seen=False)}
        payload.pop("item_history", None)
        def write():
            pending = self.path.with_suffix(".json.tmp")
            pending.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            # Windows refuses the replace while a reader has the target open.
            for attempt in range(10):
                try:
                    pending.replace(self.path)
                    return
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.2 * (attempt + 1))
        if wait:
            write()
        else:
            self._writer = threading.Thread(target=write, daemon=True)
            self._writer.start()
