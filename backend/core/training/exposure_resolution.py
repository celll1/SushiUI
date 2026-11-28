"""Base-resolution choice for repeated concept exposures, relative to the item's own bucket."""
import math
import random

BIASES = ("near_reference", "uniform", "prefer_down", "prefer_up")
_BIAS_STEP = math.log(1.25)
_INSTALLED = None


def install(resolutions):
    """Bind the trainer's bucket configuration for concept planning in this process."""
    global _INSTALLED
    _INSTALLED = resolutions


def installed():
    return _INSTALLED


def for_config(config):
    if not config.varies_resolution:
        return None
    if _INSTALLED is None:
        raise ValueError("concept_batch_order.exposure_resolution_mode=vary requires resize bucketing "
                         "with its base resolutions configured")
    return _INSTALLED


def validate(mode, scale_min, scale_max, bias, extra=()):
    if mode not in ("off", "vary"):
        raise ValueError("concept_batch_order.exposure_resolution_mode must be off or vary")
    for name, value in (("scale_min", scale_min), ("scale_max", scale_max)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"concept_batch_order.exposure_resolution_{name} must be a finite number")
    if not 0.25 <= scale_min <= 1 <= scale_max <= 4:
        raise ValueError("concept_batch_order exposure resolution range must satisfy 0.25 <= min <= 1 <= max <= 4")
    if bias not in BIASES:
        raise ValueError(f"concept_batch_order.exposure_resolution_bias must be one of {', '.join(BIASES)}")
    if (not isinstance(extra, (list, tuple)) or len(extra) > 8 or len(set(extra)) != len(extra)
            or any(type(value) is not int or not 256 <= value <= 8192 for value in extra)):
        raise ValueError("concept_batch_order.exposure_resolution_extra_resolutions must be up to 8 distinct "
                         "integers in [256, 8192]")


def weight(scale, bias):
    if bias == "uniform":
        return 1.0
    if bias == "near_reference":
        return math.exp(-(math.log(scale) / _BIAS_STEP) ** 2)
    return math.exp((1 if bias == "prefer_up" else -1) * math.log(scale) / _BIAS_STEP)


def candidates(width, height, reference, bucket_lists, divisibility, scale_min, scale_max, extra_lists=None):
    """(bucket, scale) per base resolution: scale is the side ratio to the reference bucket.

    The reference bucket is always a candidate. Others must lie in the scale range and
    never enlarge the source image beyond scale_max; a reference that already enlarges
    the source admits no larger candidate. Extra (repeat-only) resolutions are offered
    only when the source fills their bucket without enlargement.
    """
    from .bucketing import get_bucket_for_image_size
    enlarged = max(reference.width / width, reference.height / height) > 1 + 1e-6
    result, seen = [(reference, 1.0)], {(reference.width, reference.height)}
    options = [(buckets, False) for buckets in bucket_lists.values()]
    options += [(buckets, True) for buckets in (extra_lists or {}).values()]
    for buckets, extra in options:
        bucket = get_bucket_for_image_size(width, height, buckets, divisibility=divisibility)
        if (bucket.width, bucket.height) in seen:
            continue
        scale = math.sqrt(bucket.area / reference.area)
        source_scale = max(bucket.width / width, bucket.height / height)
        if (scale_min - 1e-9 <= scale <= scale_max + 1e-9
                and source_scale <= (1.0 if extra else scale_max) + 1e-9
                and not (enlarged and scale > 1)):
            seen.add((bucket.width, bucket.height))
            result.append((bucket, scale))
    return sorted(result, key=lambda pair: pair[1])


def probabilities(choices, bias):
    weights = [weight(scale, bias) for _, scale in choices]
    total = sum(weights)
    return [value / total for value in weights]


class ExposureResolutions:
    """Deterministic per-exposure bucket choice for one bucket configuration.

    Bucketing overwrites item width/height with the bucket, so source sizes are read
    from the manager's records; an item without one keeps its bucket.
    """

    def __init__(self, manager, scale_min, scale_max, bias, extra_resolutions=()):
        from .bucketing import BucketManager
        self.manager = manager
        self.scale_min, self.scale_max, self.bias = scale_min, scale_max, bias
        # Same bucket generator as the run's manager, never used to assign an item's own bucket.
        self.extra_lists = (BucketManager(sorted(extra_resolutions), divisibility=manager.divisibility).bucket_lists
                            if extra_resolutions else {})
        self._sources = None
        self._cache = {}

    def _source(self, pair):
        if self._sources is None:
            self._sources = {(str(info.get("dataset_unique_id")), str(info["image_path"])):
                             (int(info["original_width"]), int(info["original_height"]))
                             for infos in self.manager.buckets.values() for info in infos}
        item, dataset = pair
        return self._sources.get((str(getattr(dataset, "unique_id", item.get("dataset_unique_id"))),
                                  str(item.get("image_path"))))

    def choices(self, pair):
        from .bucketing import BucketResolution
        item = pair[0]
        reference = BucketResolution(int(item.get("bucket_width") or item["width"]),
                                     int(item.get("bucket_height") or item["height"]))
        source = self._source(pair)
        if source is None:
            return [(reference, 1.0)], [1.0]
        key = (*source, reference.width, reference.height)
        if key not in self._cache:
            found = candidates(*source, reference, self.manager.bucket_lists, self.manager.divisibility,
                               self.scale_min, self.scale_max, self.extra_lists)
            self._cache[key] = found, probabilities(found, self.bias)
        return self._cache[key]

    def choose(self, pair, seed):
        found, weights = self.choices(pair)
        if len(found) == 1:
            return found[0][0]
        return random.Random(seed).choices([bucket for bucket, _ in found], weights)[0]

    def signature(self, items=None):
        """Everything a cached plan's exposure buckets depend on besides the items.

        With ``items``, only their source sizes count: records of other items cannot move them.
        """
        import hashlib
        import json
        self._source(({}, None))
        lists = {str(key): [(b.width, b.height) for b in values] for key, values in sorted(self.manager.bucket_lists.items())}
        extra = {str(key): [(b.width, b.height) for b in values] for key, values in sorted(self.extra_lists.items())}
        recorded = self._sources
        if items is not None:
            keys = {(str(getattr(dataset, "unique_id", item.get("dataset_unique_id"))), str(item.get("image_path")))
                    for item, dataset in items}
            recorded = {key: value for key, value in recorded.items() if key in keys}
        sources = hashlib.sha256(json.dumps(sorted(recorded.items())).encode()).hexdigest()
        return dict(bucket_lists=lists, extra_bucket_lists=extra, divisibility=self.manager.divisibility,
                    scale=[self.scale_min, self.scale_max], bias=self.bias, sources=sources)

    def all_buckets(self):
        """Every bucket a repeated exposure of a bucketed item can be moved to."""
        result = set()
        for key, infos in self.manager.buckets.items():
            reference = key[0] if isinstance(key, tuple) else key
            for info in infos:
                found = candidates(int(info["original_width"]), int(info["original_height"]), reference,
                                   self.manager.bucket_lists, self.manager.divisibility,
                                   self.scale_min, self.scale_max, self.extra_lists)
                result.update(bucket for bucket, _ in found)
        return result
