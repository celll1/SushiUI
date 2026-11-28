"""Supplement entries collected after an epoch was planned, inserted after the resume cursor.

An epoch's plan is built from the supplement journal prefix present when it started
(``base_entries``). A later restart inserts the entries collected since then as new
batches after its cursor and records the round, so each restart replays earlier rounds
exactly and the completed prefix never changes.
"""
from collections import defaultdict
import random

from .concept_batch_order import (_digest, _exposure_bucket, _item_id, _make_batches,
                                  _segment_multiplicities, classify_late_items)
from .exposure_resolution import for_config
from .sample_occurrence import make_occurrence, stable_seed

APPEND_VERSION = 1
SEQ = "_concept_supplement_seq"


def entry_count(pairs):
    """Journal entries covered by ``pairs``: one past the highest supplement sequence number."""
    return max((pair[0][SEQ] for pair in pairs if SEQ in pair[0]), default=-1) + 1


def split(pairs, limit):
    """Items below ``limit`` (and all non-supplement items) and the later supplement items."""
    if limit is None:
        return list(pairs), []
    base, late = [], []
    for pair in pairs:
        seq = pair[0].get(SEQ)
        (base if seq is None or seq < limit else late).append(pair)
    return base, late


class _Covered:
    def __init__(self, dataset, items):
        self.unique_id, self.items = dataset.unique_id, items


def covered_datasets(datasets, upto):
    """``datasets`` as they were with only the first ``upto`` supplement entries."""
    from .concept_supplement import DATASET_ID
    result = []
    for dataset in datasets:
        if str(dataset.unique_id) != DATASET_ID:
            result.append(dataset)
            continue
        items = [item for item in dataset.items if item.get(SEQ, upto) < upto]
        if items:
            result.append(_Covered(dataset, items))
    return result


def start(plan, base_entries):
    plan.append = {"version": APPEND_VERSION, "base_entries": base_entries, "rounds": []}


def _labels(plan, rank):
    names = plan.member_labels[rank] if plan.member_labels is not None else [plan.labels[rank]]
    return {name for name in names if isinstance(name, str)}


def _exposures(pairs, name, segment, batch_size, config, epoch, seed, resolutions):
    rng = lambda index: random.Random(stable_seed(seed, epoch, segment, index, "concept-append-batches-v1"))
    if not config.occurrences:
        return _make_batches(list(pairs), batch_size, rng(0))
    base = [make_occurrence(pair, epoch=epoch, seed=seed, segment=segment, index=0, kind="base") for pair in pairs]
    batches = _make_batches(base, batch_size, rng(0))
    if config.multiplied and name is not None:
        counts = _segment_multiplicities(pairs, config, epoch, seed)
        for index in range(1, max(counts.values())):
            repeated = [make_occurrence(pair, epoch=epoch, seed=seed, segment=segment, index=index, kind="multiplier",
                                        bucket=_exposure_bucket(resolutions, pair, epoch, seed, index))
                        for pair in pairs if counts[_item_id(pair)] > index]
            batches.extend(_make_batches(repeated, batch_size, rng(index)))
    if config.packed and name is not None and len(batches) > 1:
        from .concept_tail_packing import pack_tails
        packed = pack_tails(batches, [name] * len(batches), [False] * len(batches), batch_size,
                            config.tail_packing_window_batches, None)[0]
        # Provenance rows index the base plan's source batches; this block has none there.
        for batch in packed:
            for pair in batch:
                dict.pop(pair[0], "_concept_tail_provenance", None)
        batches = packed
    return batches


def add_round(plan, late, lower, upto, cursor, batch_size, config, epoch, seed):
    """Insert supplement items with ``lower <= seq < upto`` at or after ``cursor``.

    A concept's batches go right after its first remaining run of batches, keeping its
    focus segment contiguous; a concept with no batch left this epoch, and background
    items, go to a seeded position in the remaining range. Refresh-pool items stay out.
    """
    if not 0 <= cursor <= len(plan.batches):
        raise ValueError("Concept append cursor out of range")
    members = sorted((pair for pair in late if lower <= pair[0][SEQ] < upto
                      and not pair[0].get("_concept_refresh_only")), key=_item_id)
    index = len(plan.append["rounds"])
    total = len(plan.batches)
    first = {}
    for rank in range(cursor, total):
        for name in _labels(plan, rank):
            first.setdefault(name, rank)
    eligible = {name for rank in range(total) for name in _labels(plan, rank)}
    groups = defaultdict(list)
    for pair, name in classify_late_items(members, config, eligible, seed):
        groups[name].append(pair)
    resolutions = for_config(config)
    inserts = []
    for order, name in enumerate(sorted(groups, key=lambda value: (value is None, value or ""))):
        segment = f"append:{index}:{'background' if name is None else name}"
        batches = _exposures(groups[name], name, segment, batch_size, config, epoch, seed, resolutions)
        if name in first:
            rank = first[name]
            while rank + 1 < total and name in _labels(plan, rank + 1):
                rank += 1
            position = rank + 1
        else:
            position = cursor + stable_seed(seed, epoch, "concept-append-v1", segment) % (total - cursor + 1)
        inserts.append((position, order, name, batches))
    rows = []
    for position, _order, name, batches in sorted(inserts, key=lambda row: (row[0], row[1]), reverse=True):
        plan.batches[position:position] = batches
        plan.labels[position:position] = [name] * len(batches)
        plan.replay[position:position] = [False] * len(batches)
        if plan.member_labels is not None:
            plan.member_labels[position:position] = [[name] * len(batch) for batch in batches]
        if plan.member_replay is not None:
            plan.member_replay[position:position] = [[False] * len(batch) for batch in batches]
        rows.append([position, name, [[list(_item_id(pair)), (pair[0].get("_sample_occurrence") or {}).get("id")]
                                      for batch in batches for pair in batch]])
    added = sum(len(row[2]) for row in rows)
    plan.partial_batches = sum(len(batch) < batch_size for batch in plan.batches)
    record = {"upto": upto, "cursor": cursor, "items": len(members), "samples": added,
              "batches": len(plan.batches) - total, "concepts": sum(name is not None for name in groups),
              "background_items": len(groups.get(None, ())), "digest": _digest(rows)}
    plan.append["rounds"].append(record)
    plan.digest = _digest([plan.digest, "append", record])
    return record


def replay(plan, late, saved, batch_size, config, epoch, seed):
    """Re-apply the saved rounds; returns the supplement sequence they cover."""
    lower = saved["base_entries"]
    for record in saved["rounds"]:
        add_round(plan, late, lower, record["upto"], record["cursor"], batch_size, config, epoch, seed)
        lower = record["upto"]
    return lower
