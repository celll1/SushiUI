"""Concept supplement entries streamed into a running epoch.

Supplement entries never enter an epoch's planned (cached) batches; only the
refresh pool below ``pool_entries`` does, for the refresh pass. Each round takes
the oldest unconsumed entries within a sample budget, fills vacancies of batches
after the cursor first and inserts new batches for the rest, all inside a horizon.
Rounds are recorded in the plan state, so a restart replays them exactly.
"""
from collections import Counter, defaultdict
import math

from .concept_batch_order import (_digest, _exposure_bucket, _item_id, _segment_multiplicities,
                                  classify_late_items)
from .concept_support import concept_batch_key
from .exposure_resolution import for_config
from .implied_tag_dropout import attach_position
from .sample_occurrence import make_occurrence, source_identity

APPEND_VERSION = 2
SEQ = "_concept_supplement_seq"


def entry_count(pairs):
    """Journal entries covered by ``pairs``: one past the highest supplement sequence number."""
    return max((pair[0][SEQ] for pair in pairs if SEQ in pair[0]), default=-1) + 1


def _streamed(item):
    return SEQ in item and not item.get("_concept_refresh_only")


def split(pairs, pool_entries, first):
    """Planned items (dataset items and the refresh pool below ``pool_entries``) and streamed entries from ``first``."""
    planned, stream = [], []
    for pair in pairs:
        item = pair[0]
        if SEQ not in item:
            planned.append(pair)
        elif item.get("_concept_refresh_only"):
            if pool_entries is None or item[SEQ] < pool_entries:
                planned.append(pair)
        elif item[SEQ] >= first:
            stream.append(pair)
    stream.sort(key=lambda pair: pair[0][SEQ])
    return planned, stream


def start(plan, pool_entries, first):
    plan.append = {"version": APPEND_VERSION, "pool_entries": pool_entries, "start": first, "rounds": []}


def consumed(append):
    """Journal position below which streamed entries are consumed."""
    return append["rounds"][-1]["upto"] if append["rounds"] else append["start"]


def _ensure_members(plan):
    if plan.member_labels is None:
        plan.member_labels = [[label] * len(batch) for label, batch in zip(plan.labels, plan.batches)]
    if plan.member_replay is None:
        plan.member_replay = [[flag] * len(batch) for flag, batch in zip(plan.replay, plan.batches)]


def _source(pair):
    return str(getattr(pair[1], "unique_id", "")), str(source_identity(pair[0]))


def plan_concepts(plan) -> set:
    """Concept names the plan's batches are labelled with."""
    names = set()
    for label in plan.labels:
        names.update(name for name in (label if isinstance(label, tuple) else (label,)) if isinstance(name, str))
    return names


def add_round(plan, stream, available, cursor, batch_size, config, epoch, seed, *, share, horizon):
    """Stream entries below ``available`` into [cursor, cursor + horizon); returns the record or None.

    The sample budget keeps streamed samples within ``share`` of the range. Exposures
    (base, then multiplier draws) get evenly spread targets in the range; each goes to
    the first vacancy at or after its target whose bucket fits one of its exposure
    resolutions, else into a new batch inserted at its target.
    """
    if not 0 <= cursor <= len(plan.batches):
        raise ValueError("Concept stream cursor out of range")
    lower = consumed(plan.append)
    pending = [pair for pair in stream if lower <= pair[0][SEQ] < available]
    end = min(len(plan.batches), cursor + horizon)
    if not pending or end <= cursor or not 0 < share < 1:
        return None
    local = streamed = 0
    for batch in plan.batches[cursor:end]:
        for item, _ in batch:
            if _streamed(item):
                streamed += 1
            else:
                local += 1
    budget = math.floor(share / (1 - share) * local) - streamed
    named = classify_late_items(pending, config, plan_concepts(plan), seed)
    taken, upto = [], available
    for pair, name in named:
        count = (_segment_multiplicities([pair], config, epoch, seed)[_item_id(pair)]
                 if config.multiplied and name is not None else 1)
        if count > budget:
            upto = pair[0][SEQ]
            break
        budget -= count
        taken.append((pair, name, count))
    if not taken:
        return None
    # Implied-tag dropout of streamed entries uses the table for the journal entries this round sees;
    # ``available`` is recorded, so a replayed round resolves the same table.
    attach_position([pair[0] for pair, _, _ in taken], available)
    index = len(plan.append["rounds"])
    segment = f"stream:{index}"
    resolutions = for_config(config)
    width = end - cursor
    exposures = [(k, entry) for k in range(max(count for _, _, count in taken))
                 for entry, (_, _, count) in enumerate(taken) if k < count]
    _ensure_members(plan)
    batches = plan.batches
    keys = {}
    held = {}
    # Entry -> doubled position of its latest exposure: existing batch p is 2p+1,
    # a batch inserted before p is 2p, so later exposures stay after earlier ones.
    after = {}
    filled, leftovers, rows = 0, [], []
    for order, (k, entry) in enumerate(exposures):
        pair, name, _ = taken[entry]
        options = [None]
        if k and resolutions is not None:
            chosen = _exposure_bucket(resolutions, pair, epoch, seed, k)
            options = [chosen] + [bucket for bucket, _ in resolutions.choices(pair)[0] if bucket != chosen]
        elif k:
            options = [_exposure_bucket(resolutions, pair, epoch, seed, k)]
        by_key = {}
        for bucket in options:
            member = make_occurrence(pair, epoch=epoch, seed=seed, segment=segment, index=k,
                                     kind="multiplier" if k else "base", bucket=bucket)
            by_key.setdefault(concept_batch_key(member[0]), member)
        source = _source(pair)
        target = cursor + order * width // len(exposures)
        first = max(target, (after[entry] + 1) // 2 if entry in after else cursor)
        placed = None
        for position in range(first, end):
            batch = batches[position]
            if not batch or len(batch) >= batch_size:
                continue
            if position not in keys:
                keys[position] = concept_batch_key(batch[0][0])
                held[position] = {_source(member) for member in batch}
            if keys[position] in by_key and source not in held[position]:
                placed = position
                break
        if placed is not None:
            batches[placed].append(by_key[keys[placed]])
            held[placed].add(source)
            plan.member_labels[placed].append(name)
            plan.member_replay[placed].append(False)
            after[entry] = 2 * placed + 1
            filled += 1
            rows.append(["fill", placed, list(_item_id(pair)), k])
        else:
            lowest = (after[entry] + 2) // 2 if entry in after else cursor
            position = max(target, lowest)
            member = next(iter(by_key.values()))
            leftovers.append((position, lowest, order, name, source, member))
            after[entry] = 2 * position
    groups = defaultdict(list)
    for row in leftovers:
        groups[concept_batch_key(row[5][0])].append(row)
    new = []
    for key in sorted(groups, key=str):
        open_batches = []
        # Join the latest batch of the bucket that is not before this exposure's earliest allowed position.
        for position, lowest, order, name, source, member in groups[key]:
            home = next((candidate for candidate in reversed(open_batches) if candidate[0] >= lowest
                         and len(candidate[2]) < batch_size and source not in candidate[3]), None)
            if home is None:
                home = [position, order, [], set(), []]
                open_batches.append(home)
                new.append(home)
            home[2].append(member)
            home[3].add(source)
            home[4].append(name)
    for position, order, members, _, names in sorted(new, key=lambda row: (row[0], row[1]), reverse=True):
        batches[position:position] = [members]
        plan.member_labels[position:position] = [names]
        plan.member_replay[position:position] = [[False] * len(members)]
        plan.labels[position:position] = [None]
        plan.replay[position:position] = [False]
        rows.append(["batch", position, [list(_item_id(pair)) for pair in members]])
    for position in range(cursor, end + len(new)):
        names = plan.member_labels[position]
        plan.labels[position] = names[0] if len(set(names)) == 1 else tuple(names)
        plan.replay[position] = all(plan.member_replay[position])
    plan.partial_batches = sum(len(batch) < batch_size for batch in batches)
    record = {"available": available, "upto": upto, "cursor": cursor, "share": share, "horizon": horizon,
              "items": len(taken), "samples": len(exposures), "filled": filled, "batches": len(new),
              "concepts": len({name for _, name, _ in taken if name is not None}), "digest": _digest(rows)}
    plan.append["rounds"].append(record)
    plan.digest = _digest([plan.digest, "append", record])
    return record


def replay(plan, stream, saved, batch_size, config, epoch, seed):
    """Re-apply the saved rounds with their recorded share and horizon; False at the first that differs.

    The caller's plan-state comparison then decides how to continue.
    """
    for record in saved["rounds"]:
        again = add_round(plan, stream, record["available"], record["cursor"], batch_size, config, epoch, seed,
                          share=record["share"], horizon=record["horizon"])
        if again is None or again["digest"] != record["digest"]:
            return False
    return True


def trained(plan, position):
    """Streamed journal positions whose every exposure lies before ``position``."""
    total, before = Counter(), Counter()
    for rank, batch in enumerate(plan.batches):
        for item, _ in batch:
            if _streamed(item):
                total[item[SEQ]] += 1
                if rank < position:
                    before[item[SEQ]] += 1
    return sorted(seq for seq, count in total.items() if before[seq] == count)
