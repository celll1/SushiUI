"""Concept refresh: move single unseen-this-epoch exposures of long-absent concepts forward.

Runs on a finished epoch plan (after tail packing). Walking the batches in order,
a concept whose last exposure is ``refresh_gap_batches`` behind becomes due; one of
its base exposures scheduled later in the epoch is moved to the due point. It goes
into a same-bucket batch with room inside ``refresh_window_batches``, else into a new
refresh batch opened at the due point. Total moves are capped at
``refresh_max_share`` of the epoch's samples. The walk is deterministic in the plan,
the seed and the carried-in gaps, so resume rebuilds the identical plan.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
import heapq
import json
import random

from .concept_support import concept_batch_key
from .sample_occurrence import make_occurrence, source_identity, stable_seed

REFRESH_VERSION = 1


def _source(pair):
    item, dataset = pair
    return str(getattr(dataset, "unique_id", "")), str(source_identity(item))


def _groups(item):
    return tuple(item.get("_concept_exposure_groups") or ())


def _raw(item):
    return {key: value for key, value in dict.items(item)
            if key not in ("_sample_occurrence", "_concept_tail_provenance", "_concept_refresh")}


def apply(plan, batch_size, config, epoch, seed, carry_in=None, *, pool=()):
    """Mutates ``plan`` (batches, labels, replay, member metadata, statistics, digest).

    ``pool`` holds refresh-only items (marked ``_concept_refresh_concept``). They are
    used first for their concept, in a per-epoch rotation of a seeded order, and add
    an exposure rather than moving one.
    """
    batches = [list(batch) for batch in plan.batches]
    n = len(batches)
    member_labels = (plan.member_labels if plan.member_labels is not None
                     else [[label] * len(batch) for label, batch in zip(plan.labels, batches)])
    member_labels = [list(labels) for labels in member_labels]
    member_replay = (plan.member_replay if plan.member_replay is not None
                     else [[repeated] * len(batch) for repeated, batch in zip(plan.replay, batches)])
    member_replay = [list(flags) for flags in member_replay]
    for rank, batch in enumerate(batches):
        for index, (item, dataset) in enumerate(batch):
            if "_sample_occurrence" not in item:
                kind = "replay" if member_replay[rank][index] else "base"
                batch[index] = make_occurrence((item, dataset), epoch=epoch, seed=seed,
                                               segment=f"source:{rank}", index=0, kind=kind)
    total_samples = sum(map(len, batches))
    cap = int(config.refresh_max_share * total_samples)
    gap, window = config.refresh_gap_batches, config.refresh_window_batches

    # Candidate exposures to move: base occurrences, indexed per concept by batch rank.
    candidates = defaultdict(list)
    for rank, batch in enumerate(batches):
        for index, (item, _dataset) in enumerate(batch):
            if item["_sample_occurrence"]["kind"] == "base" and not member_replay[rank][index]:
                for group in _groups(item):
                    candidates[group].append((rank, index))
    alive = [[True] * len(batch) for batch in batches]
    sizes = [len(batch) for batch in batches]
    replay_batch = [all(flags) and bool(flags) for flags in member_replay]
    sources = [{_source(pair) for pair in batch} for batch in batches]
    room = defaultdict(list)  # bucket -> sorted ranks that had room when last seen
    for rank, batch in enumerate(batches):
        if sizes[rank] < batch_size and not replay_batch[rank]:
            room[concept_batch_key(batch[0][0])].append(rank)
    added = defaultdict(list)     # rank -> refresh members appended to an existing batch
    opened = defaultdict(list)    # rank -> new refresh batches opened after that rank
    open_by_bucket = {}           # bucket -> (rank, batch list) of the newest open refresh batch

    pools = defaultdict(list)
    for pair in pool:
        pools[pair[0]["_concept_refresh_concept"]].append(pair)
    rotation = {}
    for group, members in pools.items():
        members.sort(key=lambda pair: stable_seed(seed, "concept-refresh-pool-v1", group, *_source(pair)))
        rotation[group] = stable_seed(seed, epoch, "concept-refresh-pool-v1", group) % len(members)
    pool_used = 0

    last_seen = {}
    for group, behind in (carry_in or {}).items():
        last_seen[group] = -int(behind)
    heap = []
    for group in set(candidates) | set(pools):
        last_seen.setdefault(group, 0)
        heapq.heappush(heap, (last_seen[group] + gap, group))
    moves, rows = 0, []
    filled = new_batches = unserved = 0

    def seen(group, rank):
        # The heap holds one due entry per concept; a stale entry is re-pushed when popped.
        if rank > last_seen.get(group, -10**12):
            last_seen[group] = rank

    def holds(target, group):
        return (any(alive[target][i] and group in _groups(item) for i, (item, _) in enumerate(batches[target]))
                or any(group in _groups(member[0]) for member in added.get(target, ())))

    def place(member, bucket, rank, source, group):
        nonlocal filled, new_batches
        ranks = room.get(bucket, [])
        start = bisect_right(ranks, rank - 1)
        for position in range(start, len(ranks)):
            target = ranks[position]
            if target >= rank + window:
                break
            if (sizes[target] >= batch_size or replay_batch[target] or source in sources[target]
                    or holds(target, group)):
                continue
            added[target].append(member)
            sizes[target] += 1
            sources[target].add(source)
            filled += 1
            return target
        current = open_by_bucket.get(bucket)
        if (current is not None and rank - current[0] < window and len(current[1]) < batch_size
                and source not in {_source(pair) for pair in current[1]}):
            current[1].append(member)
            return current[0]
        fresh = [member]
        opened[rank].append(fresh)
        open_by_bucket[bucket] = (rank, fresh)
        new_batches += 1
        return rank

    def _from_pool(group, rank, moves):
        """Next pool item of ``group`` placed at ``rank``; None when the pool is spent this epoch."""
        nonlocal pool_used
        members = pools.get(group)
        if not members or rotation.get(group) is None:
            return None
        start = rotation[group]
        pair = members[start]
        following = (start + 1) % len(members)
        rotation[group] = None if following == stable_seed(seed, epoch, "concept-refresh-pool-v1", group) % len(members) \
            else following
        item, dataset = pair
        raw = dict(item)
        raw["_concept_exposure_groups"] = (group,)
        member = make_occurrence((raw, dataset), epoch=epoch, seed=seed, segment=f"refresh:{group}",
                                 index=moves, kind="refresh")
        member[0]["_concept_refresh"] = {"concept": group, "pool": True}
        target = place(member, concept_batch_key(item), rank, _source(pair), group)
        rows.append((group, "pool", target))
        seen(group, target)
        pool_used += 1
        return moves + 1

    def _move(source_rank, source_index, group, rank, moves):
        original = batches[source_rank][source_index]
        source = _source(original)
        bucket = concept_batch_key(original[0])
        member = make_occurrence((_raw(original[0]), original[1]), epoch=epoch, seed=seed,
                                 segment=f"refresh:{group}", index=moves, kind="refresh")
        member[0]["_concept_refresh"] = {"concept": group, "from_batch": source_rank}
        alive[source_rank][source_index] = False
        sizes[source_rank] -= 1
        sources[source_rank].discard(source)
        if not replay_batch[source_rank]:
            ranks = room[bucket]
            position = bisect_right(ranks, source_rank)
            if not ranks or ranks[position - 1] != source_rank:
                ranks.insert(position, source_rank)
        target = place(member, bucket, rank, source, group)
        rows.append((group, source_rank, target))
        for other in _groups(original[0]):
            seen(other, target)
        return moves + 1

    for rank in range(n):
        for index, (item, _dataset) in enumerate(batches[rank]):
            if alive[rank][index]:
                for group in _groups(item):
                    seen(group, rank)
        for member in added.get(rank, ()):
            for group in _groups(member[0]):
                seen(group, rank)
        due = []
        while heap and heap[0][0] <= rank:
            _when, group = heapq.heappop(heap)
            current = last_seen[group] + gap
            if current > rank:
                heapq.heappush(heap, (current, group))
            else:
                due.append((last_seen[group], group))
        for _behind, group in sorted(due):
            served = False
            pool = candidates.get(group, ())
            lo = bisect_right(pool, (rank, len(batches[rank])))
            upcoming = next((entry[0] for entry in pool[lo:] if alive[entry[0]][entry[1]]), None)
            if upcoming is not None and upcoming - rank <= window:
                # Its own exposure arrives within the window anyway; the walk reaches it there.
                heapq.heappush(heap, (upcoming + gap, group))
                continue
            # ``pool`` here is the concept's movable dataset exposures, not the refresh pool.
            draw = random.Random(stable_seed(seed, epoch, "concept-refresh-v1", group, rank))
            for _sample in range(config.refresh_samples):
                if moves >= cap:
                    break
                used = _from_pool(group, rank, moves)
                if used is not None:
                    moves, served = used, True
                    continue
                choices = [entry for entry in pool[lo:] if alive[entry[0]][entry[1]]]
                if not choices:
                    break
                served = True
                source_rank, source_index = choices[draw.randrange(len(choices))]
                moves = _move(source_rank, source_index, group, rank, moves)
            if served:
                heapq.heappush(heap, (last_seen[group] + gap, group))
            else:
                # Later positions only shrink the pool and the cap only fills; the concept is done.
                unserved += 1

    out_batches, out_labels, out_replay = [], [], []
    for rank in range(n):
        batch = [pair for index, pair in enumerate(batches[rank]) if alive[rank][index]]
        labels = [label for index, label in enumerate(member_labels[rank]) if alive[rank][index]]
        flags = [flag for index, flag in enumerate(member_replay[rank]) if alive[rank][index]]
        for member in added.get(rank, ()):
            batch.append(member)
            labels.append(member[0]["_concept_refresh"]["concept"])
            flags.append(False)
        if batch:
            out_batches.append(batch)
            out_labels.append(labels)
            out_replay.append(flags)
        for fresh in opened.get(rank, ()):
            out_batches.append(fresh)
            out_labels.append([pair[0]["_concept_refresh"]["concept"] for pair in fresh])
            out_replay.append([False] * len(fresh))
    carry_out = {group: n - 1 - rank for group, rank in last_seen.items() if group in candidates or group in pools}
    plan.batches = out_batches
    plan.member_labels, plan.member_replay = out_labels, out_replay
    plan.labels = [group[0] if len(set(group)) == 1 else tuple(group) for group in out_labels]
    plan.replay = [all(flags) for flags in out_replay]
    plan.partial_batches = sum(len(batch) < batch_size for batch in out_batches)
    provenance = sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    plan.refresh = {"version": REFRESH_VERSION, "gap_batches": gap, "window_batches": window,
                    "max_share": config.refresh_max_share, "cap": cap, "moved_samples": moves - pool_used,
                    "pool_samples": pool_used, "pool_items": sum(map(len, pools.values())),
                    "filled_slots": filled, "new_batches": new_batches, "unserved_due": unserved,
                    "concepts_refreshed": len({row[0] for row in rows}),
                    "carry_in": dict(carry_in or {}), "carry_out": carry_out, "provenance_digest": provenance}
    plan.digest = sha256(json.dumps([plan.digest, provenance], separators=(",", ":")).encode()).hexdigest()
    return plan


def summary(refresh):
    """Loggable statistics without the per-concept carry tables."""
    return {key: value for key, value in refresh.items() if key not in ("carry_in", "carry_out")}
