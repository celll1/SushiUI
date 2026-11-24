"""Bounded, occurrence-preserving packing of compatible concept remainders."""

from collections import Counter, defaultdict
from copy import copy

from .concept_support import concept_batch_key


PACKER_VERSION = 1


def pack_tails(batches, labels, replay, batch_size, window, max_boundaries, *, start=0):
    if not (len(batches) == len(labels) == len(replay)):
        raise ValueError("Tail packing requires aligned batch metadata")
    if not 0 <= start <= len(batches) or batch_size < 1 or window < 1:
        raise ValueError("Invalid tail packing geometry or completed cursor")
    atoms, ranks, predecessors, boundaries = [], [], [], []
    previous, boundary, last = None, 0, {}
    for rank, (batch, label, repeated) in enumerate(zip(batches, labels, replay)):
        if not batch or len(batch) > batch_size:
            raise ValueError("Tail packing requires nonempty source batches within target BS")
        if label is not None:
            boundary += int(previous is not None and previous != label)
            previous = label
        boundaries.append(boundary)
        members = []
        for index, pair in enumerate(batch):
            item, dataset = pair
            source = str(dataset.unique_id), str(item["image_path"])
            aid = len(atoms)
            predecessors.append(last.get(source, -1))
            last[source] = aid
            atoms.append((pair, source, label, repeated, rank, index, len(batch),
                          concept_batch_key(item)))
            members.append(aid)
        if len({atoms[aid][1] for aid in members}) != len(members):
            raise ValueError("Tail packing source batch repeats the same image")
        if len({atoms[aid][7] for aid in members}) != 1:
            raise ValueError("Tail packing source batch has incompatible members")
        ranks.append(members)
    seen = bytearray(len(atoms))
    output, member_labels, member_replay, provenance = [], [], [], []
    moved = mixed = mixed_samples = 0
    sizes = Counter()

    def emit(ids, anchor):
        nonlocal moved, mixed, mixed_samples
        group_labels = [atoms[aid][2] for aid in ids]
        is_mixed = len(set(group_labels)) > 1
        mixed += int(is_mixed)
        mixed_samples += len(ids) if is_mixed else 0
        batch, meta = [], []
        for aid in ids:
            pair, source, label, repeated, rank, index, old_bs, _key = atoms[aid]
            if seen[aid] or (predecessors[aid] >= 0 and not seen[predecessors[aid]]):
                raise ValueError("Tail packing reversed a source occurrence or emitted it twice")
            seen[aid] = 1
            moved += int(rank != anchor)
            row = {"batch": rank, "member": index, "label": label, "replay": repeated,
                   "original_bs": old_bs, "source_order": aid}
            # OccurrenceItem.copy() loses lazy caption resolution; shallow copy preserves it.
            item = copy(pair[0])
            item["_concept_tail_provenance"] = row
            batch.append((item, pair[1]))
            meta.append(row)
        output.append(batch)
        member_labels.append(group_labels)
        member_replay.append([atoms[aid][3] for aid in ids])
        provenance.append(meta)
        sizes[len(ids)] += 1

    for rank in range(start):
        emit(ranks[rank], rank)
    for begin in range(start, len(ranks), window):
        end = min(begin + window, len(ranks))
        pools = defaultdict(list)
        for rank in range(begin, end):
            if len(ranks[rank]) < batch_size and labels[rank] is not None:
                pools[atoms[ranks[rank][0]][7]].extend(ranks[rank])
        for rank in range(begin, end):
            original = ranks[rank]
            if len(original) == batch_size or labels[rank] is None:
                emit(original, rank)
                continue
            candidates = pools[atoms[original[0]][7]]
            while any(not seen[aid] for aid in original):
                anchor = next(aid for aid in original if not seen[aid])
                chosen, used = [anchor], {atoms[anchor][1]}
                for same_only in (True, False):
                    for aid in candidates:
                        if len(chosen) == batch_size:
                            break
                        atom = atoms[aid]
                        if seen[aid] or atom[1] in used or (same_only and atom[2] != labels[rank]):
                            continue
                        if max_boundaries is not None and boundaries[atom[4]] - boundaries[rank] > max_boundaries:
                            continue
                        pred = predecessors[aid]
                        if pred >= 0 and not seen[pred]:
                            continue
                        chosen.append(aid)
                        used.add(atom[1])
                emit(chosen, rank)
            candidates[:] = [aid for aid in candidates if not seen[aid]]
    if sum(seen) != len(atoms):
        raise ValueError("Tail packing lost source occurrences")
    stats = {"version": PACKER_VERSION, "start_batch": start, "window_batches": window,
             "max_focus_boundaries": max_boundaries, "source_batches": len(batches),
             "execution_batches": len(output), "sample_count": len(atoms),
             "mean_bs": len(atoms) / len(output) if output else 0,
             "moved_samples": moved, "mixed_batches": mixed, "mixed_samples": mixed_samples,
             # String keys: the plan state is compared after a JSON round trip on resume.
             "bs_counts": {str(size): count for size, count in sorted(sizes.items())}}
    return output, member_labels, member_replay, provenance, stats


def resume_start(config, saved, state, gas, mnt, *, ledger=False, crop=False):
    """Validate an explicit off->on transition; never transplant a new plan's cursor."""
    if not config or not config.packed or not saved:
        return 0, False
    packing = saved.get("tail_packing")
    if packing:
        return packing["start_batch"], False
    if config.tail_packing_resume_policy != "remaining":
        return 0, False
    if (ledger or crop or gas != 1 or state.get("gradient_accumulation_steps") != 1
            or state.get("occurrence_gradients") or state.get("multi_noise_timesteps") != mnt
            or saved.get("config_hash") != config.source_config().fingerprint()
            or saved.get("version") != config.source_config().plan_version
            or state.get("batches_per_epoch") != saved.get("batch_count")
            or type(state.get("batch_idx")) is not int
            or not 0 <= state["batch_idx"] <= saved["batch_count"]):
        raise ValueError("Cannot pack remaining concept batches: source settings or completed boundary differ")
    return state["batch_idx"], True
