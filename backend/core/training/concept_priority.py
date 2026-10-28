"""Checkpoint-bound permutations of complete, occurrence-connected batches."""

from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import json

from .sample_occurrence import source_identity


VERSION = 1


def history_item_key(item, dataset):
    source = [str(dataset.unique_id), str(source_identity(item))]
    return sha256(json.dumps(source, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _sources(plan):
    return [tuple(history_item_key(item, dataset) for item, dataset in batch) for batch in plan.batches]


def _validate_permutation(plan, order, sources):
    size = len(plan.batches)
    if (not isinstance(order, list) or len(order) != size
            or any(type(index) is not int or not 0 <= index < size for index in order)
            or len(set(order)) != size):
        raise ValueError("Invalid concept exposure priority permutation")
    positions = [0] * size
    for rank, index in enumerate(order):
        positions[index] = rank
        if (plan.labels[rank] is None) != (plan.labels[index] is None):
            raise ValueError("Concept exposure priority moved a background slot")
        if plan.labels[rank] is None and rank != index:
            raise ValueError("Concept exposure priority moved a background batch")
    previous = {}
    for index, keys in enumerate(sources):
        for key in keys:
            if key in previous and positions[previous[key]] > positions[index]:
                raise ValueError("Concept exposure priority reversed source occurrences")
            previous[key] = index


def _order(plan, tracker, config, sources):
    focus = [index for index, label in enumerate(plan.labels) if label is not None]
    parent = {index: index for index in focus}

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    last = {}
    groups = defaultdict(set)
    for index, (batch, label) in enumerate(zip(plan.batches, plan.labels)):
        for (item, _), key in zip(batch, sources[index]):
            for group in item.get("_concept_exposure_groups", ()):
                groups[group].add(key)
            if key in last:
                previous = last[key]
                if (label is None) != (plan.labels[previous] is None):
                    raise ValueError("Concept exposure source appears in focus and background")
                if label is not None:
                    parent[root(index)] = root(previous)
            last[key] = index
    components = defaultdict(list)
    for index in focus:
        components[root(index)].append(index)

    def score(indices):
        keys = {key for index in indices for key in sources[index]}
        names = {group for index in indices for item, _ in plan.batches[index]
                 for group in item.get("_concept_exposure_groups", ())}
        concept_scores = []
        for name in sorted(names):
            count = tracker.counts[name]
            if type(count) is not int or count < 0:
                raise ValueError("Invalid concept exposure history count")
            concept_scores.append(Fraction(count, max(1, len(groups[name])))
                                  if config.exposure_priority == "least_mean" else Fraction(count))
        concept = sum(concept_scores, Fraction()) / max(1, len(concept_scores))
        observed = Fraction(sum(tracker.item_counts[key] for key in keys), max(1, len(keys)))
        return concept, observed, indices[0]

    ordered_focus = [index for component in sorted(components.values(), key=score) for index in component]
    order = list(range(len(plan.batches)))
    for slot, index in zip(focus, ordered_focus):
        order[slot] = index
    return order


def prioritize_plan(plan, tracker, config, epoch, *, saved=None):
    if config.exposure_priority == "off":
        return plan
    if plan.exposure_priority is not None:
        return plan
    if tracker is None or tracker.item_history_start_step is None:
        raise ValueError("Concept exposure priority requires sample history tracking")
    sources = _sources(plan)
    if saved is not None:
        if (not isinstance(saved, dict) or set(saved) != {
                "version", "epoch", "mode", "input_digest", "permutation", "item_history_start_step"}
                or type(saved["version"]) is not int or saved["version"] != VERSION or type(saved["epoch"]) is not int
                or saved["epoch"] != epoch or saved["mode"] != config.exposure_priority
                or saved["input_digest"] != plan.digest
                or type(saved["item_history_start_step"]) is not int
                or saved["item_history_start_step"] != tracker.item_history_start_step
                or not isinstance(saved["permutation"], list)):
            raise ValueError("Cannot resume concept exposure priority: epoch/source/history differs")
        decision = {**saved, "permutation": list(saved["permutation"])}
    else:
        decision = dict(version=VERSION, epoch=epoch, mode=config.exposure_priority,
                        input_digest=plan.digest, permutation=_order(plan, tracker, config, sources),
                        item_history_start_step=tracker.item_history_start_step)
    order = decision["permutation"]
    _validate_permutation(plan, order, sources)
    batches = [plan.batches[index] for index in order]
    labels = [plan.labels[index] for index in order]
    replay = [plan.replay[index] for index in order]
    from .concept_batch_order import _batch_digest
    return replace(plan, batches=batches, labels=labels, replay=replay,
        member_labels=([plan.member_labels[index] for index in order] if plan.member_labels is not None else None),
        member_replay=([plan.member_replay[index] for index in order] if plan.member_replay is not None else None),
        digest=_batch_digest(batches, labels, replay), exposure_priority=decision)
