"""Supplement entries collected after an epoch was planned: insertion, replay and resume admission."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.training import concept_append
from core.training.base_trainer import BaseTrainer
from core.training.concept_batch_order import ConceptOrderConfig, build_concept_batch_plan
from core.training.concept_support import concept_batch_key
from concept_dataset_restart_test import context, guard  # noqa: F401  (fixture)

SEQ = concept_append.SEQ


class Supplement:
    unique_id = "concept_supplement"


class Local:
    unique_id = "local"


def item(path, hero, width=512, seq=None):
    row = dict(image_path=path, width=width, height=512, bucket_width=width, bucket_height=512,
               raw_caption=f"hero {hero}", is_tags_format=True,
               tag_data=[dict(tag=f"hero_{hero}", category="Character")])
    if seq is not None:
        row[SEQ] = seq
    return row


def pairs(supplement=12):
    local = [(item(f"local/{i}.png", i % 4, 512 + 256 * (i % 2)), Local()) for i in range(40)]
    late = [(item(f"supp/{i}.png", i % 5, seq=i), Supplement()) for i in range(supplement)]
    return local + late


CONFIGS = [dict(),
           dict(batch_multiplier_mode="uniform_int", batch_multiplier_min=1, batch_multiplier_max=3),
           dict(batch_multiplier=2, tail_packing_mode="bounded_window", tail_packing_window_batches=4,
                refresh_mode="on", refresh_gap_batches=3, refresh_max_share=0.5)]


def plan_for(cfg, base, cursor=None, upto=None, saved=None):
    items, late = concept_append.split(pairs(), base)
    plan = build_concept_batch_plan(items, 4, cfg, 0, 11)
    concept_append.start(plan, base)
    if saved is not None:
        concept_append.replay(plan, late, saved, 4, cfg, 0, 11)
    if cursor is not None:
        lower = saved["rounds"][-1]["upto"] if saved and saved["rounds"] else base
        concept_append.add_round(plan, late, lower, upto, cursor, 4, cfg, 0, 11)
    return plan


def signature(plan, cfg):
    return plan.state(cfg, 11, None), [[(i["image_path"], i.get("_sample_occurrence")) for i, _ in b] for b in plan.batches]


@pytest.mark.parametrize("extra", CONFIGS)
def test_round_keeps_prefix_and_adds_every_late_exposure(extra):
    cfg = ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1, **extra))
    before = plan_for(cfg, 4)
    cursor = len(before.batches) // 2
    after = plan_for(cfg, 4, cursor, 12)
    assert signature(after, cfg)[1][:cursor] == signature(before, cfg)[1][:cursor]
    added = Counter(i["image_path"] for b in after.batches for i, _ in b) - \
        Counter(i["image_path"] for b in before.batches for i, _ in b)
    assert set(added) == {f"supp/{i}.png" for i in range(4, 12)}
    if cfg.multiplied:
        assert max(added.values()) > 1
    for batch in after.batches:
        assert 0 < len(batch) <= 4 and len({concept_batch_key(i) for i, _ in batch}) == 1
    record = after.append["rounds"][0]
    assert (record["upto"], record["cursor"], record["items"]) == (12, cursor, 8)
    assert record["samples"] == sum(added.values())
    assert len(after.batches) - len(before.batches) == record["batches"]
    for rank, batch in enumerate(after.batches):
        late_here = [i for i, _ in batch if i.get(SEQ, -1) >= 4]
        if late_here:
            assert rank >= cursor
            names = {n for i in late_here for n in i["_concept_exposure_groups"]}
            assert after.labels[rank] in (names or {None})


@pytest.mark.parametrize("extra", CONFIGS)
def test_saved_rounds_replay_to_the_same_plan(extra):
    cfg = ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1, **extra))
    first = plan_for(cfg, 4, 3, 8)
    second = plan_for(cfg, 4, 5, 12, saved=deepcopy(first.append))
    replayed = plan_for(cfg, 4, saved=deepcopy(second.append))
    assert signature(replayed, cfg) == signature(second, cfg)
    assert [r["cursor"] for r in second.append["rounds"]] == [3, 5]


def test_concept_new_to_the_epoch_needs_the_minimum_item_count():
    for minimum, expected in ((2, "hero 4"), (3, None)):
        cfg = ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=minimum))
        plan = plan_for(cfg, 4, 0, 12)
        labels = {plan.labels[r] for r, b in enumerate(plan.batches) for i, _ in b if i["image_path"] in ("supp/4.png", "supp/9.png")}
        assert labels == {expected}


def test_inserted_concept_batches_follow_its_remaining_run():
    cfg = ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1, focus_batches=8))
    before = plan_for(cfg, 0)
    after = plan_for(cfg, 0, 0, 12)
    inserted = [any(i.get(SEQ) is not None for i, _ in b) for b in after.batches]
    starts = [r for r, flag in enumerate(inserted) if flag and (r == 0 or not inserted[r - 1])]
    # With the cursor at 0 every planned concept still has batches, so its block extends a run of it.
    planned = [r for r in starts if after.labels[r] in set(before.labels)]
    assert planned and all(r > 0 and after.labels[r - 1] == after.labels[r] for r in planned)
    assert sum(inserted) == len(after.batches) - len(before.batches)


def admission_scope(tmp_path, covered, current):
    scope = context(tmp_path, changed=False)
    owner = scope["self"]
    local = SimpleNamespace(unique_id="local", items=[{"image_path": f"local/{i}.png"} for i in range(3)])
    supplement = SimpleNamespace(unique_id="concept_supplement",
                                 items=[{"image_path": f"supp/{i}.png", SEQ: i} for i in range(current)])
    owner._compute_dataset_fingerprint = BaseTrainer._compute_dataset_fingerprint.__get__(owner)
    saved_fp = owner._compute_dataset_fingerprint(concept_append.covered_datasets([local, supplement], covered))
    owner._dataset_fingerprint = owner._compute_dataset_fingerprint([local, supplement])
    owner._concept_append_enabled = True
    owner._concept_supplement_entries = current
    owner._concept_append_admitted = {}
    owner._resume_dataset_fingerprint = None
    owner._concept_preview_limit = None
    state = scope["resume_training_state"]
    state.update(dataset_fingerprint=saved_fp)
    state["concept_batch_plan"]["append"] = {"version": 1, "base_entries": 2,
                                             "rounds": [{"upto": covered, "cursor": 3}]}
    scope.update(datasets=[local, supplement], batches_per_epoch=30)
    return scope, state


def test_supplement_growth_resumes_the_saved_cursor(guard, tmp_path):
    scope, state = admission_scope(tmp_path, covered=4, current=9)
    exec(guard, scope)
    assert scope["resume_training_state"] is state
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (4, 24)
    assert not scope["self"]._resume_structure_changed
    assert scope["self"]._concept_append_admitted == {4: state["concept_batch_plan"]["append"]}
    assert scope["self"]._concept_preview_limit == 2


def test_other_dataset_changes_still_restart_the_epoch(guard, tmp_path):
    scope, state = admission_scope(tmp_path, covered=4, current=9)
    scope["datasets"][0].items.append({"image_path": "local/new.png"})
    scope["self"]._dataset_fingerprint = scope["self"]._compute_dataset_fingerprint(scope["datasets"])
    exec(guard, scope)
    assert scope["resume_training_state"] is None
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (0, 0)
    assert scope["self"]._concept_append_admitted == {}


class LiveSupplement:
    """Journal stand-in: entries arrive while the epoch runs."""
    unique_id = "concept_supplement"

    def __init__(self, entries, loaded):
        self.entries, self.items = entries, [dict(row) for row in entries[:loaded]]

    def load_new_entries(self, epoch):
        new = [dict(row) for row in self.entries[len(self.items):]]
        self.items.extend(new)
        return new


def test_live_round_replays_at_restart():
    from core.training.bucketing import BucketManager
    cfg = ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1, batch_multiplier=2,
                                        tail_packing_mode="bounded_window", tail_packing_window_batches=4))
    local = [(item(f"local/{i}.png", i % 4, 512), Local()) for i in range(40)]
    entries = [item(f"supp/{i}.png", i % 5, seq=i) for i in range(12)]
    supplement = LiveSupplement(entries, 4)
    owner = SimpleNamespace(_unfittable_buckets=set(), _concept_order_seed=11, _concept_supplement_entries=4,
                            _concept_exposure=None, log_prefix="[Test]",
                            _sensenova_bucket_metadata=BaseTrainer._sensenova_bucket_metadata)
    owner._compute_dataset_fingerprint = BaseTrainer._compute_dataset_fingerprint.__get__(owner)
    datasets = [SimpleNamespace(unique_id="local", items=[p[0] for p in local]), supplement]
    plan = build_concept_batch_plan(local + [(row, supplement) for row in supplement.items], 4, cfg, 0, 11)
    concept_append.start(plan, 4)
    before = [[i["image_path"] for i, _ in b] for b in plan.batches]
    record = BaseTrainer._append_live_supplement(owner, plan, datasets, BucketManager([512]), cfg, 0, 4, 6)
    assert record["upto"] == 12 and record["cursor"] == 6 and owner._concept_supplement_entries == 12
    after = [[i["image_path"] for i, _ in b] for b in plan.batches]
    assert after[:6] == before[:6] and len(after) == len(before) + record["batches"]
    assert owner._dataset_fingerprint["total_item_count"] == 52
    # A restart rebuilds from the first four entries and replays the recorded round.
    fresh = [(dict(row), supplement) for row in entries]
    base, late = concept_append.split(local + fresh, 4)
    for pair in late:
        pair[0].update(bucket_width=512, bucket_height=512)
    again = build_concept_batch_plan(base, 4, cfg, 0, 11)
    concept_append.start(again, 4)
    concept_append.replay(again, late, deepcopy(plan.append), 4, cfg, 0, 11)
    assert again.state(cfg, 11, None) == plan.state(cfg, 11, None)
    assert [[i["image_path"] for i, _ in b] for b in again.batches] == after
