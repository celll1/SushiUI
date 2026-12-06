"""Supplement entries streamed into a running epoch: budget, vacancies, order, replay and resume."""
from collections import defaultdict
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


def local_items():
    return [(item(f"local/{i}.png", i % 4, 512 + 256 * (i % 2)), Local()) for i in range(42)]


def stream_items(count=20):
    return [(item(f"supp/{i}.png", i % 5, 512 + 256 * (i % 2), seq=i), Supplement()) for i in range(count)]


CONFIGS = [dict(),
           dict(batch_multiplier_mode="uniform_int", batch_multiplier_min=1, batch_multiplier_max=3),
           dict(batch_multiplier=2, tail_packing_mode="bounded_window", tail_packing_window_batches=4)]


def config(**extra):
    return ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1, **extra))


def plan_with(cfg, rounds=(), saved=None):
    plan = build_concept_batch_plan(local_items(), 4, cfg, 0, 11)
    stream = stream_items()
    concept_append.start(plan, 0, 0)
    if saved is not None:
        concept_append.replay(plan, stream, saved, 4, cfg, 0, 11)
    for available, cursor, share in rounds:
        concept_append.add_round(plan, stream, available, cursor, 4, cfg, 0, 11, share=share, horizon=64)
    return plan


def paths(plan):
    return [[(i["image_path"], (i.get("_sample_occurrence") or {}).get("id")) for i, _ in b] for b in plan.batches]


@pytest.mark.parametrize("extra", CONFIGS)
def test_round_keeps_prefix_fills_vacancies_and_respects_the_share(extra):
    cfg = config(**extra)
    before = plan_with(cfg)
    cursor = 3
    after = plan_with(cfg, [(20, cursor, 0.3)])
    record = after.append["rounds"][0]
    assert paths(after)[:cursor] == paths(before)[:cursor]
    assert record["items"] > 0 and record["filled"] > 0
    end = cursor + 64 + record["batches"]
    streamed = sum(1 for b in after.batches[cursor:end] for i, _ in b if i.get(SEQ) is not None)
    local = sum(1 for b in after.batches[cursor:end] for i, _ in b if i.get(SEQ) is None)
    assert streamed == record["samples"] and streamed <= 0.3 / 0.7 * local + 1e-9
    for batch in after.batches:
        assert 0 < len(batch) <= 4 and len({concept_batch_key(i) for i, _ in batch}) == 1
        assert len({i["image_path"] for i, _ in batch}) == len(batch)
    positions = defaultdict(list)
    for rank, batch in enumerate(after.batches):
        for i, _ in batch:
            if i.get(SEQ) is not None:
                positions[i[SEQ]].append((rank, i["_sample_occurrence"]["index"]))
    for rows in positions.values():
        assert [index for _, index in sorted(rows)] == sorted(index for _, index in rows), "exposures keep their order"
        assert all(rank >= cursor for rank, _ in rows)


def test_oldest_entries_go_first_and_the_rest_wait():
    cfg = config(batch_multiplier=2)
    plan = plan_with(cfg, [(20, 0, 0.1)])
    record = plan.append["rounds"][0]
    taken = sorted({i[SEQ] for b in plan.batches for i, _ in b if i.get(SEQ) is not None})
    assert taken == list(range(record["upto"])) and record["upto"] < 20
    assert concept_append.consumed(plan.append) == record["upto"]


@pytest.mark.parametrize("extra", CONFIGS)
def test_saved_rounds_replay_to_the_same_plan(extra):
    cfg = config(**extra)
    first = plan_with(cfg, [(8, 2, 0.3), (20, 9, 0.3)])
    replayed = plan_with(cfg, saved=deepcopy(first.append))
    assert replayed.state(cfg, 11, None) == first.state(cfg, 11, None)
    assert paths(replayed) == paths(first)


def test_entries_retire_once_every_exposure_is_before_the_position():
    cfg = config(batch_multiplier=2)
    plan = plan_with(cfg, [(20, 0, 0.3)])
    last = {}
    for rank, batch in enumerate(plan.batches):
        for i, _ in batch:
            if i.get(SEQ) is not None:
                last[i[SEQ]] = rank
    middle = sorted(last.values())[len(last) // 2]
    assert concept_append.trained(plan, middle) == sorted(seq for seq, rank in last.items() if rank < middle)
    assert concept_append.trained(plan, len(plan.batches)) == sorted(last)


def test_split_plans_dataset_items_and_the_pool_but_streams_entries():
    pool = item("supp/pool.png", 0, seq=5)
    pool["_concept_refresh_only"] = True
    late_pool = dict(pool, image_path="supp/pool2.png", **{SEQ: 9})
    pairs = local_items()[:2] + [(pool, Supplement()), (late_pool, Supplement())] + stream_items(8)
    planned, stream = concept_append.split(pairs, 8, 3)
    assert [p[0]["image_path"] for p in planned] == ["local/0.png", "local/1.png", "supp/pool.png"]
    assert [p[0][SEQ] for p in stream] == [3, 4, 5, 6, 7]


class LiveSupplement:
    """Journal stand-in: entries arrive while the epoch runs."""
    unique_id = "concept_supplement"

    def __init__(self, entries, loaded):
        self.entries, self.items = entries, [dict(row) for row in entries[:loaded]]

    def load_new_entries(self, epoch):
        new = [dict(row) for row in self.entries[len(self.items):]]
        self.items.extend(new)
        return new


def test_live_round_replays_at_restart(tmp_path):
    from core.training.bucketing import BucketManager
    cfg = config(batch_multiplier=2, tail_packing_mode="bounded_window", tail_packing_window_batches=4)
    entries = [item(f"supp/{i}.png", i % 5, 512, seq=i) for i in range(12)]
    supplement = LiveSupplement(entries, 0)
    owner = SimpleNamespace(_unfittable_buckets=set(), _concept_order_seed=11, _concept_supplement_entries=0,
                            _concept_exposure=None, _concept_stream_items=[], output_dir=tmp_path, _concept_retired=set(),
                            _concept_stream={"stream_share": 0.3, "insert_horizon_batches": 64},
                            _sensenova_bucket_metadata=BaseTrainer._sensenova_bucket_metadata)
    owner._stream_round = BaseTrainer._stream_round.__get__(owner)
    owner._ensure_stream_files = BaseTrainer._ensure_stream_files.__get__(owner)
    owner._write_stream = BaseTrainer._write_stream.__get__(owner)
    plan = build_concept_batch_plan(local_items(), 4, cfg, 0, 11)
    concept_append.start(plan, 0, 0)
    before = paths(plan)
    record = BaseTrainer._append_live_supplement(owner, plan, [supplement], BucketManager([512, 768]), cfg, 0, 4, 6)
    assert record["cursor"] == 6 and owner._concept_supplement_entries == 12
    assert paths(plan)[:6] == before[:6]
    assert owner._concept_stream_start == record["upto"]
    from core.training import concept_supplement
    assert concept_supplement.read_stream(tmp_path, None)["trained"] == []  # nothing before the cursor yet
    # A restart rebuilds the plan from the dataset and replays the recorded round.
    again = build_concept_batch_plan(local_items(), 4, cfg, 0, 11)
    concept_append.start(again, 0, 0)
    stream = [(dict(row, bucket_width=512, bucket_height=512), supplement) for row in entries]
    concept_append.replay(again, stream, deepcopy(plan.append), 4, cfg, 0, 11)
    assert again.state(cfg, 11, None) == plan.state(cfg, 11, None)
    assert paths(again) == paths(plan)


def admission_scope(tmp_path):
    scope = context(tmp_path, changed=False)
    owner = scope["self"]
    owner._concept_append_enabled = True
    owner._concept_append_admitted = {}
    owner._concept_preview_limit = None
    owner._concept_stream_start = 0
    state = scope["resume_training_state"]
    state["concept_batch_plan"]["append"] = {"version": 2, "pool_entries": 7, "start": 3,
                                             "rounds": [{"upto": 9, "cursor": 3}]}
    return scope, state


def test_stream_resumes_the_saved_cursor(guard, tmp_path):
    scope, state = admission_scope(tmp_path)
    exec(guard, scope)
    assert scope["resume_training_state"] is state
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (4, 24)
    assert scope["self"]._concept_append_admitted == {4: state["concept_batch_plan"]["append"]}
    assert scope["self"]._concept_preview_limit == 7 and scope["self"]._concept_stream_start == 9


def test_local_dataset_changes_restart_the_epoch_and_keep_the_stream_position(guard, tmp_path):
    scope, state = admission_scope(tmp_path)
    scope["self"]._dataset_fingerprint = dict(total_item_count=99, image_paths_hash="other", dataset_ids=[1])
    exec(guard, scope)
    assert scope["resume_training_state"] is None
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (0, 0)
    assert scope["self"]._concept_append_admitted == {} and scope["self"]._concept_stream_start == 9
