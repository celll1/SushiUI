"""Concept injection: selection, placement into the execution list and accounting."""

import json
import os
import sys

import pytest
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.training import concept_injection_rpc as rpc
from core.training.concept_injection import InjectionRunner
from core.training.concept_priority import history_item_key


@pytest.fixture(autouse=True)
def _no_status_db(monkeypatch):
    """Runner statuses stay in memory; the status thread must not reach a real training DB."""
    monkeypatch.setattr(rpc, "write_statuses", lambda run_id, records: None)


PLAN_DS = SimpleNamespace(unique_id="plan")


def _item(name, tags=(), size=(512, 512)):
    return {"image_path": name, "bucket_width": size[0], "bucket_height": size[1], "is_tags_format": True,
            "tag_data": json.dumps([{"tag": t, "category": "General"} for t in tags])}


def _runner(tmp_path, items=(), *, batch_size=2, lookahead=256):
    dataset = SimpleNamespace(unique_id="ds", items=list(items))
    trainer = SimpleNamespace(output_dir=tmp_path, run_id=None, _concept_exposure=None)
    return InjectionRunner(trainer, [dataset], batch_size, seed=3, lookahead=lookahead), dataset


def _plan(sizes, bucket=(1024, 1024)):
    return [[(_item(f"p{i}-{j}", size=bucket), PLAN_DS) for j in range(n)] for i, n in enumerate(sizes)]


def _ready(runner, rid, pairs):
    runner._status(rid, state="ready")
    runner.ready.append((rid, pairs, []))


def test_selection_prefers_least_exposed_and_reports_shortfall(tmp_path):
    items = [_item(f"m{i}", ["moon"]) for i in range(4)] + [_item("x", ["sun"])]
    runner, dataset = _runner(tmp_path, items)
    runner.trainer._concept_exposure = SimpleNamespace(
        item_history_start_step=0,
        item_counts={history_item_key(items[i], dataset): 5 for i in (0, 1)})
    request = {"match": {"tags": ["moon"]}, "count": 2, "danbooru": "off", "danbooru_share": 0.25,
               "selection": "least_exposed"}
    chosen, posts = runner._compose("r", request)
    assert {item["image_path"] for item, _ in chosen} == {"m2", "m3"} and not posts
    chosen, _ = runner._compose("s", {**request, "count": 6})
    assert len(chosen) == 4 and runner.records["s"]["shortfall"] == 2


def test_new_batches_are_same_bucket_and_plan_positions_skip_them(tmp_path):
    runner, dataset = _runner(tmp_path)
    pairs = [(_item(f"a{i}"), dataset) for i in range(3)] + [(_item("b", size=(768, 512)), dataset)]
    _ready(runner, "r", pairs)
    batches = _plan([2] * 5)
    third = batches[2]
    assert runner.insert(batches, 1, epoch=0) == 3
    assert runner.inserted == [2, 3, 4] and batches[5] is third
    assert sorted(len(b) for b in batches[2:5]) == [1, 1, 2]
    assert all(len({(m[0]["bucket_width"], m[0]["bucket_height"]) for m in b}) == 1 for b in batches[2:5])
    assert runner.inserted_through(1) == 0 and runner.inserted_through(5) == 3
    assert runner.is_inserted(3) and not runner.is_inserted(5)
    assert runner.records["r"]["new_batches"] == 3 and runner.records["r"]["vacancy_samples"] == 0


def test_vacancies_of_the_window_are_filled_without_touching_the_plan(tmp_path):
    runner, dataset = _runner(tmp_path, batch_size=4, lookahead=3)
    plan = _plan([4, 2, 3, 1, 1])
    batches = list(plan)
    _ready(runner, "r", [(_item(f"a{i}", size=(1024, 1024)), dataset) for i in range(4)])
    assert runner.insert(batches, 0, epoch=0) == 0
    assert [len(b) for b in batches] == [4, 4, 4, 2, 1]
    assert [len(b) for b in plan] == [4, 2, 3, 1, 1]
    assert batches[1] is not plan[1] and batches[4] is plan[4]
    assert runner.records["r"]["vacancy_samples"] == 4 and runner.inserted == []

    # The only vacancy left in the window already holds a3, so a3 gets a new batch and a5 fills it.
    _ready(runner, "s", [(_item("a3", size=(1024, 1024)), dataset), (_item("a5", size=(1024, 1024)), dataset)])
    assert runner.insert(batches, 0, epoch=0) == 1
    assert [len(b) for b in batches] == [4, 1, 4, 4, 3, 1]
    assert runner.records["s"]["vacancy_samples"] == 1 and runner.records["s"]["new_batches"] == 1


def test_requests_share_new_batches_by_bucket(tmp_path):
    runner, dataset = _runner(tmp_path, batch_size=4)
    _ready(runner, "r", [(_item("a"), dataset)])
    _ready(runner, "s", [(_item("b"), dataset), (_item("c", size=(768, 512)), dataset)])
    batches = _plan([4, 4])
    assert runner.insert(batches, 0, epoch=0) == 2
    assert sorted(len(b) for b in batches[1:3]) == [1, 2]
    assert runner.records["r"]["new_batches"] == 1 and runner.records["s"]["new_batches"] == 2


def test_rebuilt_tail_places_pending_injections_again(tmp_path):
    runner, dataset = _runner(tmp_path, batch_size=2)
    batches = _plan([2, 1, 2])
    _ready(runner, "r", [(_item(f"a{i}", size=(1024, 1024)), dataset) for i in range(3)])
    assert runner.insert(batches, 0, epoch=0) == 1
    assert runner.records["r"]["vacancy_samples"] == 1

    tail = _plan([2, 2, 1])[1:]
    assert runner.rebuild_tail(batches, 0, tail) == 0
    assert [len(b) for b in batches] == [2, 2, 2, 2]
    assert runner.records["r"]["vacancy_samples"] == 1 and runner.records["r"]["new_batches"] == 1
    assert sum(len(e["members"]) for e in runner.pending.values()) == 3


def test_request_flows_to_done_and_counts_injected_steps(tmp_path):
    runner, _ = _runner(tmp_path, [_item(f"m{i}", ["moon"]) for i in range(3)])
    queued = rpc.queue_request(tmp_path, {"match": {"tags": ["moon"]}, "count": 3, "danbooru": "off"}, run_id=1)
    batches, step = _plan([2] * 4), 0
    runner.start_epoch(step)
    runner.poll(batches, 0, step)
    deadline = time.time() + 5
    while not runner.ready and time.time() < deadline:
        time.sleep(0.01)
    assert runner.insert(batches, 0, epoch=0) == 2

    for idx in range(1, len(batches)):
        step += 2
        runner.poll(batches, idx, step)
    record = runner.records[queued["request_id"]]
    assert record["state"] == "done" and record["trained_samples"] == 3
    assert runner.trained_steps(step) == 4
    runner.start_epoch(step + 2)
    assert runner.trained_steps(step + 2) == 4


def test_running_injected_batch_counts_its_steps_so_far(tmp_path):
    runner, dataset = _runner(tmp_path)
    _ready(runner, "r", [(_item("a"), dataset)])
    batches = _plan([2] * 3)
    runner.start_epoch(0)
    runner.poll(batches, 0, 0)
    runner.insert(batches, 0, epoch=0)
    runner.poll(batches, 1, 2)
    assert runner.trained_steps(3) == 1


def _queue(runner, rid, pairs, **request):
    runner._status(rid, state="ready", request={"repeats": None, **request})
    runner.ready.append((rid, pairs, []))


def test_repeats_go_one_window_apart_and_count_every_exposure(tmp_path):
    runner, dataset = _runner(tmp_path, batch_size=2, lookahead=3)
    batches = _plan([2] * 10)
    _queue(runner, "r", [(_item("a"), dataset), (_item("b"), dataset)], repeats=3)
    assert runner.insert(batches, 0, epoch=0) == 3
    placed = [idx for idx, batch in enumerate(batches) if any(m[0]["image_path"] == "a" for m in batch)]
    assert placed == [1, 5, 9]
    assert runner.records["r"]["injected_samples"] == 6
    assert len({m[0]["_sample_occurrence"]["id"] for b in batches for m in b if m[0]["image_path"] == "a"}) == 3


def test_unset_repeats_follow_the_concept_multiplier_for_concept_members(tmp_path):
    runner, dataset = _runner(tmp_path, batch_size=4, lookahead=2)
    concept = SimpleNamespace(multiplied=True, batch_multiplier_mode="fixed", batch_multiplier=2)
    member, other = _item("m"), _item("o")
    member["_concept_exposure_groups"] = ("ultima",)
    batches = _plan([4] * 6)
    _queue(runner, "r", [(member, dataset), (other, dataset)])
    runner.insert(batches, 0, epoch=0, concept=concept)
    paths = [m[0]["image_path"] for b in batches for m in b if m[1] is dataset]
    assert sorted(paths) == ["m", "m", "o"]


def test_dataset_items_are_fitted_to_buckets_before_placement(tmp_path):
    runner, dataset = _runner(tmp_path, batch_size=4)
    big, small = _item("big", size=(4441, 6213)), _item("small")
    _queue(runner, "r", [(big, dataset), (small, dataset)])
    batches = _plan([4, 4])

    def fit(pairs):
        fitted = [({**item, "bucket_width": 1664, "bucket_height": 2304}, ds) for item, ds in pairs
                  if item["image_path"] == "big"]
        return fitted

    runner.insert(batches, 0, epoch=0, prepare_items=fit)
    placed = [m[0] for b in batches for m in b if m[1] is dataset]
    assert [(m["image_path"], m["bucket_width"]) for m in placed] == [("big", 1664)]
    assert big["bucket_width"] == 4441
    assert runner.records["r"]["dataset_images"] == 1 and runner.records["r"]["shortfall"] == 1


def test_repeats_draw_their_own_resolution_and_the_first_keeps_its_bucket(tmp_path):
    from core.training.bucketing import BucketResolution
    runner, dataset = _runner(tmp_path, batch_size=4, lookahead=2)
    drawn = []

    class Resolutions:
        def choose(self, pair, seed):
            drawn.append(seed)
            return BucketResolution(768, 768)

    concept = SimpleNamespace(multiplied=False, varies_resolution=True)
    _queue(runner, "r", [(_item("a"), dataset)], repeats=3)
    import core.training.exposure_resolution as er
    original = er.for_config
    er.for_config = lambda config: Resolutions()
    try:
        runner.insert(_plan([4] * 8), 0, epoch=0, concept=concept)
    finally:
        er.for_config = original
    sizes = sorted((m[0]["bucket_width"], m[0].get("_sample_occurrence", {}).get("bucket"))
                   for b in runner.pending.values() for m, _ in b["members"])
    assert sizes == [(512, None), (768, [768, 768]), (768, [768, 768])]
    assert len(set(drawn)) == 2


def test_a_dataset_only_request_does_not_wait_for_a_download(tmp_path):
    import threading
    runner, dataset = _runner(tmp_path, [_item("m", ["moon"]), _item("s", ["sun"])])
    release = threading.Event()

    def slow(rid, request, wanted):
        release.wait(5)
        return [], None
    runner._danbooru = slow
    for rid, tag, mode in (("a", "moon", "fill"), ("b", "sun", "off")):
        runner._status(rid, state="accepted")
        runner.work.append((rid, {"match": {"tags": [tag]}, "count": 2, "danbooru": mode,
                                  "danbooru_share": 0.25, "selection": "random", "repeats": None}))
    runner._wake.set()
    deadline = time.time() + 5
    while not runner.ready and time.time() < deadline:
        time.sleep(0.01)
    assert [rid for rid, _, _ in runner.ready] == ["b"]
    release.set()
    while len(runner.ready) < 2 and time.time() < deadline:
        time.sleep(0.01)
    assert [rid for rid, _, _ in runner.ready] == ["b", "a"]
