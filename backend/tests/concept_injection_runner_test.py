"""Concept injection I2: selection, insertion into the execution list and accounting."""

import json
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.training import concept_injection_rpc as rpc
from core.training.concept_injection import InjectionRunner
from core.training.concept_priority import history_item_key


def _item(name, tags, size=(512, 512)):
    return {"image_path": name, "bucket_width": size[0], "bucket_height": size[1], "is_tags_format": True,
            "tag_data": json.dumps([{"tag": t, "category": "General"} for t in tags])}


def _runner(tmp_path, items, *, tracker=None, batch_size=2):
    dataset = SimpleNamespace(unique_id="ds", items=items)
    trainer = SimpleNamespace(output_dir=tmp_path, run_id=1, _concept_exposure=tracker)
    return InjectionRunner(trainer, [dataset], batch_size, seed=3), dataset


def _plan(n):
    return [[("plan", i)] for i in range(n)]


def test_selection_prefers_least_exposed_and_reports_shortfall(tmp_path):
    items = [_item(f"m{i}", ["moon"]) for i in range(4)] + [_item("x", ["sun"])]
    runner, dataset = _runner(tmp_path, items)
    runner.trainer._concept_exposure = SimpleNamespace(
        item_history_start_step=0,
        item_counts={history_item_key(items[i], dataset): 5 for i in (0, 1)})
    request = {"match": {"tags": ["moon"]}, "count": 2, "danbooru": "off", "danbooru_share": 0.25,
               "selection": "least_exposed"}
    chosen, shortfall = runner._select("r", request)
    assert {item["image_path"] for item, _ in chosen} == {"m2", "m3"} and shortfall == 0
    chosen, shortfall = runner._select("r", {**request, "count": 6})
    assert len(chosen) == 4 and shortfall == 2


def test_insert_forms_bucket_batches_and_plan_positions_skip_them(tmp_path):
    runner, dataset = _runner(tmp_path, [])
    pairs = [(_item(f"a{i}", []), dataset) for i in range(3)] + [(_item("b", [], (768, 512)), dataset)]
    runner.ready.append(("r", pairs))
    batches = _plan(5)
    assert runner.insert(batches, 1, epoch=0) == 3
    assert runner.inserted == [2, 3, 4] and batches[5] == [("plan", 2)]
    assert sorted(len(b) for b in batches[2:5]) == [1, 1, 2]
    assert all(len({(m[0]["bucket_width"], m[0]["bucket_height"]) for m in b}) == 1 for b in batches[2:5])
    assert runner.inserted_through(1) == 0 and runner.inserted_through(5) == 3
    assert runner.is_inserted(3) and not runner.is_inserted(5)

    runner.rebuild_tail(batches, 2, [[("plan", 2)], [("new", 0)]])
    assert runner.inserted == [2, 3, 4] and batches[5:] == [[("plan", 2)], [("new", 0)]]


def test_request_flows_to_done_and_counts_injected_steps(tmp_path):
    runner, _ = _runner(tmp_path, [_item(f"m{i}", ["moon"]) for i in range(3)])
    queued = rpc.queue_request(tmp_path, {"match": {"tags": ["moon"]}, "count": 3, "danbooru": "off"}, run_id=1)
    batches, step = _plan(4), 0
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
    runner, dataset = _runner(tmp_path, [])
    runner.ready.append(("r", [(_item("a", []), dataset)]))
    batches = _plan(3)
    runner.start_epoch(0)
    runner.poll(batches, 0, 0)
    runner.insert(batches, 0, epoch=0)
    runner.poll(batches, 1, 2)
    assert runner.trained_steps(3) == 1
