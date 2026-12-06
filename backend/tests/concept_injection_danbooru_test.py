"""Concept injection I4: Danbooru top-up and the injection ledger in the shared cache."""

import hashlib
import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.training import concept_supplement as cs
from core.training import concept_injection_rpc as rpc
from core.training.concept_injection import INJECTION_SEQ, InjectionRunner


@pytest.fixture(autouse=True)
def _no_status_db(monkeypatch):
    """Runner statuses stay in memory; the status thread must not reach a real training DB."""
    monkeypatch.setattr(rpc, "write_statuses", lambda run_id, records: None)


CONFIG = {"concept_batch_order": {"enabled": True, "category": "character"},
          "danbooru_cache_dir": ""}


def _post(pid, tags, rating="g"):
    data = f"image-{pid}".encode()
    return {"id": pid, "md5": hashlib.md5(data).hexdigest(), "file_ext": "png", "file_url": f"u/{pid}",
            "image_width": 512, "image_height": 512, "rating": rating, "tag_string": " ".join(tags),
            "tag_string_general": " ".join(tags)}, data


class FakeSource:
    def __init__(self, posts):
        self.posts = {p["id"]: (p, d) for p, d in posts}
        self.downloads = []
        self.client = SimpleNamespace(fetch_posts=lambda query, page=1: [p for p, _ in posts] if page == 1 else [])

    def download(self, entry):
        self.downloads.append(entry["id"])
        return self.posts[entry["id"]][1]


def _runner(tmp_path, monkeypatch, posts, items=()):
    source = FakeSource(posts)
    monkeypatch.setattr(cs, "make_source", lambda cfg: source)
    dataset = SimpleNamespace(unique_id="ds", items=list(items))
    trainer = SimpleNamespace(output_dir=tmp_path, run_id=None, _concept_exposure=None, config=CONFIG)
    runner = InjectionRunner(trainer, [dataset], 2, seed=1, refusal="tests drive the runner directly")
    return runner, source


def _request(**fields):
    return {"match": {"tags": ["moon"]}, "count": 2, "danbooru": "fill", "danbooru_share": 0.5,
            "selection": "random", **fields}


def test_danbooru_filters_posts_and_records_the_ledger(tmp_path, monkeypatch):
    posts = [_post(1, ["moon", "sun"]), _post(2, ["moon", "monochrome"]), _post(3, ["star"]),
             _post(4, ["moon"], rating="e"), _post(5, ["moon"]), _post(6, ["moon"])]
    item = {"image_path": "x/5.png", "is_tags_format": True,
            "tag_data": json.dumps([{"tag": "other", "category": "General"}])}
    runner, source = _runner(tmp_path, monkeypatch, posts, [item])
    runner.source_cfg = {**cs.settings({**CONFIG, "concept_supplement": {"enabled": True, "ratings": ["g"]}})}
    request = _request(match={"tags": ["moon"], "exclude_tags": ["monochrome"]}, count=3)
    raws, note = runner._danbooru("r", request, 3)
    assert [raw[INJECTION_SEQ] for raw in raws] == [0, 1] and note
    assert source.downloads == [1, 6]
    assert [row["id"] for row in cs.load_injections(tmp_path)] == [1, 6]
    assert cs.injection_bytes(tmp_path) == len(b"image-1") + len(b"image-6")

    # A cached file whose md5 matches is reused.
    runner.ledger_seq = None
    raws, _ = runner._danbooru("s", _request(), 1)
    assert source.downloads == [1, 6] and raws[0][INJECTION_SEQ] == 2


def test_fill_and_mix_take_the_other_source_for_a_shortfall(tmp_path, monkeypatch):
    items = [{"image_path": f"d{i}.png", "is_tags_format": True,
              "tag_data": json.dumps([{"tag": "moon", "category": "General"}])} for i in range(3)]
    runner, _ = _runner(tmp_path, monkeypatch, [], items)
    calls = []

    def fake(rid, request, wanted):
        calls.append(wanted)
        return [{"post": i} for i in range(min(wanted, 1))], None

    runner._danbooru = fake
    pairs, posts = runner._compose("a", _request(count=5, danbooru="fill"))
    assert (len(pairs), len(posts), calls) == (3, 1, [2])
    pairs, posts = runner._compose("b", _request(count=2, danbooru="mix", danbooru_share=0.5))
    assert (len(pairs), len(posts), calls[-1]) == (1, 1, 1)
    pairs, posts = runner._compose("c", _request(count=3, danbooru="mix", danbooru_share=1.0))
    assert (len(pairs), len(posts), calls[-1]) == (2, 1, 3)
    assert runner.records["c"]["shortfall"] == 0
    pairs, posts = runner._compose("d", _request(count=2, danbooru="off"))
    assert (len(pairs), len(posts), len(calls)) == (2, 0, 3)


def test_eviction_keeps_open_and_journal_files(tmp_path):
    cfg = cs.settings({**CONFIG, "concept_supplement": {"enabled": True}})
    files = cs.cache_dir(tmp_path, cfg)
    files.mkdir(parents=True)
    for pid in (1, 2, 3):
        (files / f"{pid}.png").write_bytes(b"x" * 10)
        cs.append_injection(tmp_path, {"id": pid, "ext": "png", "bytes": 10})
    cs.mark_injections(tmp_path, [0, 1], "done")
    assert cs.open_injection_ids(tmp_path) == {3}

    assert cs.evict_injections(tmp_path, cfg, 100, keep_ids={2}) == 10
    assert not (files / "1.png").exists() and (files / "2.png").exists() and (files / "3.png").exists()
    assert cs.injection_bytes(tmp_path) == 20

    assert cs.finish_injections(tmp_path) == 1
    assert cs.evict_injections(tmp_path, cfg, 100) == 20 and cs.injection_bytes(tmp_path) == 0


def test_trained_posts_are_marked_done(tmp_path, monkeypatch):
    runner, _ = _runner(tmp_path, monkeypatch, [])
    runner.source_cfg = cs.settings({**CONFIG, "concept_supplement": {"enabled": True}})
    cs.append_injection(tmp_path, {"id": 9, "ext": "png", "bytes": 1})
    raw = {"image_path": "9.png", "raw_caption": "moon", "is_tags_format": True, "width": 512, "height": 512,
           "tag_data": json.dumps([{"tag": "moon", "category": "General"}]), INJECTION_SEQ: 0}
    monkeypatch.setattr("core.training.train_runner._process_cached_items",
                        lambda raws, epoch, config: [dict(r) for r in raws])
    runner._status("r", state="ready", shortfall=0)
    runner.ready.append(("r", [], [raw]))
    batches = [[({"image_path": "p", "bucket_width": 1, "bucket_height": 1}, SimpleNamespace(unique_id="p"))]]
    assert runner.insert(batches, 0, epoch=0, prepare=lambda pairs: pairs) == 1
    assert batches[1][0][1].unique_id == cs.DATASET_ID
    runner._account(id(batches[1]))
    assert cs.injection_state(tmp_path)[0] == {0}
