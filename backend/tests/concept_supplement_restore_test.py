"""Retired supplement entries planned for training again keep or regain their cache files."""

import hashlib
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.training import concept_supplement
from core.training.concept_append import SEQ


def _journal(tmp_path, count=3):
    root = concept_supplement.store_dir(tmp_path)
    root.mkdir(parents=True)
    entries = []
    for seq in range(count):
        data = f"image {seq}".encode()
        entries.append({"id": 100 + seq, "ext": "png", "bytes": len(data), "md5": hashlib.md5(data).hexdigest(),
                        "file_url": f"https://example.invalid/{seq}.png", "concepts": ["a"]})
    (root / "entries.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    return {"cache_root": ""}


class _Source:
    def __init__(self, fail=()):
        self.fail, self.calls = set(fail), []

    def download(self, entry):
        self.calls.append(entry["id"])
        return None if entry["id"] in self.fail else f"image {entry['id'] - 100}".encode()


def test_withdrawn_retirement_and_restored_eviction_replay_in_order(tmp_path):
    _journal(tmp_path)
    concept_supplement.append_retired(tmp_path, [0, 1], 10)
    concept_supplement.unretire(tmp_path, [1])
    concept_supplement.append_evicted(tmp_path, 0)
    concept_supplement.append_evicted(tmp_path, 1)
    concept_supplement.append_evicted(tmp_path, 1, restored=True)
    concept_supplement.append_retired(tmp_path, [1], 20)

    assert concept_supplement.load_retired(tmp_path) == {0: 10, 1: 20}
    assert concept_supplement.load_evicted(tmp_path) == {0}


def test_restore_downloads_only_missing_files_and_reports_unavailable(tmp_path, monkeypatch):
    cfg = _journal(tmp_path)
    files = concept_supplement.cache_dir(tmp_path, cfg)
    files.mkdir(parents=True)
    (files / "100.png").write_bytes(b"image 0")
    source = _Source(fail={102})
    monkeypatch.setattr(concept_supplement, "make_source", lambda _cfg: source)

    assert concept_supplement.restore_files(tmp_path, cfg, [0, 1, 2], log=lambda _m: None) == [2]
    assert source.calls == [101, 102]
    assert (files / "101.png").read_bytes() == b"image 1"
    concept_supplement.append_evicted(tmp_path, 1)
    assert concept_supplement.load_evicted(tmp_path) == {1}


def test_trainer_unretires_replanned_entries_and_restores_their_files(tmp_path, monkeypatch):
    from core.training.base_trainer import BaseTrainer

    cfg = _journal(tmp_path)
    files = concept_supplement.cache_dir(tmp_path, cfg)
    files.mkdir(parents=True)
    (files / "100.png").write_bytes(b"image 0")
    monkeypatch.setattr(concept_supplement, "make_source", lambda _cfg: _Source())
    concept_supplement.append_retired(tmp_path, [0, 1, 2], 5)
    trainer = SimpleNamespace(output_dir=tmp_path, log_prefix="[t]", _concept_stream=cfg, _concept_retired={0, 1, 2})
    items = [{SEQ: seq, "image_path": str(files / f"{100 + seq}.png")} for seq in (0, 1)]
    items.append({SEQ: 2, "image_path": str(files / "102.png"), "_concept_refresh_only": True})

    BaseTrainer._ensure_stream_files(trainer, items)

    assert trainer._concept_retired == {2}
    assert concept_supplement.load_retired(tmp_path) == {2: 5}
    assert (files / "101.png").exists() and not (files / "102.png").exists()
