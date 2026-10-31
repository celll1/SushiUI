"""Dataset identity follows the rendered sample without loading latent tensors."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from utils.latent_dataset_source import capture_debug_sources, publish_debug_sources, read_debug_sources


def batch(dataset_id=38, name="データセット A", unique_id="set-a"):
    return [({}, SimpleNamespace(dataset_config={"dataset_id": dataset_id},
        dataset_name=name, unique_id=unique_id))]


def save(directory, samples, filename="latents_t0.5000.pt"):
    capture = capture_debug_sources(directory, samples)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_bytes(b"synthetic latent payload")
    publish_debug_sources(capture)
    return path


def test_mixed_batch_keeps_order_and_save_time_names(tmp_path):
    samples = batch() + batch(42, "Other", "set-b") + batch()
    path = save(tmp_path / "step_000100", samples)
    samples[0][1].dataset_name = "Renamed later"
    source = read_debug_sources(path)
    assert source["sample_index"] == 0
    assert [row["dataset_id"] for row in source["samples"]] == [38, 42, 38]
    assert source["samples"][0]["dataset_name"] == "データセット A"
    assert source["samples"][1]["dataset_unique_id"] == "set-b"


def test_exact_media_path_follows_each_sample_and_older_metadata_still_loads(tmp_path):
    samples = batch() + batch(42, 'Other', 'set-b')
    samples[0][0]['image_path'] = 'D:/synthetic/日本語.webp'
    samples[1][0]['image_path'] = ' D:/synthetic/other.webp '
    path = save(tmp_path, samples)
    assert [row['image_path'] for row in read_debug_sources(path)['samples']] == [item['image_path'] for item, _ in samples]
    legacy = save(tmp_path, batch(), 'latents_t0.2000.pt')
    assert 'image_path' not in read_debug_sources(legacy)['samples'][0]


def test_resume_never_assigns_new_batch_to_older_files_in_same_step(tmp_path):
    old = save(tmp_path, batch(), "latents_t0.2000.pt")
    new = save(tmp_path, batch(42, "Other", "set-b"), "latents_t0.3000.pt")
    assert read_debug_sources(old)["samples"][0]["dataset_id"] == 38
    assert read_debug_sources(new)["samples"][0]["dataset_id"] == 42
    new.write_bytes(b"replaced by a different save")
    assert read_debug_sources(new) is None
    capture = capture_debug_sources(tmp_path, batch(39, "Third", "set-c"))
    new.write_bytes(b"completed new replacement")
    publish_debug_sources(capture)
    assert read_debug_sources(new)["samples"][0]["dataset_id"] == 39
    assert read_debug_sources(old)["samples"][0]["dataset_id"] == 38


def test_online_and_unidentified_sources_do_not_borrow_dataset_ids(tmp_path):
    online = ({"_danbooru": True}, batch()[0][1])
    unknown = ({}, SimpleNamespace())
    path = save(tmp_path, [online, unknown])
    rows = read_debug_sources(path)["samples"]
    assert rows[0] == {"source_kind": "danbooru", "dataset_id": None,
                      "dataset_name": None, "dataset_unique_id": None}
    assert rows[1]["source_kind"] == "unknown" and rows[1]["dataset_id"] is None


def test_disabled_debug_does_no_filesystem_work(monkeypatch):
    import utils.latent_dataset_source as source
    monkeypatch.setattr(source, "Path", lambda *_: pytest.fail("debug disabled must not touch disk"))
    assert capture_debug_sources(None, batch()) is None
    publish_debug_sources(None)


def test_metadata_write_failure_preserves_latents_and_training(tmp_path, monkeypatch, capsys):
    import utils.latent_dataset_source as source
    capture = capture_debug_sources(tmp_path, batch())
    path = tmp_path / "latents_t0.5000.pt"; path.write_bytes(b"complete")
    def full_disk(*_): raise OSError("synthetic disk full")
    monkeypatch.setattr(source.os, "replace", full_disk)
    publish_debug_sources(capture)
    assert path.read_bytes() == b"complete" and read_debug_sources(path) is None
    assert list(tmp_path.glob("*.tmp")) == []
    assert "dataset metadata save failed" in capsys.readouterr().out
    assert capture_debug_sources(tmp_path, [({}, SimpleNamespace(dataset_config=[]))]) is not None
    assert capture_debug_sources(tmp_path, [({}, SimpleNamespace(dataset_config=[1]))]) is None


@pytest.mark.parametrize("corruption", ["missing", "json", "version", "index", "empty", "id", "name", "kind", "oversized"])
def test_missing_or_invalid_metadata_remains_unknown(tmp_path, corruption):
    path = save(tmp_path, batch()); sidecar = path.with_suffix(".source.json")
    if corruption == "missing": sidecar.unlink()
    elif corruption == "json": sidecar.write_text("{", encoding="utf-8")
    elif corruption == "oversized": sidecar.write_bytes(b" " * (1024 * 1024 + 1))
    else:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        if corruption == "version": data["version"] = 999
        elif corruption == "index": data["provenance"]["sample_index"] = 5
        elif corruption == "empty": data["provenance"]["samples"] = []
        elif corruption == "id": data["provenance"]["samples"][0]["dataset_id"] = True
        elif corruption == "name": data["provenance"]["samples"][0]["dataset_name"] = ["wrong"]
        elif corruption == "kind": data["provenance"]["samples"][0]["source_kind"] = {}
        sidecar.write_text(json.dumps(data), encoding="utf-8")
    assert read_debug_sources(path) is None


def test_real_api_manifest_and_legacy_mode_return_the_same_provenance(tmp_path, monkeypatch):
    import httpx
    import torch
    from fastapi import FastAPI
    from api.routes import visualize_debug_latent, get_training_db
    class Db:
        def query(self, _): return self
        def filter(self, _): return self
        def first(self): return SimpleNamespace(output_dir=str(tmp_path))
    directory = tmp_path / "debug" / "step_000100"
    capture = capture_debug_sources(directory, batch())
    directory.mkdir(parents=True)
    path = directory / "latents_t0.5000.pt"
    torch.save({"model_type": "anima", "latents": torch.zeros(1, 4, 8, 8), "timestep": .5}, path)
    publish_debug_sources(capture)
    app = FastAPI()
    app.add_api_route("/runs/{run_id}/debug/{step}", visualize_debug_latent, methods=["GET"])
    app.dependency_overrides[get_training_db] = Db
    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for images in (False, True):
                response = await client.get(f"/runs/1/debug/100?include_images={str(images).lower()}")
                assert response.status_code == 200, response.text
                assert response.json()["dataset_provenance"] == read_debug_sources(path)
            original_load = torch.load
            def replaced_during_load(*args, **kwargs):
                loaded = original_load(*args, **kwargs)
                capture = capture_debug_sources(directory, batch(42, "Replacement", "set-b"))
                torch.save({**loaded, "caption": "replacement during request"}, path)
                publish_debug_sources(capture)
                return loaded
            with monkeypatch.context() as patch:
                patch.setattr(torch, "load", replaced_during_load)
                raced = await client.get("/runs/1/debug/100?include_images=false")
                assert raced.status_code == 200 and raced.json()["dataset_provenance"] is None
            path.with_suffix(".source.json").unlink()
            legacy = await client.get("/runs/1/debug/100?include_images=false")
            assert legacy.status_code == 200 and legacy.json()["dataset_provenance"] is None
    asyncio.run(check())
    assert not torch.cuda.is_initialized()
