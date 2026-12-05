import asyncio
import sqlite3
import threading
from uuid import uuid4

import numpy as np
from PIL import Image
import torch

from core.edge_sr import EdgeSR, load_model, save_model, upscale
from core.training.edge_sr import ImagePatches


def test_release_names_and_texture_base(tmp_path, monkeypatch):
    import hashlib
    from unittest.mock import Mock
    import pytest
    from api import upscaler_training_routes as service
    from core import edge_sr_texture as texture
    from core.edge_sr import RELEASE_NAMES

    folder = tmp_path / "upscalers"
    folder.mkdir()
    monkeypatch.setattr(service.settings, "models_dir", str(tmp_path))
    db = Mock()
    db.query.return_value.first.return_value = None
    for current, legacy in RELEASE_NAMES.items():
        path = folder / legacy
        path.write_bytes(b"original")
        assert service.resolve_model(current, db) == str(path)
        path.rename(folder / current)
        assert service.resolve_model(legacy, db) == str(folder / current)
    assert service.resolve_model("../EdgeSR-v2.edgesr.safetensors", db) is None
    monkeypatch.setattr(texture, "BASE_SHA256", hashlib.sha256(b"original").hexdigest())
    published = folder / texture.BASE_NAME
    legacy = folder / RELEASE_NAMES[texture.BASE_NAME]
    assert texture.verified_base(folder) == published
    published.rename(legacy)
    assert texture.verified_base(folder) == legacy
    published.write_bytes(b"other")
    assert texture.verified_base(folder) == legacy
    legacy.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="hash mismatch"):
        texture.verified_base(folder)


def test_tiled_edges_and_fractional_dimensions(tmp_path):
    rng = np.random.default_rng(92)
    picture = Image.fromarray(rng.integers(0, 256, size=(39, 53, 3), dtype=np.uint8))
    model = EdgeSR(48, 8).eval()
    # A nonzero head exercises the entire receptive field at every internal tile boundary.
    torch.nn.init.normal_(model.head.weight, std=0.01)
    path = tmp_path / "sample.edgesr.safetensors"
    save_model(model, path)
    restored = load_model(path)
    for target in [(53, 39), (82, 60), (212, 156)]:
        whole = np.array(upscale(picture, target, model, 0)).astype(int)
        tiled = np.array(upscale(picture, target, restored, 23)).astype(int)
        assert tiled.shape == (target[1], target[0], 3)
        assert np.abs(whole - tiled).max() <= 1
    flat = Image.new("RGB", (1, 13), (33, 58, 210))
    assert upscale(flat, (8, 104), restored, 10).getextrema() == ((33, 33), (58, 58), (210, 210))


def test_registered_images_are_sampled_without_caption_dependency(tmp_path):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE datasets(id INTEGER, path TEXT)")
    db.execute("INSERT INTO datasets VALUES(1,?)", (str(tmp_path),))
    db.execute("CREATE TABLE dataset_items(id INTEGER, dataset_id INTEGER, image_path TEXT, item_type TEXT)")
    for i in range(4):
        filename = str(i) + ".png"
        Image.new("RGB", (12, 19), (30+i, 0, 0)).save(tmp_path / filename)
        db.execute("INSERT INTO dataset_items VALUES(?,1,?, 'single')", (i, filename))
    db.execute("INSERT INTO dataset_items VALUES(9,1,'clip.mp4','video')")
    data = ImagePatches(db, [1], np.random.default_rng(3))
    for _ in range(4):
        data.refill(None, threading.Event())
    assert sorted(int(group[0][0, 0, 0]) for group in data.pool) == [30, 31, 32, 33]
    assert data.unreadable == 0
    data.batch()
    exposure = data.exposure()
    assert exposure["patch_seen"] == 12 and exposure["image_reads"] == 4
    assert exposure["per_dataset"][1]["read_pass_equivalent"] == 1
    assert exposure["per_dataset"][1]["unique_read_items"] == 4
    db.close()


def test_context_checkpoint_uses_one_full_frame_view_across_tiles_and_stages(tmp_path):
    from unittest.mock import patch
    from core.edge_sr_context import build_context_model
    from spandrel.architectures.ESRGAN.__arch.RRDB import RRDBNet

    model = build_context_model(EdgeSR(48, 8), RRDBNet(num_filters=8, num_blocks=6).state_dict())
    path = tmp_path / "context.edgesr.safetensors"
    save_model(model, path)
    restored = load_model(path)
    assert all(not p.requires_grad for p in restored.prior.parameters())
    assert all(not p.requires_grad for p in restored.faithful.parameters())
    source = Image.fromarray(np.random.default_rng(2).integers(0, 256, (9, 17, 3), dtype=np.uint8))
    for target in [(68, 36), (136, 72)]:
        with patch.object(restored, "encode_image", wraps=restored.encode_image) as encode:
            tiled = np.asarray(upscale(source, target, restored, 32), dtype=int)
            encode.assert_called_once_with(source, torch.device("cpu"))
        whole = np.asarray(upscale(source, target, model, 0), dtype=int)
        assert np.abs(whole - tiled).max() <= 1
    with patch.object(restored, "encode_image", wraps=restored.encode_image) as encode:
        assert upscale(source, source.size, restored, 0).tobytes() == source.tobytes()
        encode.assert_not_called()


def test_context_suppresses_spatially_repeated_subpixel_bias():
    from core.edge_sr_context import ContextSR

    model = ContextSR(torch.nn.Upsample(scale_factor=2, mode="nearest"),
                      torch.nn.Upsample(scale_factor=4, mode="nearest"))
    rgb = torch.linspace(0.25, 0.75, 17).view(1, 1, 1, 17).expand(1, 3, 9, 17)
    ctx = torch.zeros(1, 33)
    with torch.no_grad():
        reference = model(rgb, ctx, 4)
        model.detail[-1].bias[1:] = torch.tensor([0.8, -0.8]).repeat(24)
        assert torch.allclose(model(rgb, ctx, 4), reference, atol=1e-6)
        model.center_phases = False
        assert (model(rgb, ctx, 4) - reference).abs().max() > 0.01


def test_directional_detail_is_world_aligned_and_protects_line_art():
    from core.edge_sr_texture import DirectionalTexture
    module = DirectionalTexture().eval()
    with torch.no_grad():
        rgb = torch.rand(1, 3, 33, 51, generator=torch.Generator().manual_seed(443))
        base = torch.nn.functional.interpolate(rgb, scale_factor=4, mode="nearest")
        scene = torch.zeros(1, 33)
        whole = module(base, rgb, scene, 4, (220, 220))
        part = module(base[..., 16:108, 24:172], rgb[..., 4:27, 6:43], scene, 4, (244, 236))
        assert torch.allclose(whole[..., 48:76, 64:132], part[..., 32:60, 40:108], atol=1e-6)
        assert (whole - base).abs().mean() > 0
        source = Image.fromarray(rgb[0].permute(1, 2, 0).mul(255).byte().numpy())
        canvas = source.resize((source.width*8, source.height*8), Image.Resampling.BICUBIC)
        tiled, single = canvas.copy(), canvas.copy()
        module.apply_to_canvas(tiled, source, scene, 17, 1.0)
        module.apply_to_canvas(single, source, scene, 128, 1.0)
        assert np.abs(np.asarray(tiled, dtype=int)-np.asarray(single, dtype=int)).max() <= 1
        scene[:, 0] = 4.0
        assert torch.equal(module(base, rgb, scene, 4), base)


def test_run_lifecycle(tmp_path, monkeypatch):
    from fastapi import FastAPI
    import httpx
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from api import upscaler_training_routes as service
    from core.training import edge_sr
    from database.models import Dataset, DatasetItem

    engine = create_engine("sqlite:///" + str(tmp_path / "items.db"))
    Dataset.__table__.create(engine)
    DatasetItem.__table__.create(engine)
    with Session(engine) as session:
        session.add(Dataset(id=1, name="synthetic", path=str(tmp_path)))
        session.add(DatasetItem(id=1, dataset_id=1, base_name="test", image_path="test.png"))
        session.commit()
    def db():
        with Session(engine) as session:
            yield session
    app = FastAPI()
    app.include_router(service.router)
    app.dependency_overrides[service.get_datasets_db] = db
    app.dependency_overrides[service.get_gallery_db] = db
    monkeypatch.setattr(service.settings, "outputs_dir", str(tmp_path))
    monkeypatch.setattr(service, "_state", {})
    monkeypatch.setattr(service, "_thread", None)
    monkeypatch.setattr(service, "_stop", threading.Event())
    real_train = edge_sr.train
    def wait_for_stop(db_path, ids, steps, rate, seed, initial, output, stop, progress):
        assert stop.wait(10)
        return 0
    monkeypatch.setattr(edge_sr, "train", wait_for_stop)
    async def check():
        url = "/upscaler-training/run"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get(url)).json() == {"status": "idle"}
            assert (await client.post(url, json={"dataset_ids": [99]})).status_code == 422
            assert (await client.post(url, json={"dataset_ids": [1, 1]})).status_code == 422
            res = await client.post(url, json={"dataset_ids": [1]})
            assert res.status_code == 202
            assert (await client.post(url, json={"dataset_ids": [1]})).status_code == 409
            assert (await client.post(f"{url}/{uuid4()}/stop")).status_code == 404
            assert (await client.post(f"{url}/{res.json()['run_id']}/stop")).status_code == 200
            service._thread.join(10)
            assert (await client.get(url)).json()["status"] == "stopped"
            service._state.clear()
            assert (await client.get(url)).json()["status"] == "stopped"
            Image.fromarray(np.random.default_rng(11).integers(0, 256, (128,128,3), dtype=np.uint8)).save(tmp_path / "test.png")
            monkeypatch.setattr(edge_sr, "train", real_train)
            monkeypatch.setattr(service, "datasets_db_path", tmp_path / "items.db")
            monkeypatch.setattr(service.settings, "models_dir", str(tmp_path))
            monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
            assert (await client.post(url, json={"dataset_ids": [1], "steps": 1})).status_code == 202
            service._thread.join(30)
            finished = (await client.get(url)).json()
            assert finished["status"] == "completed", finished
            assert finished["step"] == 1 and np.isfinite(finished["loss"])
            model = load_model(tmp_path / "upscalers" / finished["model"])
            assert model.head.weight.count_nonzero()
    asyncio.run(check())
