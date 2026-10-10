"""Public four-image-route encoder lifecycle with real CPU Qwen and Iris models."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import io
from pathlib import Path

from fastapi import FastAPI
import httpx
import numpy as np
from PIL import Image
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
import torch

from api import routes
from api.error_handlers import register_error_handlers
from api.generation_status import get_snapshot
from config.settings import settings
from core.inference.prompt_embedding_cache import generation_prompt_cache
from core.models.iris_3b.loader import load_text_encoder, save_model
from core.pipeline import DiffusionPipelineManager
from database import get_gallery_db
from database.models import GeneratedImage
from iris_3b_encoder_override_test import save_encoder, write_config
from iris_3b_native_test import fixture_model


@pytest.fixture
def client(tmp_path, monkeypatch):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    generation_prompt_cache.clear()
    model, cfg, _, _ = fixture_model()
    cfg.text_encoder = replace(cfg.text_encoder, dtype="float32", attn_implementation="eager")
    original_path = save_encoder(tmp_path / "original", 17)
    encoder = load_text_encoder(cfg, original_path, original_path)
    cfg.text_encoder = encoder.cfg
    artifact = save_model(model, cfg, tmp_path / "iris.safetensors")
    owner = DiffusionPipelineManager()
    owner.device = "cpu"
    owner.is_iris_3b_model = True
    owner.iris_3b_components = {"transformer": model, "config": cfg,
        "text_encoder": encoder, "tokenizer": encoder.tokenizer, "vae": None}
    owner._original_te = []
    owner.current_model = "safetensors:" + artifact
    owner.current_model_info = {"type": "iris_3b", "source": artifact,
        "source_type": "safetensors", "latent_channels": 3, "vae_type": "none"}
    owner.component_health = "healthy"
    monkeypatch.setattr(routes, "pipeline_manager", owner)
    monkeypatch.setattr(settings, "outputs_dir", str(tmp_path / "outputs"))
    monkeypatch.setattr(settings, "thumbnails_dir", str(tmp_path / "thumbs"))
    monkeypatch.setattr(routes.manager, "send_progress_sync", lambda *args, **kwargs: None)
    from core.gpu_coordinator import gpu_coordinator
    @asynccontextmanager
    async def slot(**kwargs):
        yield
    monkeypatch.setattr(gpu_coordinator, "generation_slot", slot)
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    GeneratedImage.__table__.create(engine)
    sessions = sessionmaker(bind=engine)
    def session():
        with sessions() as db:
            yield db
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    register_error_handlers(app)
    app.dependency_overrides[get_gallery_db] = session
    class Client:
        def post(self, mode, **kwargs):
            async def run():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as connection:
                    return await connection.post("/api/v1/generate/" + mode, **kwargs)
            return asyncio.run(run())
    yield Client(), owner, sessions
    generation_prompt_cache.clear()
    engine.dispose()
    torch.set_num_threads(old_threads)
    assert not torch.cuda.is_initialized()


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def request(client, mode, override=None):
    source = Image.fromarray(np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3))
    mask = Image.new("L", (32, 32), 0)
    mask.paste(255, (16, 0, 32, 32))
    data = {"prompt": "red fox", "negative_prompt": "blue dog", "steps": 2,
            "cfg_scale": 3., "sampler": "euler", "seed": 14, "width": 32, "height": 32,
            "mask_blur": 0, "preview_enabled": False, "cpu_text_encoding": True,
            "nag_enable": True, "nag_scale": 2., "nag_negative_prompt": "blue dog"}
    files = {}
    if override:
        data["text_encoder_path"] = override
    if mode != "txt2img":
        files["image"] = ("input.png", png(source), "image/png")
    if mode == "inpaint":
        files["mask"] = ("mask.png", png(mask), "image/png")
    if mode == "outpaint":
        data.update(canvas_width=64, canvas_height=64, place_x=16, place_y=16,
                    place_width=32, place_height=32, denoising_strength=1., outpaint_paste_feather_px=0)
    return client.post(mode, data=data, files=files), source


def result(response):
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] and body["actual_seed"] == 14
    record = body["image"]
    assert record["generation_type"] in ("txt2img", "img2img", "inpaint", "outpaint")
    with Image.open(Path(settings.outputs_dir) / record["filename"]) as saved:
        image = saved.copy()
        metadata = dict(saved.info)
    assert (Path(settings.thumbnails_dir) / record["filename"]).is_file()
    return record, image, metadata


@pytest.mark.parametrize("mode", ["txt2img", "img2img", "inpaint", "outpaint"])
def test_public_override_cache_switch_failure_restore_and_gallery(client, tmp_path, mode):
    connection, owner, sessions = client
    original = owner.iris_3b_components["text_encoder"]
    original_tokenizer = owner.iris_3b_components["tokenizer"]
    original_cfg = owner.iris_3b_components["config"].text_encoder
    baseline, source = request(connection, mode)
    baseline_record, baseline_image, _ = result(baseline)
    baseline_calls = original.calls
    selected = save_encoder(tmp_path / "selected", 19)
    response, _ = request(connection, mode, selected)
    record, image, metadata = result(response)
    active = owner.iris_3b_components["text_encoder"]
    assert active is not original and active.calls == 3
    assert record["parameters"]["text_encoder_override_path"] == selected
    assert record["parameters"]["text_encoder_path"] == selected
    assert record["parameters"]["nag_enable"] is True
    import json
    shared_params = json.loads(metadata["sushi_parameters"])
    assert shared_params["text_encoder_override_path"] == "selected"
    assert str(tmp_path) not in metadata["sushi_parameters"]
    assert not any(item["code"] == "te_override_error" for item in response.json()["warnings"])
    response, _ = request(connection, mode, selected)
    repeated, repeated_image, _ = result(response)
    assert owner.iris_3b_components["text_encoder"] is active and active.calls == 3
    assert repeated_image.tobytes() == image.tobytes()
    other = save_encoder(tmp_path / "other" / "text_encoder", 23)
    response, _ = request(connection, mode, str(tmp_path / "other"))
    switched, _, _ = result(response)
    replacement = owner.iris_3b_components["text_encoder"]
    assert replacement is not active and replacement.calls == 3
    assert replacement.cfg.pretrained == other and len(owner._original_te) == 1
    with sessions() as db:
        count = db.query(GeneratedImage).count()
        assert count == 4
        stored = db.get(GeneratedImage, record["id"])
        assert stored.parameters["text_encoder_override_path"] == selected
    broken = write_config(tmp_path / "broken")
    failed, _ = request(connection, mode, broken)
    assert failed.status_code == 400, failed.text
    assert owner.iris_3b_components["text_encoder"] is replacement
    assert get_snapshot()["status"] == "error"
    with sessions() as db:
        assert db.query(GeneratedImage).count() == count
    response, _ = request(connection, mode)
    restored, restored_image, _ = result(response)
    assert owner.iris_3b_components["text_encoder"] is original
    assert owner.iris_3b_components["tokenizer"] is original_tokenizer
    assert owner.iris_3b_components["config"].text_encoder is original_cfg
    assert original.calls == baseline_calls and baseline_calls == 3
    assert owner._override_te_path is None and owner._original_te == []
    assert "text_encoder_override_path" not in restored["parameters"]
    assert restored_image.tobytes() == baseline_image.tobytes()
    assert get_snapshot()["status"] == "idle"
    with sessions() as db:
        rows = db.query(GeneratedImage).all()
        assert len(rows) == 5 and len({row.filename for row in rows}) == 5
        assert all((Path(settings.outputs_dir) / row.filename).is_file() for row in rows)
    if mode == "inpaint":
        assert np.array_equal(np.asarray(image)[:, :16], np.asarray(source)[:, :16])
    if mode == "outpaint":
        assert image.size == (64, 64)
        assert image.crop((16, 16, 48, 48)).tobytes() == source.tobytes()
