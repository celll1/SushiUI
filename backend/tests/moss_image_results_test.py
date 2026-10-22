"""Real MOSS generation routes, batch metadata and atomic failure cleanup."""
import asyncio
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from api import routes, moss_image_results as persistence
from config.settings import settings
from database.models import GalleryBase, GeneratedImage
from moss_image_generation_backend_test import manager, params


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "outputs_dir", str(tmp_path / "outputs"))
    monkeypatch.setattr(settings, "thumbnails_dir", str(tmp_path / "thumbnails"))
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    GalleryBase.metadata.create_all(engine)
    with Session(engine) as db:
        yield db
    engine.dispose()


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


@pytest.mark.parametrize("mode", ["txt2img", "img2img", "inpaint", "outpaint"])
@pytest.mark.parametrize("skip", [False, True])
def test_real_routes_save_every_image(manager, store, monkeypatch, mode, skip, guidance_override=None, moss_options_omitted=False):
    monkeypatch.setattr(routes, "pipeline_manager", manager)
    @asynccontextmanager
    async def slot(**kwargs):
        yield
    from core.gpu_coordinator import gpu_coordinator
    monkeypatch.setattr(gpu_coordinator, "generation_slot", slot)
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[routes.get_gallery_db] = lambda: store
    count = 2 if mode == "txt2img" else 1
    data = dict(prompt="a cat", width="48", height="32", steps="2", seed="14",
        ancestral_seed="71", sampler="euler_a", batch_size="2", cfg_scale="3",
        attention_type="normal", skip_gallery=str(skip).lower(),
        moss_image_options=json.dumps(dict(uncond_skip_layers=[1])),
        denoising_strength="0.6", mask_blur="0")
    data.update({key:str(value).lower() if isinstance(value,bool) else str(value) for key,value in (guidance_override or {}).items()})
    if moss_options_omitted:data.pop("moss_image_options")
    files = {}
    source = Image.new("RGB", (48, 32), (40, 80, 120))
    if mode != "txt2img":
        files["image"] = ("source.png", png(source), "image/png")
    if mode == "inpaint":
        files["mask"] = ("mask.png", png(Image.new("L", source.size, 255)), "image/png")
    if mode == "outpaint":
        data.update(canvas_width="80", canvas_height="48", place_x="16", place_y="0")
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post(f"/api/v1/generate/{mode}", data=data, files=files)
    response = asyncio.run(run())
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["success"] and result["actual_seed"] == 14
    if skip:
        filenames = result["filenames"]
        assert result["filename"] == filenames[0] and len(result["image_paths"]) == count
        assert store.query(GeneratedImage).count() == 0
    else:
        assert result["image"] == result["images"][0] and len(result["images"]) == count
        rows = store.query(GeneratedImage).order_by(GeneratedImage.id).all()
        assert [row.seed for row in rows] == [14 + index for index in range(count)]
        assert [row.ancestral_seed for row in rows] == [71 + index for index in range(count)]
        assert all(row.generation_type == mode for row in rows)
        filenames = [row.filename for row in rows]
    assert len(filenames) == count and len(set(filenames)) == count
    for index, name in enumerate(filenames):
        with Image.open(Path(settings.outputs_dir) / name) as image:
            metadata = json.loads(image.text["sushi_parameters"])
            assert metadata["seed"] == 14 + index
            assert metadata["ancestral_seed"] == 71 + index
            assert metadata["batch_size"] == 1
            assert metadata["moss_image_actual"]["batch_index"] == index
            if moss_options_omitted:assert metadata["moss_image_actual"]["options"]["uncond_skip_layers"] == []
            assert metadata["moss_image_actual"]["sampling"]["sampler"] == "euler_a"
            if guidance_override:
                receipt=metadata["moss_image_actual"]["sampling"]
                assert receipt["guidance_trace"]
                for key,value in guidance_override.items():
                    if key.startswith(("cfg_schedule_","dynamic_threshold_")):assert receipt["guidance"][key]==value
                    if key.startswith('nag_'):assert receipt['nag']['options'][key]==value
                if guidance_override.get('nag_enable'):assert receipt['nag']['paired_evaluations']>0


@pytest.mark.parametrize("failure", ["save", "thumbnail", "flush", "commit", "cancel"])
def test_batch_failure_removes_files_and_rows(manager, store, monkeypatch, failure):
    values = params(batch_size=2)
    images, seed, ancestral = manager.generate_txt2img(values)
    values.update(seed=seed, ancestral_seed=ancestral)
    if failure == "save":
        original = persistence.save_image_with_metadata
        def broken(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("save failed")
        monkeypatch.setattr(persistence, "save_image_with_metadata", broken)
    elif failure == "thumbnail":
        original = persistence.create_thumbnail
        def broken(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("thumbnail failed")
        monkeypatch.setattr(persistence, "create_thumbnail", broken)
    elif failure in {"flush", "commit"}:
        def broken(*args, **kwargs):
            raise RuntimeError("database failed")
        monkeypatch.setattr(store, failure, broken)
    calls = 0
    def cancelled():
        nonlocal calls
        calls += 1
        return failure == "cancel" and calls >= 3
    with pytest.raises(RuntimeError):
        persistence.finish_moss_generation(images, db=store, params=values,
            generation_type="txt2img", generation_id=None, model_info=manager.current_model_info,
            lora_configs=[], skip_gallery=False, cancelled=cancelled)
    assert not list(Path(settings.outputs_dir).glob("*.png"))
    assert not list(Path(settings.thumbnails_dir).glob("*"))
    with Session(store.bind) as verification:
        assert verification.query(GeneratedImage).count() == 0


def test_seed_overflow_rejected_before_staging(manager):
    with pytest.raises(Exception, match="63-bit"):
        manager.generate_txt2img(params(seed=2**63-1, batch_size=2))


@pytest.mark.parametrize("skip", [False, True])
def test_skip_and_gallery_cancel_do_not_leave_partial_output(manager, store, monkeypatch, skip):
    values = params(batch_size=2)
    images, seed, ancestral = manager.generate_txt2img(values)
    values.update(seed=seed, ancestral_seed=ancestral)
    calls = 0
    def cancelled():
        nonlocal calls
        calls += 1
        return calls >= 3
    with pytest.raises(RuntimeError, match="cancelled"):
        persistence.finish_moss_generation(images, db=store, params=values,
            generation_type="txt2img", generation_id=None, model_info=manager.current_model_info,
            lora_configs=[], skip_gallery=skip, cancelled=cancelled)
    assert not list(Path(settings.outputs_dir).glob("*.png"))
    assert not list(Path(settings.thumbnails_dir).glob("*"))
    assert store.query(GeneratedImage).count() == 0


def test_output_receipt_mismatch_fails_before_save(manager, store):
    values = params(batch_size=2)
    images, seed, ancestral = manager.generate_txt2img(values)
    values.update(seed=seed, ancestral_seed=ancestral)
    with pytest.raises(ValueError, match="receipt"):
        persistence.finish_moss_generation(images[:1], db=store, params=values,
            generation_type="txt2img", generation_id=None, model_info=manager.current_model_info,
            lora_configs=[], skip_gallery=False)
    assert not list(Path(settings.outputs_dir).glob("*.png"))


def test_batch_response_contract_and_ssot_default():
    import inspect
    import yaml
    from api.param_defaults import GENERATION_DEFAULTS
    spec = yaml.safe_load(Path("openapi.yaml").read_text(encoding="utf-8-sig"))
    properties = spec["components"]["schemas"]["GenerationResponse"]["properties"]
    for key in ("images", "filenames", "image_paths"):
        assert properties[key]["type"] == "array"
    assert inspect.signature(routes.generate_txt2img).parameters["batch_size"].default.default == GENERATION_DEFAULTS["batch_size"]
