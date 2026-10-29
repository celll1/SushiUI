"""Public load selection and preflight preserve the previously loaded model."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from core.models.common.component_identity import ComponentIndex, ComponentResolutionError, reference_metadata


def test_unresolved_reference_refuses_before_live_model_is_torn_down(tmp_path, monkeypatch):
    from core.pipeline import DiffusionPipelineManager
    from core.models.anima import te_source
    path = tmp_path / "missing-te.safetensors"; path.write_bytes(b"missing")
    index = ComponentIndex(tmp_path / "index.json")
    reference = index.describe(path, "qwen3_06b"); path.unlink()
    model = tmp_path / "model.safetensors"
    save_file({"marker": torch.ones(1)}, str(model), metadata={
        "modelspec.architecture": "anima", **reference_metadata(reference)})
    monkeypatch.setattr(te_source, "ComponentIndex", lambda: index)
    monkeypatch.setattr(te_source, "candidates", lambda *a, **k: [])
    monkeypatch.setattr(te_source, "cached_hf_candidates", lambda *a: [])
    manager = DiffusionPipelineManager.__new__(DiffusionPipelineManager)
    live_model = object(); live_info = {"type": "sdxl", "source": "keep-current"}
    manager.current_model_info = live_info; manager.txt2img_pipeline = live_model
    with pytest.raises(ComponentResolutionError, match="Select text_encoder_file explicitly"):
        manager._load_model_locked("safetensors", str(model))
    assert manager.current_model_info is live_info and manager.txt2img_pipeline is live_model


@pytest.mark.parametrize("source_type", ["safetensors", "diffusers"])
def test_public_encoder_choice_reaches_anima_loader(source_type, monkeypatch, tmp_path):
    from core.model_loader import ModelLoader
    monkeypatch.setattr(ModelLoader, "detect_model_type", lambda path: "anima")
    expected = object(); load = Mock(return_value=expected)
    monkeypatch.setattr(ModelLoader, "load_anima_from_files", load)
    path = tmp_path / "checkpoint"
    if source_type == "diffusers": path.mkdir()
    else: path.write_bytes(b"fixture")
    assert ModelLoader.load_model(source_type, str(path), text_encoder_file="chosen-qwen") is expected
    assert load.call_args.kwargs["text_encoder_path"] == "chosen-qwen"
    with pytest.raises(ValueError, match="clip_projection_file"):
        ModelLoader.load_model(source_type, str(path), text_encoder_file="chosen-qwen", clip_projection_file="invalid")


def test_load_route_reports_selection_required_as_http400(monkeypatch):
    from fastapi import FastAPI
    import asyncio
    import httpx
    from api import routes
    manager = SimpleNamespace(load_model=Mock(side_effect=ComponentResolutionError("Select text_encoder_file explicitly")))
    monkeypatch.setattr(routes, "pipeline_manager", manager)
    app = FastAPI(); app.post("/models/load")(routes.load_model)
    async def call():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/models/load", data={"source_type": "safetensors", "source": "model", "text_encoder_file": "chosen-qwen"})
    response = asyncio.run(call())
    assert response.status_code == 400
    assert "Select text_encoder_file explicitly" in response.json()["detail"]
    assert manager.load_model.call_args.kwargs["text_encoder_file"] == "chosen-qwen"
