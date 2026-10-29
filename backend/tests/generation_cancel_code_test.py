"""Cancellation tags reach the HTTP envelope without a model or CUDA work."""
import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from core.inference import cancellation
from api import generation_status
from api.error_handlers import GenerationError, register_error_handlers


def test_shared_cancel_check_keeps_runtimeerror_compatibility(monkeypatch):
    monkeypatch.setattr(cancellation, "is_cancelled", lambda: False)
    cancellation.raise_if_cancelled()
    monkeypatch.setattr(cancellation, "is_cancelled", lambda: True)
    with pytest.raises(RuntimeError) as raised:
        cancellation.raise_if_cancelled()
    assert isinstance(raised.value, cancellation.GenerationCancelled)
    assert generation_status.error_context(raised.value, 0)["code"] == "generation_cancelled"


def test_architecture_cancel_types_share_the_code():
    from core.models.iris_3b.runtime import IrisCancelled
    from core.models.ming_image_01.sampling import MingGenerationCancelled
    for cls in (IrisCancelled, MingGenerationCancelled):
        assert isinstance(cls("fixture"), RuntimeError)
        assert generation_status.error_context(cls("fixture"), 0)["code"] == "generation_cancelled"


def test_cancel_code_reaches_real_http_response():
    app=FastAPI();register_error_handlers(app)
    @app.post("/cancel-probe")
    def probe():
        error=cancellation.GenerationCancelled("Generation cancelled by user")
        raise GenerationError("Generation failed",detail=str(error),**generation_status.error_context(error,0))
    async def call():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            return await client.post("/cancel-probe")
    response=asyncio.run(call())
    assert response.status_code == 500
    assert response.json()["code"] == "generation_cancelled"


def test_unrelated_cancel_text_is_not_tagged():
    error=RuntimeError("Cannot open fixture-cancelled.safetensors")
    assert generation_status.error_context(error,0)["code"] is None


def test_img2txt_http_refusal_preserves_context_status_and_headers(monkeypatch):
    from contextlib import asynccontextmanager
    import io
    import json
    from fastapi import HTTPException, UploadFile
    from PIL import Image
    from api import routes
    from api.param_defaults import IMG2TXT_DEFAULTS
    from core import pipeline
    from core.gpu_coordinator import gpu_coordinator
    from core.model_state_coordinator import model_state_coordinator
    live=SimpleNamespace(current_model_info={"type":"sensenova","source":"fixture"},
        is_sensenova_model=True,is_sensenova_sdxl_chimera_model=False,
        component_health="ready",reset_cancel_flag=lambda:None,consume_load_warnings=lambda:[])
    monkeypatch.setattr(routes,"pipeline_manager",live)
    monkeypatch.setattr(pipeline,"pipeline_manager",live)
    @asynccontextmanager
    async def refused(**kwargs):
        generation_status.add_warning("fixture warning",code="fixture_notice")
        raise HTTPException(status_code=409,detail="fixture refusal",headers={"Retry-After":"2"})
        yield
    monkeypatch.setattr(gpu_coordinator,"generation_slot",refused)
    data=io.BytesIO();Image.new("RGB",(2,2)).save(data,format="PNG");data.seek(0)
    args={key:IMG2TXT_DEFAULTS[key] for key in ("task","instruction","max_new_tokens","do_sample","temperature","top_p","top_k","repetition_penalty","seed","prompt_template_version")}
    args.update(images=[UploadFile(file=data,filename="synthetic.png")],hint_tags="[]",loras="[]")
    active=model_state_coordinator.snapshot()["active_generations"]
    result=asyncio.run(routes.generate_img2txt(**args))
    assert result.status_code==409 and result.headers["Retry-After"]=="2"
    assert json.loads(result.body)["detail"]=="fixture refusal"
    assert json.loads(result.body)["warnings"][0]["code"]=="fixture_notice"
    assert model_state_coordinator.snapshot()["active_generations"]==active
