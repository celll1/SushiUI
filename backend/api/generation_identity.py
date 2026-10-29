"""Optional queued-model admission, isolated per HTTP task and backend instance."""
import contextvars
import json
from typing import Optional
from urllib.parse import unquote
from uuid import uuid4

from fastapi import Header
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.error_handlers import APIError
from api.param_defaults import GENERATION_TRANSPORT_DEFAULTS
from core.model_state_coordinator import model_state_coordinator

SERVER_ID = uuid4().hex


class GenerationModelIdentity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: int = Field(strict=True, ge=1, le=1)
    server_id: str = Field(strict=True, pattern=r"^[0-9a-f]{32}$")
    type: str = Field(strict=True, min_length=1, max_length=64)
    source: str = Field(strict=True, min_length=1, max_length=4096)
    model_revision: int = Field(strict=True, ge=0)
    component_revision: int = Field(strict=True, ge=0)


_expected = contextvars.ContextVar("queued_model_identity", default=None)


def _revisions(manager):
    return (int(getattr(manager, "model_revision", 0)), int(getattr(manager, "component_revision", 0)))


def capture_model_identity(manager):
    before = _revisions(manager)
    if model_state_coordinator.snapshot()["mutation"] is not None:
        return None
    info = dict(manager.current_model_info or {})
    if not info.get("type") or not info.get("source") or getattr(manager, "component_health", None) in ("mutating", "degraded", "unloaded"):
        return None
    after = _revisions(manager)
    if before != after or model_state_coordinator.snapshot()["mutation"] is not None:
        return None
    return dict(schema_version=1, server_id=SERVER_ID, type=info["type"], source=info["source"],
                model_revision=after[0], component_revision=after[1])


async def generation_identity_dependency(raw: Optional[str] = Header(
    GENERATION_TRANSPORT_DEFAULTS["expected_model"], alias="X-SushiUI-Expected-Model", max_length=8192,
)):
    expected = None
    if raw is not None:
        try:
            expected = GenerationModelIdentity.model_validate(json.loads(unquote(raw, errors="strict")))
        except (ValueError, TypeError, ValidationError, RecursionError) as exc:
            raise APIError("Invalid queued model identity", status_code=400,
                           code="generation_identity_invalid") from exc
    token = _expected.set(expected)
    try:
        yield
    finally:
        _expected.reset(token)


def validate_expected_model(manager):
    # Caller owns a generation lease: load/switch cannot pass this comparison.
    expected = _expected.get()
    if expected is not None and capture_model_identity(manager) != expected.model_dump():
        raise APIError("The queued model or components changed", status_code=409,
                       detail="Refresh the model and queue the request again.", code="generation_identity_mismatch")
