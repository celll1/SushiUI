"""Checkpoint config fallback follows SSOT while preserving explicit overrides."""
import pytest
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.training_config import _build_train_section


@pytest.mark.parametrize('key',['gradient_checkpointing','cpu_offload_checkpointing','async_cpu_offload_checkpointing'])
def test_missing_default_follows_ssot_and_explicit_value_wins(monkeypatch,key):
    original=D[key];monkeypatch.setitem(D,key,not original)
    def build(values):return _build_train_section(values,total_steps=10,epochs=None,train_unet=True,train_text_encoder=False,arch='moss_image')
    assert build({})[key] is D[key]
    assert build({key:original})[key] is original
