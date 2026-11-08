"""Bounded checkpoint transfers and exact single-file/shard restoration."""
from types import SimpleNamespace
from pathlib import Path
import sys

import pytest
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None

from core.models.common import streaming_safetensors as streaming
from core.models.common.single_file_format import read_state_dict, save_single_file_state


@pytest.mark.parametrize("shard_bytes", [10 ** 9, 48])
def test_streamed_checkpoint_roundtrip(tmp_path, shard_bytes):
    state = {
        "fp32": torch.arange(60).reshape(3, 4, 5).float().transpose(0, 2),
        "bf16": torch.arange(35).reshape(5, 7).bfloat16(),
        "scalar": torch.tensor(19, dtype=torch.int64),
        "empty": torch.empty(0, 3),
        "bool": torch.tensor([True, False]),
    }
    path = save_single_file_state(state, {"step": 13}, str(tmp_path / "model.safetensors"),
                                  max_shard_bytes=shard_bytes, stream_tensors=True)
    loaded, metadata = read_state_dict(path)
    assert metadata["step"] == "13"
    assert loaded.keys() == state.keys()
    for key, value in state.items():
        torch.testing.assert_close(loaded[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(200,), (7, 11), (3, 7, 11)])
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "strided"])
def test_chunk_budget_and_row_major_order(shape, layout):
    value = torch.arange(torch.tensor(shape).prod()).reshape(shape).float()
    if layout == "transpose" and len(shape) > 1:
        value = value.transpose(0, -1)
    elif layout == "strided":
        value = value[..., ::2]
    pieces = list(streaming.cpu_chunks(value, max_bytes=28))
    assert all(piece.is_contiguous() and piece.numel() * piece.element_size() <= 28 for piece in pieces)
    torch.testing.assert_close(torch.cat([piece.reshape(-1) for piece in pieces]), value.reshape(-1), rtol=0, atol=0)


def test_atomic_overwrite_preserves_previous_file_on_transfer_failure(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    state = {"weight": torch.arange(12).float()}
    streaming.save_state_streaming(state, {"step": "1"}, path)
    previous = path.read_bytes()

    def interrupted(_):
        yield torch.ones(1)
        raise RuntimeError("transfer failed")

    with monkeypatch.context() as patch:
        patch.setattr(streaming, "cpu_chunks", interrupted)
        with pytest.raises(RuntimeError, match="transfer failed"):
            streaming.save_state_streaming(state, {"step": "2"}, path)
    assert path.read_bytes() == previous
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]
    streaming.save_state_streaming({"weight": state["weight"] + 1}, {"step": "2"}, path)
    with safe_open(path, framework="pt") as reader:
        assert reader.metadata()["step"] == "2"
        torch.testing.assert_close(reader.get_tensor("weight"), state["weight"] + 1, rtol=0, atol=0)


def test_anima_adapter_does_not_materialize_full_cpu_state(tmp_path, monkeypatch):
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.models.anima.anima_models import Anima
    transformer = Anima(max_img_h=16, max_img_w=16, max_frames=1,
        in_channels=16, out_channels=16, model_channels=24, num_blocks=1,
        num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
        use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
    owner = SimpleNamespace(transformer=transformer, bundle_vae=False, vae=None,
                            text_encoder=None, config={})
    seen = {}

    def capture(state, metadata, path, **kwargs):
        seen.update(stream_tensors=kwargs.get("stream_tensors"), state=state)
        return path

    monkeypatch.setattr("core.models.common.single_file_format.save_single_file_state", capture)
    AnimaFullParameterAdapter(owner).write_checkpoint(13, 4, tmp_path / "model.safetensors")
    assert seen["stream_tensors"] is True
    originals = transformer.state_dict()
    assert all(value.data_ptr() == originals[key.removeprefix("net.")].data_ptr()
               for key, value in seen["state"].items())
