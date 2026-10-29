"""Shared optional TE resolution borrows complete configured models before download."""
import json
import hashlib
from pathlib import Path
import pytest
from core.models.common import te_store, model_root, component_identity


@pytest.fixture
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(te_store, "_models_dir", lambda: str(tmp_path / "store"))
    monkeypatch.setattr(te_store, "_probe_hf_cache", lambda family: None)
    monkeypatch.setattr(model_root, "configured_model_roots", lambda: [str(tmp_path / "models")])
    index = component_identity.ComponentIndex(tmp_path / "index.json")
    monkeypatch.setattr(component_identity, "ComponentIndex", lambda: index)
    entry = dict(te_store.TE_REGISTRY["gemma-2-2b-it"])
    content = {"config.json": json.dumps(entry["config_identity"]).encode(),
               "model.safetensors": b"tiny test weight fixture"}
    entry["public_files"] = {name: (len(raw), "sha256", hashlib.sha256(raw).hexdigest()) for name, raw in content.items()}
    monkeypatch.setitem(te_store.TE_REGISTRY, "gemma-2-2b-it", entry)
    return tmp_path


def gemma(path, *, wrong=False):
    path.mkdir(parents=True)
    config = dict(te_store.TE_REGISTRY["gemma-2-2b-it"]["config_identity"])
    if wrong: config["hidden_size"] = 1024
    (path / "config.json").write_text(json.dumps(config))
    (path / "model.safetensors").write_bytes(b"tiny test weight fixture")
    return path


def test_borrow_native_model_component_in_place_without_download(offline, monkeypatch):
    path = gemma(offline / "models/other-model/text_encoder")
    monkeypatch.setattr(te_store, "_download_into_store", lambda *a: pytest.fail("borrow instead of download"))
    assert Path(te_store.resolve_te_dir("gemma-2-2b-it")) == path
    assert not (offline / "store").exists()
    assert Path(te_store.resolve_te_dir("gemma-2-2b-it")) == path


def test_other_encoder_family_is_not_borrowed(offline, monkeypatch):
    gemma(offline / "models/other-model/text_encoder", wrong=True)
    assert te_store.resolve_te_dir("gemma-2-2b-it", download=False) is None


def test_partial_shard_directory_does_not_shadow_recovery(offline):
    path = gemma(offline / "models/other-model/text_encoder")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "missing.safetensors"}}))
    assert not te_store._has_te_dir(str(path))
    assert te_store.resolve_te_dir("gemma-2-2b-it", download=False) is None


def test_same_geometry_different_weights_are_not_default_encoder(offline):
    path = gemma(offline / "models/other-model/text_encoder")
    (path / "model.safetensors").write_bytes(b"x" * len(b"tiny test weight fixture"))
    assert te_store.resolve_te_dir("gemma-2-2b-it", download=False) is None


def test_new_default_download_requests_one_weight_representation(tmp_path, monkeypatch):
    import huggingface_hub
    from core.models.common.te_public_assets import GEMMA_FILES, GEMMA_REVISION
    monkeypatch.setattr(te_store, "_models_dir", lambda: str(tmp_path))
    called = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: called.append(k))
    te_store._download_into_store("gemma-2-2b-it")
    assert called[0]["revision"] == GEMMA_REVISION
    assert set(called[0]["allow_patterns"]) == set(GEMMA_FILES)
    assert "gemma-2-2b-it.safetensors" not in called[0]["allow_patterns"]


def test_unreadable_root_does_not_prevent_other_borrow(offline, monkeypatch):
    denied = offline / "denied"; denied.mkdir()
    path = gemma(offline / "models/other-model/text_encoder")
    monkeypatch.setattr(model_root, "configured_model_roots", lambda: [str(denied), str(offline / "models")])
    original = Path.iterdir
    def scan(self):
        if self == denied: raise PermissionError("fixture denied")
        return original(self)
    monkeypatch.setattr(Path, "iterdir", scan)
    monkeypatch.setattr(te_store, "_download_into_store", lambda *a: pytest.fail("borrow instead of download"))
    assert Path(te_store.resolve_te_dir("gemma-2-2b-it")) == path


def test_malformed_config_is_not_borrowed(offline):
    path = gemma(offline / "models/other-model/text_encoder")
    (path / "config.json").write_text("[]")
    assert te_store.resolve_te_dir("gemma-2-2b-it", download=False) is None



def test_pinned_shards_do_not_authorize_an_unverified_monolithic_override(offline, monkeypatch):
    path = gemma(offline / "models/other-model/text_encoder")
    shard = path / "shard.safetensors"
    shard.write_bytes(b"pinned shard fixture")
    shard_index = path / "model.safetensors.index.json"
    shard_index.write_text(json.dumps({"weight_map": {"a": shard.name}}))
    entry = dict(te_store.TE_REGISTRY["gemma-2-2b-it"])
    entry["public_files"] = {
        file.name: (file.stat().st_size, "sha256", hashlib.sha256(file.read_bytes()).hexdigest())
        for file in (path / "config.json", shard_index, shard)
    }
    monkeypatch.setitem(te_store.TE_REGISTRY, "gemma-2-2b-it", entry)
    assert te_store.resolve_te_dir("gemma-2-2b-it", download=False) is None
    assert (path / "model.safetensors").is_file()
    (path / "model.safetensors").unlink()
    assert Path(te_store.resolve_te_dir("gemma-2-2b-it", download=False)) == path
