"""Anima checkpoint identity wins over local names, while owner choices remain explicit."""
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from core.models.anima import te_source
from core.models.common import component_identity


def header(path, tag="a"):
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = {"__metadata__": {"fixture": tag}, "model.embed_tokens.weight": {"shape": [151936, 1024]}}
    entries.update({f"model.layers.{i}.self_attn.q_proj.weight": {"shape": [1024, 1024]} for i in range(28)})
    raw = json.dumps(entries).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return path


def checkpoint(path, reference=None):
    metadata = {"modelspec.architecture": "anima"}
    if reference is not None: metadata.update(component_identity.reference_metadata(reference))
    save_file({"marker": torch.ones(1)}, str(path), metadata=metadata)
    return path


@pytest.fixture
def index(tmp_path, monkeypatch):
    result = component_identity.ComponentIndex(tmp_path / "local-index.json")
    monkeypatch.setattr(te_source, "ComponentIndex", lambda: result)
    from core.models.common import model_root
    monkeypatch.setattr(model_root, "configured_model_roots", lambda primary=None: [str(tmp_path / "models")])
    return result


def test_expected_digest_wins_over_preferred_filename(tmp_path, monkeypatch, index):
    right = header(tmp_path / "models/text_encoders/custom-name.safetensors", "a")
    wrong = header(tmp_path / "models/text_encoders/qwen_3_06b_base.safetensors", "b")
    build_index = component_identity.ComponentIndex(tmp_path / "training-index.json")
    expected = build_index.describe(right, te_source.TE_TYPE)
    model = checkpoint(tmp_path / "model.safetensors", expected)
    assert te_source.resolve_declared(str(model), index=index) == str(right.resolve())
    assert index.describe(wrong, te_source.TE_TYPE)["sha256"] != expected["sha256"]


def test_moved_environment_uses_declared_hash_without_local_path(tmp_path, monkeypatch, index):
    original = header(tmp_path / "training/private-user-name.safetensors")
    expected = index.describe(original, te_source.TE_TYPE)
    model = checkpoint(tmp_path / "model.safetensors", expected)
    moved = tmp_path / "models/text_encoders/renamed.safetensors"
    moved.parent.mkdir(parents=True); original.replace(moved)
    assert te_source.resolve_declared(str(model)) == str(moved.resolve())
    assert "private-user-name" not in json.dumps(expected)


def test_warm_resolution_does_not_rescan_model_roots(tmp_path, monkeypatch, index):
    right = header(tmp_path / "encoder.safetensors")
    model = checkpoint(tmp_path / "model.safetensors", index.describe(right, te_source.TE_TYPE))
    monkeypatch.setattr(te_source, "candidates", lambda *a, **k: pytest.fail("warm lookup must use index"))
    assert te_source.resolve_declared(str(model)) == str(right.resolve())


def test_missing_declared_weights_requires_selection_and_never_downloads(tmp_path, monkeypatch, index):
    import huggingface_hub
    right = header(tmp_path / "encoder.safetensors")
    expected = index.describe(right, te_source.TE_TYPE); right.unlink()
    model = checkpoint(tmp_path / "model.safetensors", expected)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: pytest.fail("no implicit download"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("no implicit download"))
    monkeypatch.setattr(te_source, "cached_hf_candidates", lambda reference: [])
    header(tmp_path / "models/text_encoders/qwen_3_06b_base.safetensors", "b")
    with pytest.raises(component_identity.ComponentResolutionError, match="Select text_encoder_file explicitly"):
        te_source.resolve_declared(str(model))


def test_explicit_compatible_replacement_is_allowed_but_not_silent(tmp_path, index):
    right = header(tmp_path / "a.safetensors", "a")
    other = header(tmp_path / "b.safetensors", "b")
    expected = index.describe(right, te_source.TE_TYPE)
    model = checkpoint(tmp_path / "model.safetensors", expected)
    assert te_source.resolve_declared(str(model), explicit=str(other)) == str(other.resolve())
    trainer = SimpleNamespace(_anima_te_reference=te_source.describe(str(other)), _anima_te_provenance_required=True)
    assert component_identity.read_reference(te_source.export_metadata(trainer))["sha256"] != expected["sha256"]
    assert te_source.checkpoint_reference(model) == expected


def test_invalid_declaration_is_not_bypassed_by_explicit_selection(tmp_path, index):
    model = tmp_path / "model.safetensors"
    save_file({"marker": torch.ones(1)}, str(model), metadata={component_identity.METADATA_KEY: '{"local_path":"C:/private"}'})
    other = header(tmp_path / "encoder.safetensors")
    with pytest.raises(component_identity.ComponentResolutionError):
        te_source.resolve_declared(str(model), explicit=str(other))


def test_legacy_checkpoint_preserves_checked_discovery(tmp_path, monkeypatch, index):
    model = checkpoint(tmp_path / "model.safetensors")
    monkeypatch.setattr(te_source, "candidates", lambda *a, **k: pytest.fail("legacy discovery owns this path"))
    assert te_source.resolve_declared(str(model)) is None


def test_official_origin_only_follows_checksum_not_filename(tmp_path, monkeypatch, index):
    path = header(tmp_path / "qwen_3_06b_base.safetensors")
    actual = te_source.describe(str(path))
    assert "source" not in actual
    monkeypatch.setattr(te_source, "OFFICIAL_SHA256", actual["sha256"])
    assert te_source.describe(str(path))["source"] == te_source.OFFICIAL_SOURCE


def test_training_resume_refuses_another_encoder(tmp_path, index):
    a = index.describe(header(tmp_path / "a.safetensors", "a"), te_source.TE_TYPE)
    b = index.describe(header(tmp_path / "b.safetensors", "b"), te_source.TE_TYPE)
    model = checkpoint(tmp_path / "adapter.safetensors", a)
    te_source.validate_resume(model, a)
    with pytest.raises(component_identity.ComponentResolutionError, match="recorded text encoder"):
        te_source.validate_resume(model, b)


def test_lora_identity_checked_before_install_unless_explicit(tmp_path, index):
    from core.adapters import AdapterIncompatible
    a = index.describe(header(tmp_path / "a.safetensors", "a"), te_source.TE_TYPE)
    b = index.describe(header(tmp_path / "b.safetensors", "b"), te_source.TE_TYPE)
    files = [SimpleNamespace(metadata=component_identity.reference_metadata(a))]
    te_source.validate_adapter_references(files, a)
    with pytest.raises(AdapterIncompatible, match="select text_encoder_file explicitly"):
        te_source.validate_adapter_references(files, b)
    te_source.validate_adapter_references(files, b, explicit=True)


def test_full_and_lora_checkpoint_saves_export_same_reference(tmp_path, monkeypatch, index):
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter, AnimaLoRAAdapter
    from core.models.anima import residual_unet
    monkeypatch.setattr(residual_unet, "native_config", lambda model: {"test": True})
    monkeypatch.setattr(residual_unet, "model_topology_metadata", lambda model: {})
    reference = index.describe(header(tmp_path / "encoder.safetensors"), te_source.TE_TYPE)
    trainer = SimpleNamespace(transformer=torch.nn.Linear(2, 2), config={}, bundle_vae=False,
        _anima_te_reference=reference, _anima_te_provenance_required=True)
    full = AnimaFullParameterAdapter.__new__(AnimaFullParameterAdapter); full.trainer = trainer
    saved = full.write_checkpoint(3, 0, tmp_path / "saved.safetensors")
    assert te_source.checkpoint_reference(saved) == reference
    lora = AnimaLoRAAdapter.__new__(AnimaLoRAAdapter)
    lora.trainer = trainer; lora.lora_rank = 4; lora.lora_alpha = 4; lora.scope = {"attention": True}
    metadata = lora.checkpoint_metadata({}, 3, 0)
    assert component_identity.read_reference(metadata) == reference
    assert str(tmp_path) not in json.dumps(metadata)


def test_required_training_reference_is_not_silently_omitted():
    with pytest.raises(component_identity.ComponentResolutionError, match="requires the loaded"):
        te_source.export_metadata(SimpleNamespace(_anima_te_provenance_required=True))


def test_sharded_checkpoint_metadata_roundtrip_and_mismatch_refusal(tmp_path, index):
    from core.models.common.single_file_format import save_single_file_state
    reference = index.describe(header(tmp_path / "encoder.safetensors"), te_source.TE_TYPE)
    result = save_single_file_state({"a": torch.ones(2), "b": torch.zeros(2)},
        component_identity.reference_metadata(reference), str(tmp_path / "sharded.safetensors"), max_shard_bytes=8)
    assert te_source.checkpoint_reference(result) == reference
    payload = json.loads(Path(result).read_text())
    payload["metadata"].pop(component_identity.METADATA_KEY)
    Path(result).write_text(json.dumps(payload))
    with pytest.raises(component_identity.ComponentResolutionError, match="index and shards disagree"):
        te_source.checkpoint_reference(result)


def test_split_wrapper_does_not_turn_automatic_te_into_explicit_override(tmp_path, monkeypatch, index):
    from core.model_loader import ModelLoader
    from core.models.anima import anima_loader
    root = tmp_path / "base"
    (root / "split_files/diffusion_models").mkdir(parents=True)
    good = header(tmp_path / "good.safetensors", "a")
    expected = index.describe(good, te_source.TE_TYPE)
    checkpoint(root / "split_files/diffusion_models/model.safetensors", expected)
    header(root / "split_files/text_encoders/qwen_3_06b_base.safetensors", "b")
    def load(**kwargs):
        assert kwargs["text_encoder_path"] is None
        selected = te_source.resolve_declared(kwargs["dit_path"], explicit=kwargs["text_encoder_path"], companion_path=kwargs["companion_path"])
        assert selected == str(good.resolve())
        return {}
    monkeypatch.setattr(anima_loader, "load_anima_components", load)
    assert ModelLoader.load_anima_from_files(str(root))["text_encoder_explicit"] is False


def test_adapter_resume_resolves_its_te_before_loading_base(tmp_path, monkeypatch, index):
    from core.model_loader import ModelLoader
    from core.training.ops import anima_ops
    good = header(tmp_path / "good.safetensors")
    expected = index.describe(good, te_source.TE_TYPE)
    adapter = checkpoint(tmp_path / "adapter.safetensors", expected)
    trainer = SimpleNamespace(model_path="base", resume_from_checkpoint=str(adapter), log_prefix="test", weight_dtype=torch.float32)
    class ReachedLoad(Exception): pass
    def load(**kwargs):
        assert kwargs["text_encoder_path"] == str(good.resolve())
        raise ReachedLoad
    monkeypatch.setattr(ModelLoader, "load_anima_from_files", load)
    with pytest.raises(ReachedLoad):
        anima_ops.load_components(trainer)


@pytest.mark.parametrize("mapping", [None, [], {}, {"a": []}, {"a": "../outside.safetensors"}])
def test_malformed_checkpoint_shard_mapping_is_refused(tmp_path, mapping):
    model = tmp_path / "bad.safetensors.index.json"
    model.write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(component_identity.ComponentResolutionError):
        te_source.checkpoint_reference(model)


def test_export_drops_unverified_repository_hint(tmp_path, index, monkeypatch):
    reference = index.describe(header(tmp_path / "encoder.safetensors"), te_source.TE_TYPE)
    reference["source"] = dict(repo_id="private-owner/private-model", revision="a" * 40, path="encoder.safetensors")
    trainer = SimpleNamespace(_anima_te_reference=reference)
    exported = component_identity.read_reference(te_source.export_metadata(trainer))
    assert "source" not in exported
    assert "source" in reference
    monkeypatch.setattr(te_source, "OFFICIAL_SHA256", reference["sha256"])
    exported = component_identity.read_reference(te_source.export_metadata(trainer))
    assert exported["source"] == te_source.OFFICIAL_SOURCE


def test_describe_canonicalizes_official_source_without_second_index_write(tmp_path, index, monkeypatch):
    path = header(tmp_path / "encoder.safetensors")
    reference = index.describe(path, te_source.TE_TYPE)
    monkeypatch.setattr(te_source, "OFFICIAL_SHA256", reference["sha256"])
    monkeypatch.setattr(index, "_write", lambda *a: pytest.fail("warm identity must not write"))
    assert te_source.describe(path, index=index)["source"] == te_source.OFFICIAL_SOURCE


def test_bad_directory_config_is_not_compatible(tmp_path):
    (tmp_path / "config.json").write_text("[]")
    assert not te_source.compatible(tmp_path)


def test_unreadable_root_does_not_hide_other_configured_encoder(tmp_path, index, monkeypatch):
    denied = tmp_path / "denied"; denied.mkdir()
    right = header(tmp_path / "models/text_encoders/encoder.safetensors")
    from core.models.common import model_root
    monkeypatch.setattr(model_root, "configured_model_roots", lambda primary=None: [str(denied), str(tmp_path / "models")])
    original = Path.iterdir
    def scan(self):
        if self == denied: raise PermissionError("fixture denied")
        return original(self)
    monkeypatch.setattr(Path, "iterdir", scan)
    assert str(right) in te_source.candidates(str(tmp_path / "model.safetensors"))



@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("slot,fail", [("vae", False), ("vae", True), ("text_encoder", False), ("text_encoder", True)])
def test_component_switch_preserves_encoder_intent_through_restore_and_restart(tmp_path, monkeypatch, explicit, slot, fail):
    from core.adapters import AdapterIncompatible
    from core.model_loader import ModelLoader
    from core.models.anima import anima_loader
    from core.models.components import component_switcher
    from core.pipeline import DiffusionPipelineManager
    from core import pipeline
    old_te = str(tmp_path / "original.safetensors")
    old_vae = str(tmp_path / "original-vae.safetensors")
    selected = str(tmp_path / "replacement.safetensors")
    reference = dict(schema_version=1, component="text_encoder", te_type=te_source.TE_TYPE,
                     format="single_file", sha256="a" * 64, size=100)
    mismatch = dict(reference, sha256="b" * 64)
    files = [SimpleNamespace(metadata=component_identity.reference_metadata(mismatch))]
    manager = DiffusionPipelineManager.__new__(DiffusionPipelineManager)
    manager.current_model_info = dict(type="anima", source="base", source_type="safetensors")
    manager.anima_components = dict(paths=dict(text_encoder=old_te, vae=old_vae),
        text_encoder_explicit=explicit, text_encoder_reference=reference)
    config_path = tmp_path / "last-model.json"
    monkeypatch.setattr(pipeline, "LAST_MODEL_CONFIG_FILE", config_path)
    monkeypatch.setattr(component_switcher, "_release_device_cache", lambda: None)
    def load_components(**kwargs):
        return dict(paths=dict(text_encoder=kwargs["text_encoder_path"], vae=kwargs["vae_path"]),
                    text_encoder_reference=reference)
    monkeypatch.setattr(anima_loader, "load_anima_components", load_components)
    def reload(source_type, source, pipeline_type, **kwargs):
        if fail and selected in (kwargs["text_encoder_path"], kwargs["vae_path"]):
            manager.anima_components = None
            raise RuntimeError("replacement failed")
        manager.anima_components = ModelLoader.load_anima_from_files(
            source, device="cpu", models_root=str(tmp_path),
            text_encoder_path=kwargs["text_encoder_path"], vae_path=kwargs["vae_path"],
            **({"text_encoder_explicit": kwargs["text_encoder_explicit"]} if "text_encoder_explicit" in kwargs else {}))
        manager._save_last_model(source_type, source, pipeline_type, **{
            key: value for key, value in kwargs.items() if key != "force_reload"})
    manager._load_model_locked = reload
    if fail:
        with pytest.raises(component_switcher.ComponentSwitchFailed):
            component_switcher._switch_anima_component(manager, slot, {"_path": selected})
    else:
        component_switcher._switch_anima_component(manager, slot, {"_path": selected})
    expected_explicit = explicit or (slot == "text_encoder" and not fail)
    assert manager.anima_components["text_encoder_explicit"] is expected_explicit
    if expected_explicit:
        te_source.validate_adapter_references(files, reference, explicit=expected_explicit)
    else:
        with pytest.raises(AdapterIncompatible):
            te_source.validate_adapter_references(files, reference, explicit=expected_explicit)
    calls = []
    manager.load_model = lambda **kwargs: calls.append(kwargs)
    manager._auto_load_last_model()
    assert calls[0]["text_encoder_explicit"] is expected_explicit
