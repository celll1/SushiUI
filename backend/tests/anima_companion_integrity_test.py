"""A DiT checkpoint can never become a randomly initialized Qwen3 companion."""
import json
import struct
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import torch
from core.models.anima import anima_loader as loader
from core.models.anima import discovery


def header(path, *, valid=True, prefix="model."):
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = {"net.final_layer.linear.weight": {"shape": [4, 4]}}
    if valid:
        entries = {prefix+"embed_tokens.weight": {"shape": [151936, 1024]}}
        entries.update({prefix+f"layers.{i}.self_attn.q_proj.weight": {"shape": [1024, 1024]} for i in range(28)})
    data=json.dumps(entries).encode()
    path.write_bytes(struct.pack("<Q",len(data))+data)
    return path


@pytest.mark.parametrize("name", ["checkpoint.safetensors", "qwen_3_06b_base.safetensors", "qwen_fake.safetensors"])
def test_discovery_rejects_wrong_content_even_with_qwen_filename(tmp_path,name):
    header(tmp_path/name,valid=False)
    assert discovery._find_first(tmp_path,discovery.QWEN3_TE_PATTERNS) is None


@pytest.mark.parametrize("prefix", ["model.", ""])
def test_custom_encoder_names_require_matching_geometry(tmp_path,prefix):
    path=header(tmp_path/"custom.safetensors",prefix=prefix)
    assert discovery._find_first(tmp_path,discovery.QWEN3_TE_PATTERNS)==path


def test_legacy_training_save_resolves_configured_split_root(tmp_path,monkeypatch):
    from core.models.common import model_root
    checkpoint=header(tmp_path/"run"/"step.safetensors",valid=False)
    encoder=header(tmp_path/"models"/"split_files"/"text_encoders"/"qwen_3_06b_base.safetensors")
    monkeypatch.setattr(model_root,"configured_model_roots",lambda primary:[encoder.parents[2],encoder.parents[2]])
    resolved=loader.discover_anima_components(str(checkpoint),models_root=str(tmp_path/"empty"))
    assert resolved["text_encoder"]==str(encoder)
    assert resolved["vae"] is None


def test_ambiguous_encoders_require_explicit_selection(tmp_path,monkeypatch):
    from core.models.common import model_root
    checkpoint=header(tmp_path/"run"/"step.safetensors",valid=False)
    a=header(tmp_path/"a"/"text_encoders"/"qwen_3_06b_base.safetensors")
    b=header(tmp_path/"b"/"text_encoders"/"qwen_3_06b_base.safetensors")
    monkeypatch.setattr(model_root,"configured_model_roots",lambda primary:[a.parents[1],b.parents[1]])
    with pytest.raises(ValueError,match="Multiple compatible"):
        loader.discover_anima_components(str(checkpoint))
    assert loader.discover_anima_components(str(checkpoint),text_encoder_override=str(b))["text_encoder"]==str(b)


def test_wrong_checkpoint_rejected_before_tokenizer_or_model_allocation(tmp_path,monkeypatch):
    import transformers
    wrong=header(tmp_path/"step.safetensors",valid=False)
    constructor=Mock(side_effect=AssertionError("must not allocate a random Qwen3"))
    monkeypatch.setattr(transformers,"Qwen3ForCausalLM",constructor)
    with pytest.raises(ValueError,match="Invalid Anima Qwen3"):
        loader.load_qwen3_text_encoder(str(wrong))
    constructor.assert_not_called()


@pytest.mark.parametrize("missing", [[], ["layers.0.self_attn.q_proj.weight"]])
def test_valid_header_still_requires_all_loaded_encoder_parameters(tmp_path,monkeypatch,missing):
    import transformers
    source=header(tmp_path/"qwen.safetensors")
    module=torch.nn.Linear(2,2)
    module.load_state_dict=Mock(return_value=SimpleNamespace(missing_keys=missing,unexpected_keys=[]))
    module.config=SimpleNamespace(use_cache=True)
    tokenizer=SimpleNamespace(pad_token=None,eos_token="eos")
    monkeypatch.setattr(transformers.AutoTokenizer,"from_pretrained",lambda *a,**k:tokenizer)
    monkeypatch.setattr(transformers.Qwen3Config,"from_pretrained",lambda *a,**k:object())
    monkeypatch.setattr(transformers,"Qwen3ForCausalLM",lambda *a,**k:SimpleNamespace(model=module))
    monkeypatch.setattr(loader,"safetensors_load_file",lambda *a,**k:{"model.weight":torch.ones(2,2)})
    if missing:
        with pytest.raises(ValueError,match="Incomplete Anima Qwen3"):
            loader.load_qwen3_text_encoder(str(source))
    else:
        result,_=loader.load_qwen3_text_encoder(str(source),dtype=torch.float32)
        assert result is module and not result.training and not module.config.use_cache


def test_wrong_hf_directory_refused_before_allocation(tmp_path):
    (tmp_path/"config.json").write_text(json.dumps({"model_type":"qwen3","hidden_size":2048}))
    with pytest.raises(ValueError,match="Qwen3-0.6B"):
        loader.load_qwen3_text_encoder(str(tmp_path))


@pytest.mark.parametrize("missing", [[], ["model.layers.0.self_attn.q_proj.weight"]])
def test_hf_directory_also_refuses_missing_weights(tmp_path,monkeypatch,missing):
    import transformers
    (tmp_path/"config.json").write_text(json.dumps(dict(model_type="qwen3",hidden_size=1024,
        num_hidden_layers=28,vocab_size=151936)))
    module=torch.nn.Linear(2,2)
    module.config=SimpleNamespace(use_cache=True)
    tokenizer=SimpleNamespace(pad_token="pad")
    monkeypatch.setattr(transformers.AutoTokenizer,"from_pretrained",lambda *a,**k:tokenizer)
    seen=[]
    def pretrained(*args,**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(model=module),dict(missing_keys=missing,mismatched_keys=[],error_msgs=[])
    monkeypatch.setattr(transformers.AutoModelForCausalLM,"from_pretrained",pretrained)
    if missing:
        with pytest.raises(ValueError,match="Incomplete Anima Qwen3"):
            loader.load_qwen3_text_encoder(str(tmp_path))
    else:
        result,_=loader.load_qwen3_text_encoder(str(tmp_path),dtype=torch.float32)
        assert result is module and not module.training
    assert seen[0]["output_loading_info"] and seen[0]["local_files_only"]


def test_configured_roots_read_owner_settings_and_deduplicate(tmp_path,monkeypatch):
    import sys
    from config.settings import settings
    from core.models.common import model_root
    (tmp_path/"gallery.db").touch()
    primary=str(tmp_path/"primary");extra=str(tmp_path/"extra")
    monkeypatch.setattr(settings,"root_dir",str(tmp_path))
    monkeypatch.setattr(settings,"models_dir",primary)
    monkeypatch.setenv("SUSHIUI_MODEL_ROOT",primary)
    session=Mock()
    session.__enter__=Mock(return_value=session)
    session.__exit__=Mock(return_value=False)
    session.query.return_value.first.return_value=SimpleNamespace(model_dirs=[primary,extra,extra])
    monkeypatch.setitem(sys.modules,"database",SimpleNamespace(GallerySessionLocal=lambda:session))
    monkeypatch.setitem(sys.modules,"database.models",SimpleNamespace(UserSettings=object()))
    assert model_root.configured_model_roots()==[primary,extra]
    session.__exit__.assert_called_once()


def test_missing_owner_database_is_not_created_by_root_lookup(tmp_path,monkeypatch):
    from config.settings import settings
    from core.models.common import model_root
    monkeypatch.setattr(settings,"root_dir",str(tmp_path))
    monkeypatch.delenv("SUSHIUI_MODEL_ROOT",raising=False)
    assert model_root.configured_model_roots(str(tmp_path/"models"))==[str(tmp_path/"models")]
    assert not (tmp_path/"gallery.db").exists()


def test_malformed_header_does_not_break_auto_discovery(tmp_path):
    data=json.dumps(["not", "a", "header"]).encode()
    (tmp_path/"qwen_3_06b_base.safetensors").write_bytes(struct.pack("<Q",len(data))+data)
    assert discovery._find_first(tmp_path,discovery.QWEN3_TE_PATTERNS) is None


def test_diffusers_qwen_vae_custom_name_remains_discoverable(tmp_path):
    entries={k:{"shape":shape} for k,shape in {
        "encoder.conv_in.weight":[96,3,3,3,3],"decoder.conv_in.weight":[384,16,3,3,3],
        "post_quant_conv.weight":[16,16,1,1,1]}.items()}
    data=json.dumps(entries).encode();path=tmp_path/"custom-vae.safetensors"
    path.write_bytes(struct.pack("<Q",len(data))+data)
    assert discovery._find_first(tmp_path,discovery.QWEN_VAE_PATTERNS)==path
