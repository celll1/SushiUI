"""CPU contracts of ACE Music plan-stage LoRA training, its generation stage scope and its data path."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from ace_music_training_core_test import CharTokenizer, _tiny_lm
from core.adapters import CompositeAdapterLayer
from core.extensions.lora_manager import classify_lora_keys
from core.training.adapters import AceMusicLoRAAdapter


def _trainer(lm, **extra):
    return SimpleNamespace(transformer=lm, learning_rate=1e-4, unet_lr=None, arch=None, adapter_algorithm="lora",
                           weight_decompose=False, adapter_config={},
                           ace_music_model_identity={"release_digest": "abc123", "loop_depth": 2,
                                                     "upstream_revision": "6a0c54cd3d9c"}, **extra)


def _trained_file(tmp_path, scope=None):
    lm = _tiny_lm()
    adapter = AceMusicLoRAAdapter(_trainer(lm), 4, 4, scope=scope)
    layers = {}
    count = adapter.apply_lora_to_unet(layers)
    with torch.no_grad():
        for layer in layers.values():
            for parameter in layer.parameters():
                if parameter.requires_grad:
                    parameter.uniform_(-0.1, 0.1)
    path = tmp_path / "plan.safetensors"
    adapter.save_checkpoint(layers, 3, 1, path)
    return path, count


def test_registry_and_flag_resolution():
    from core.training.arch import ARCH_REGISTRY, resolve_arch_name
    assert "ace_music" in ARCH_REGISTRY
    assert resolve_arch_name(SimpleNamespace(is_ace_music=True)) == "ace_music"


def test_adapter_targets_metadata_and_listing(tmp_path):
    path, count = _trained_file(tmp_path)
    assert count == 18 * 5 + 6 * 4
    _, with_mlp = _trained_file(tmp_path, scope={"attention": True, "mlp": True})
    assert with_mlp == count + 24 * 3
    path, _ = _trained_file(tmp_path)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata, keys = handle.metadata(), list(handle.keys())
    assert {key: metadata[key] for key in ("model_type", "modelspec.architecture", "ace_music_training_objective",
                                           "ace_music_apply_stages", "ace_music_loop_depth",
                                           "ace_music_base_release_digest", "lora_targets", "lora_rank",
                                           "lora_alpha")} == {
        "model_type": "ace_music", "modelspec.architecture": "ace_music", "ace_music_training_objective": "plan",
        "ace_music_apply_stages": "plan", "ace_music_loop_depth": "2", "ace_music_base_release_digest": "abc123",
        "lora_targets": "attention", "lora_rank": "4", "lora_alpha": "4"}
    assert all(key.startswith("lora_lm_layers_") for key in keys)
    listed = classify_lora_keys(keys, metadata)
    assert listed["arch"] == "ace_music" and listed["blocks"][0] == "L00"


def test_generation_applies_a_plan_adapter_during_the_plan_stage_only(tmp_path):
    from core.pipeline_backends.ace_music import AceMusicMixin
    path, count = _trained_file(tmp_path)
    runtime = _tiny_lm()
    ids = torch.randint(0, 97, (1, 12))
    with torch.no_grad():
        base = runtime.logits(runtime(ids))
    backend = AceMusicMixin()
    backend.ace_music_components = {"lm": runtime}
    backend._ace_music_resolve_lora_path = lambda raw: str(raw) if Path(raw).is_file() else None
    files = backend._prepare_ace_music_loras([{"path": str(path), "strength": 1.0}], 2)
    assert backend._set_ace_music_adapter_stage(files, "plan") == count
    assert isinstance(runtime.layers[3].self_attn.q_proj, CompositeAdapterLayer)
    with torch.no_grad():
        assert not torch.equal(runtime.logits(runtime(ids)), base)
    for stage in ("abc", "music", None):
        assert backend._set_ace_music_adapter_stage(files, stage) == 0
        assert not isinstance(runtime.layers[3].self_attn.q_proj, CompositeAdapterLayer)
    with torch.no_grad():
        torch.testing.assert_close(runtime.logits(runtime(ids)), base, rtol=0, atol=0)


def test_stage_runner_reports_each_sampled_stage():
    from core.models.ace_music.vendor import protocol as p
    from core.models.ace_music.vendor.stages import StageResult, StageRunner
    runner = StageRunner.__new__(StageRunner)
    runner.warnings, runner.first, runner.last = [], 100, 200
    plan = "<think>\nbpm: 90\ncaption: c\nduration: 30\n</think>"
    seen = []

    def sample(stage, prefix, ids, **kwargs):
        seen.append(("sample", stage))
        return StageResult([150] if stage == "music" else [0], "stop", 1, 0.0, 0.0)

    runner.sample = sample
    runner.encode = lambda text: [1]
    runner.decode = lambda ids: plan
    options = dict(caption="c", lyrics="", abc=False, seed=1, duration=30.0, max_duration=None, bpm=None,
                   keyscale=None, timesignature=None, sampling=p.validate_sampling({}))
    runner.run(options, on_stage=lambda stage: seen.append(("stage", stage)))
    assert seen == [("stage", "plan"), ("sample", "plan"), ("stage", "music"), ("sample", "music")]


def _item(path, caption="lo-fi beat", **captions):
    return {"image_path": str(path), "audio_path": str(path), "caption": caption, "lyrics": "",
            "duration": 31.4, "_captions_by_type": {k: {"content": v} for k, v in captions.items()}}


def test_plan_items_read_caption_types_and_report_dropped_fields_once(capsys):
    from core.training.ops.ace_music_ops import prepare_plan_items
    trainer = SimpleNamespace(config={"ace_music_plan_caption_type": "detailed"}, tokenizer=CharTokenizer(),
                              log_prefix="[test]", _check_stop_requested=lambda: None)
    datasets = [SimpleNamespace(items=[_item("a.webm", bpm="96", keyscale="C major", language="xx",
                                             detailed="a detailed plan caption"),
                                       _item("b.webm", bpm="fast")])]
    examples = prepare_plan_items(trainer, datasets)
    assert examples[0]["fields"] == {"caption": "a detailed plan caption", "duration": 31, "bpm": 96,
                                     "keyscale": "C major"}
    assert examples[1]["fields"] == {"caption": "lo-fi beat", "duration": 31}
    out = capsys.readouterr().out
    assert out.count("left out") == 1 and "bpm on 1 item(s), language on 1 item(s)" in out
    long_plan = [SimpleNamespace(items=[_item("long.webm", detailed="x" * 5000)])]
    with pytest.raises(ValueError, match="long.webm.*at most 1024"):
        prepare_plan_items(trainer, long_plan)


def test_caption_augmentation_reaches_the_request_only_and_is_redone_each_epoch(monkeypatch):
    from core.models.ace_music.plan_training import build_plan_example
    from core.training import training_config
    from core.training.ops.ace_music_ops import _refresh_examples, _use_abc, prepare_plan_items
    from core.training.train_runner import _preflight_caption_dropout_contract
    trainer = SimpleNamespace(config={}, tokenizer=CharTokenizer(), log_prefix="[test]", run_id=None,
                              _check_stop_requested=lambda: None)
    config = {"normalize_tags": True, "shuffle_tokens": True, "tag_dropout_rate": 0.5}

    def item(name, caption):
        return {**_item(name, caption), "raw_caption": "piano_solo, lo_fi", "is_tags_format": True,
                "tag_data": None, "_caption_processing_config": config}

    class Reloading(SimpleNamespace):
        def reload_for_epoch(self, epoch_num, run_id):
            return None if epoch_num == 0 else [item("a.flac", "piano solo")]

    dataset = Reloading(items=[item("a.flac", "lo fi")])
    first = prepare_plan_items(trainer, [dataset])[0]
    assert first["fields"]["caption"] == "piano solo, lo fi"
    expected = build_plan_example(trainer.tokenizer, caption="lo fi", lyrics="", plan_caption="piano solo, lo fi",
                                  duration_seconds=31.4, meta={}, use_abc=_use_abc(dataset.items[0], 0))
    assert first["input_ids"] == expected["input_ids"]
    assert prepare_plan_items(trainer, [SimpleNamespace(items=[item("a.flac", "")])])[0]["input_ids"] == \
        build_plan_example(trainer.tokenizer, caption="piano solo, lo fi", lyrics="", plan_caption=None,
                           duration_seconds=31.4, meta={}, use_abc=_use_abc(dataset.items[0], 0))["input_ids"]
    refresh = _refresh_examples(trainer, [dataset], built_for=0)
    assert refresh(0) is None
    second = refresh(1)[0]
    assert second["fields"] == first["fields"] and second["input_ids"] != first["input_ids"]
    assert {_use_abc(item("song_%d.flac" % n, "x"), 0) for n in range(16)} == {False, True}

    monkeypatch.setattr(training_config, "_detect_arch", lambda _path: "ace_music")
    db = SimpleNamespace(query=lambda _model: SimpleNamespace(filter=lambda *_a: SimpleNamespace(
        first=lambda: SimpleNamespace(name="songs", path="/songs", caption_processing={"caption_dropout_rate": 0.1}))))
    with pytest.raises(ValueError, match="ACE Music plan training needs a caption.*caption_dropout_rate=0"):
        _preflight_caption_dropout_contract("release", [{"dataset_id": 1}], db)


def test_plan_loop_trains_and_saves_through_the_shared_token_loop(tmp_path):
    from core.models.ace_music.vendor.lm import LoopInjection
    from core.training.ops.ace_music_ops import train_plan_loop
    lm = _tiny_lm()
    lm.loop = LoopInjection.from_weights({"projection.weight": torch.randn(64, 64) * 0.1, "log_a": torch.randn(64),
                                          "dt_bias": torch.randn(64)}, width=64, dtype=torch.float32, context=1024)
    adapter = AceMusicLoRAAdapter(_trainer(lm), 2, 2)
    layers = {}
    adapter.apply_lora_to_unet(layers)
    tokenizer = CharTokenizer()
    tokenizer.pad_token_id = 0
    saved = []
    trainer = SimpleNamespace(
        config={}, tokenizer=tokenizer, transformer=lm, device=torch.device("cpu"), training_dtype=torch.float32,
        mixed_precision=False, run_id=None, _metrics_buffer=[], output_dir=tmp_path, scaler=None,
        log_prefix="[test]", _check_stop_requested=lambda: None)
    params = [p for layer in layers.values() for p in layer.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]
    trainer.setup_optimizer = lambda *_args: (
        setattr(trainer, "optimizer", torch.optim.SGD(params, lr=0.1)),
        setattr(trainer, "lr_scheduler", torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda _s: 1.0)))
    trainer.save_checkpoint = lambda step, epoch: saved.append(("weights", step))
    trainer.save_optimizer_state = lambda step: saved.append(("optimizer", step))
    trainer.save_training_state = lambda step, epoch, batch: saved.append(("state", step))
    datasets = [SimpleNamespace(items=[_item("a.flac"), _item("b.flac", caption="slow piano ballad")])]
    from core.training.train_runner import make_training_progress_callback
    published = []
    progress = make_training_progress_callback(SimpleNamespace(publish=lambda *args: published.append(args)), trainer)
    assert train_plan_loop(trainer, datasets=datasets, total_steps=2, batch_size=2, save_every_n_steps=0,
                           progress_callback=progress) is False
    assert [row[:3] for row in published] == [("training", 1, 2), ("training", 2, 2)]
    assert saved == [("weights", 2), ("optimizer", 2), ("state", 2)]
    assert any(not torch.equal(a, b) for a, b in zip(params, before))


def test_contract_refuses_what_the_plan_loop_cannot_honor(monkeypatch, tmp_path):
    from core.model_loader import ModelLoader
    from core.training.train_runner import _apply_ace_music_training_contract, _architecture_caption_types
    monkeypatch.setattr(ModelLoader, "detect_model_type", staticmethod(lambda _path: "ace_music"))
    (tmp_path / "config.json").write_text('{"model": "ace-music-v1-flash"}', encoding="utf-8")
    release = str(tmp_path)
    accepted = {"ace_music_lora_scope": "attention,mlp", "ace_music_plan_caption_type": " detailed "}
    assert _apply_ace_music_training_contract(release, "lora", accepted)
    assert accepted["ace_music_plan_caption_type"] == "detailed"
    assert _architecture_caption_types(release, accepted) == ["bpm", "keyscale", "timesignature", "language",
                                                                 "detailed"]
    for method in ("relora", "controlnet"):
        with pytest.raises(ValueError, match="LoRA or full fine-tuning"):
            _apply_ace_music_training_contract(release, method, {})
    for method in ("lora", "full_finetune"):
        for key, value in (("blocks_to_swap", 4), ("use_ema", True), ("repa_enable", True),
                           ("guidance_loss_weight", 0.5), ("attention_backend", "flash"),
                           ("train_text_encoder", True), ("ace_music_training_objective", "music"),
                           ("ace_music_lora_scope", "mlp"), ("multi_noise_timesteps", 2), ("tread_enable", True)):
            with pytest.raises(ValueError):
                _apply_ace_music_training_contract(release, method, {key: value})
    with pytest.raises(ValueError, match="full_finetune only"):
        _apply_ace_music_training_contract(release, "lora", {"ace_music_train_embeddings": True})
    assert _apply_ace_music_training_contract(str(tmp_path / "run_step_000001.safetensors"), "lora", {})


def test_full_finetune_contract_forces_rounding_and_refuses_unsafe_settings(monkeypatch):
    from api.arch_capabilities import TRAINING_UNSUPPORTED
    from api.param_defaults import full_finetune_forces_stochastic_rounding
    from core.model_loader import ModelLoader
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.train_runner import _apply_ace_music_training_contract
    monkeypatch.setattr(ModelLoader, "detect_model_type", staticmethod(lambda _path: "ace_music"))
    accepted = {"optimizer": "adamw8bit_ringbuffer", "optimizer_stochastic_rounding": None,
                "ace_music_train_embeddings": True}
    assert _apply_ace_music_training_contract("release", "full_finetune", accepted)
    assert accepted["optimizer_stochastic_rounding"] is True and accepted["gradient_checkpointing"] is True
    assert full_finetune_forces_stochastic_rounding("ace_music")
    for key, value, message in (("gradient_checkpointing", False, "gradient_checkpointing"),
                                ("optimizer", "adamw", "adamw8bit"),
                                ("optimizer_stochastic_rounding", False, "stochastic_rounding")):
        with pytest.raises(ValueError, match=message):
            _apply_ace_music_training_contract("release", "full_finetune", {key: value})
    assert "full_finetune" not in TRAINING_UNSUPPORTED["ace_music"] and "relora" in TRAINING_UNSUPPORTED["ace_music"]
    assert FullParameterTrainer._refuse_unsupported_full_finetune("release") == "ace_music"


def test_training_api_and_openapi_share_defaults():
    import yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest
    request = TrainingRunCreateRequest(training_method="lora", base_model_path="x")
    spec = yaml.safe_load((Path(__file__).parents[2] / "openapi.yaml").read_text(encoding="utf-8"))
    props = spec["components"]["schemas"]["TrainingRunCreateRequest"]["properties"]
    for key in ("ace_music_training_objective", "ace_music_lora_scope", "ace_music_plan_caption_type",
                "ace_music_train_embeddings"):
        assert getattr(request, key) == TRAINING_DEFAULTS[key] == props[key]["default"]
        assert "example" in props[key]
    from core.training.training_config import _build_train_section
    full = TrainingRunCreateRequest(training_method="full_finetune", base_model_path="x",
                                    ace_music_train_embeddings=True)
    section = _build_train_section(full.model_dump(), total_steps=1, epochs=None, train_unet=True,
                                   train_text_encoder=False, arch="ace_music")
    assert section["ace_music_train_embeddings"] is True


def test_edits_refuse_loras():
    from api.error_handlers import ValidationError
    from core.pipeline_backends.ace_music import AceMusicMixin
    backend = AceMusicMixin()
    backend.ace_music_components = {"lm": object()}
    with pytest.raises(ValidationError, match="do not apply LoRA"):
        backend._ace_music_edit({"loras": [{"path": "x"}]}, "song.flac", None, None)

