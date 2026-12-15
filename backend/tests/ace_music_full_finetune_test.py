"""CPU contracts of the ACE Music plan-stage full finetune: overlay checkpoint, loading, resume and stage scope."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ace_music_training_core_test import CharTokenizer
from ace_music_vendor_test import TINY, tiny_config
from core.models.ace_music import loader
from core.models.ace_music.lm_finetune import (BASE_KEY, DIGEST_KEY, SCOPE, SCOPE_KEY, STAGES_KEY, apply_finetune,
                                               overlay_layout, preflight_finetune)
from core.training.adapters import AceMusicFullParameterAdapter

EMBEDDING = "embed_tokens.weight"


def make_release(root: Path) -> Path:
    """A tiny release tree: real LM and loop tensors at the TINY widths, placeholder DiT/decoder/tokenizers."""
    from core.models.ace_music.vendor.lm import LoopedLM
    for sub in ("lm/loop", "dit/tokenizer", "decoder"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model": loader.RELEASE_ID}), encoding="utf-8")
    (root / "lm/config.json").write_text(json.dumps(TINY), encoding="utf-8")
    (root / "lm/loop/config.json").write_text(json.dumps({"injection": "orthoinj", "ortho_eps": 1e-6}),
                                              encoding="utf-8")
    generator = torch.Generator().manual_seed(0)
    lm = LoopedLM(tiny_config(), depth=2)
    state = {f"model.language_model.{name}": (torch.randn(value.shape, generator=generator) * 0.08).to(torch.bfloat16)
             for name, value in lm.state_dict().items() if not name.startswith("loop.")}
    save_file(state, root / "lm/model.safetensors")
    save_file({"projection.weight": (torch.randn(64, 64, generator=generator) * 0.1).to(torch.bfloat16),
               "log_a": torch.randn(64, generator=generator).to(torch.bfloat16),
               "dt_bias": torch.randn(64, generator=generator).to(torch.bfloat16)},
              root / "lm/loop/weights.safetensors")
    for name in ("dit/weights.safetensors", "decoder/weights.safetensors"):
        save_file({"w": torch.zeros(2)}, root / name)
    for name in ("dit/config.json", "decoder/config.json"):
        (root / name).write_text("{}", encoding="utf-8")
    for name in ("lm/tokenizer.json", "lm/tokenizer_config.json", "dit/tokenizer/tokenizer.json",
                 "dit/tokenizer/tokenizer_config.json"):
        (root / name).write_text("{}", encoding="utf-8")
    return root


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "preflight_ace_music", lambda path: None)
    monkeypatch.setattr(loader, "load_lm_tokenizer", lambda root: [0] * 97)
    return make_release(tmp_path / "release")


def _state(lm):
    return {**dict(lm.named_parameters()), **dict(lm.named_buffers())}


def _assert_bitwise(first, second, names=None):
    a, b = _state(first), _state(second)
    assert set(a) == set(b)
    for name in names or a:
        assert a[name].dtype == b[name].dtype and torch.equal(a[name], b[name]), name


def _trainer(components, tmp_path, **config):
    return SimpleNamespace(
        config=config, transformer=components["lm"], gradient_checkpointing=True, optimizer_stochastic_rounding=True,
        learning_rate=1e-4, unet_lr=None, ace_music_base_release=components["root"],
        ace_music_overlaid=tuple(components["overlaid"]), output_dir=tmp_path,
        ace_music_model_identity={**components["model_identity"], "loop_depth": 2})


def _adapter(components, tmp_path, **config):
    adapter = AceMusicFullParameterAdapter(_trainer(components, tmp_path, **config))
    adapter.trainer.adapter = adapter
    adapter.prepare_models_for_training()
    return adapter


def _logits(lm, ids):
    with torch.no_grad():
        return lm.logits(lm(ids)).float()


def test_layout_names_every_tensor_through_the_loader_rename(release):
    from core.models.ace_music.vendor.lm import checkpoint_key
    names, specs = overlay_layout(release)
    lm = loader.load_ace_music_lm(release)["lm"]
    expected = {name for name, _ in lm.named_parameters()} | {"loop.projection", "loop.scale", "loop.decay"}
    assert set(names) == expected
    for module_name, key in names.items():
        if key.startswith("lm."):
            assert checkpoint_key(key[len("lm."):]) == module_name
    assert names["loop.projection"] == "lm_loop.projection.weight"
    assert {names["loop.scale"], names["loop.decay"]} == {"lm_loop.scale", "lm_loop.decay"}
    assert specs["lm_loop.scale"] == ([64], "BF16") and set(specs) == set(names.values())


def test_untouched_overlay_reloads_bitwise_and_holds_only_the_trained_set(release, tmp_path):
    base = loader.load_ace_music_lm(release)
    adapter = _adapter(loader.load_ace_music_lm(release), tmp_path)
    assert EMBEDDING not in adapter.trained and "loop.scale" in adapter.trained
    path = adapter.write_checkpoint(7, 2, tmp_path / "run_step_000007")
    assert path.name == "run_step_000007.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys, metadata = set(handle.keys()), handle.metadata()
    names, _ = overlay_layout(release)
    assert keys == {names[name] for name in adapter.trained}
    assert "lm.model.language_model.embed_tokens.weight" not in keys
    assert {key: metadata[key] for key in ("model_type", "modelspec.architecture", SCOPE_KEY, STAGES_KEY,
                                           "ace_music_loop_depth", "step", "epoch", "ace_music_train_embeddings",
                                           "ace_music_training_protocol")} == {
        "model_type": "ace_music", "modelspec.architecture": "ace_music", SCOPE_KEY: SCOPE, STAGES_KEY: "plan",
        "ace_music_loop_depth": "2", "step": "7", "epoch": "2", "ace_music_train_embeddings": "false",
        "ace_music_training_protocol": "ace-music-plan-v1"}
    assert metadata[BASE_KEY] == str(release.resolve()) and metadata[DIGEST_KEY] == loader.release_digest(release)
    assert metadata["modelspec.license"] == "ACE Music v1 Flash Community License"
    assert all(isinstance(value, str) for value in metadata.values())
    loaded = loader.load_ace_music_lm(path)
    _assert_bitwise(base["lm"], loaded["lm"])
    ids = torch.randint(0, 97, (1, 11))
    assert torch.equal(_logits(base["lm"], ids), _logits(loaded["lm"], ids))
    identity = loaded["model_identity"]
    assert identity["release"] == loader.RELEASE_ID and identity["finetune"] == path.name
    assert (identity["finetune_step"], identity["finetune_scope"], identity["finetune_apply_stages"]) == \
        ("7", SCOPE, "plan")
    assert set(loaded["overlaid"]) == set(adapter.trained)


def test_perturbed_tensors_reload_bitwise(release, tmp_path):
    adapter = _adapter(loader.load_ace_music_lm(release), tmp_path)
    lm = adapter.trainer.transformer
    with torch.no_grad():
        for name in ("loop.scale", "loop.decay", "loop.projection", "layers.9.linear_attn.A_log",
                     "layers.3.self_attn.q_proj.weight", "norm.weight"):
            parameter = lm.get_parameter(name)
            parameter.add_(torch.randn_like(parameter, dtype=torch.float32).to(parameter.dtype) * 0.01)
    path = adapter.write_checkpoint(3, 0, tmp_path / "run_step_000003")
    loaded = loader.load_ace_music_lm(path)["lm"]
    _assert_bitwise(lm, loaded)
    base = loader.load_ace_music_lm(release)["lm"]
    assert not torch.equal(base.loop.scale, loaded.loop.scale)


def test_train_embeddings_adds_the_tied_embedding(release, tmp_path):
    adapter = _adapter(loader.load_ace_music_lm(release), tmp_path, ace_music_train_embeddings=True)
    assert EMBEDDING in adapter.trained
    assert adapter.trainer.transformer.embed_tokens.weight.requires_grad
    path = adapter.write_checkpoint(1, 0, tmp_path / "run_step_000001")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        assert "lm.model.language_model.embed_tokens.weight" in handle.keys()
        assert handle.metadata()["ace_music_train_embeddings"] == "true"


def test_gradients_reach_the_loop_injection_and_not_the_frozen_embedding(release, tmp_path):
    from core.models.ace_music.plan_training import plan_loss
    adapter = _adapter(loader.load_ace_music_lm(release), tmp_path)
    lm = adapter.trainer.transformer
    lm.gradient_checkpointing = True
    ids = torch.randint(0, 97, (1, 15))
    labels = ids.clone()
    labels[:, :8] = -100
    plan_loss(lm, ids, labels).backward()
    for name in ("loop.projection", "loop.scale", "loop.decay", "layers.12.mlp.up_proj.weight"):
        assert lm.get_parameter(name).grad is not None, name
    assert lm.embed_tokens.weight.grad is None
    groups = adapter.arch_param_groups()
    assert len(groups) == 1 and groups[0]["name"] == "unet"
    assert len(groups[0]["params"]) == len(adapter.trained)


def test_loader_refuses_a_missing_or_changed_base_and_foreign_tensors(release, tmp_path):
    path = _adapter(loader.load_ace_music_lm(release), tmp_path).write_checkpoint(2, 0, tmp_path / "run_step_000002")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        tensors, metadata = {key: handle.get_tensor(key) for key in handle.keys()}, handle.metadata()

    def variant(name, tensors=tensors, **changes):
        target = tmp_path / name
        save_file(tensors, target, metadata={**metadata, **changes})
        return target

    missing = variant("missing.safetensors", **{BASE_KEY: str(tmp_path / "nowhere")})
    for load in (loader.load_ace_music_lm, loader.load_ace_music_from_path):
        with pytest.raises(ValueError, match=f"nowhere.*{BASE_KEY}"):
            load(missing)
    with pytest.raises(ValueError, match=f"{BASE_KEY}.*{DIGEST_KEY}"):
        loader.load_ace_music_from_path(variant("digest.safetensors", **{DIGEST_KEY: "0" * 64}))
    unknown = dict(tensors, **{"lm.model.language_model.extra.weight": torch.zeros(2, dtype=torch.bfloat16)})
    with pytest.raises(ValueError, match="tensors the release does not"):
        loader.load_ace_music_lm(variant("unknown.safetensors", unknown))
    key = "lm.model.language_model.norm.weight"
    with pytest.raises(ValueError, match="shape or dtype"):
        loader.load_ace_music_lm(variant("dtype.safetensors", dict(tensors, **{key: tensors[key].float()})))
    with pytest.raises(ValueError, match="shape or dtype"):
        loader.load_ace_music_lm(variant("shape.safetensors", dict(tensors, **{key: tensors[key][:8]})))
    with pytest.raises(ValueError, match="applied as LoRA"):
        loader.load_ace_music_lm(variant("lora.safetensors", **{SCOPE_KEY: ""}))
    (release / "lm/loop/config.json").write_text(json.dumps({"injection": "orthoinj", "ortho_eps": 1e-5}),
                                                 encoding="utf-8")
    with pytest.raises(ValueError, match=DIGEST_KEY):
        loader.load_ace_music_lm(path)


def test_detection_reads_metadata_before_key_heuristics(release, tmp_path):
    from core.model_loader import ModelLoader
    path = _adapter(loader.load_ace_music_lm(release), tmp_path).write_checkpoint(1, 0, tmp_path / "run_step_000001")
    assert ModelLoader.detect_model_type(str(path)) == "ace_music"
    disguised = tmp_path / "disguised.safetensors"
    save_file({"model.diffusion_model.x_embedder.weight": torch.zeros(2)}, disguised,
              metadata={"model_type": "ace_music"})
    assert ModelLoader.detect_model_type(str(disguised)) == "ace_music"
    for arch in ("yue2", "krea2", "sensenova"):
        other = tmp_path / f"{arch}.safetensors"
        save_file({"weight": torch.zeros(2)}, other, metadata={"model_type": arch, "modelspec.architecture": arch})
        assert ModelLoader.detect_model_type(str(other)) != "ace_music"


def _datasets():
    from ace_music_training_contract_test import _item
    return [SimpleNamespace(items=[_item("a.flac"), _item("b.flac", caption="slow piano ballad")])]


def _loop_trainer(adapter, tmp_path, saved):
    trainer = adapter.trainer
    tokenizer = CharTokenizer()
    tokenizer.pad_token_id = 0
    trainer.__dict__.update(
        trains_base_weights=True, tokenizer=tokenizer, device=torch.device("cpu"), training_dtype=torch.float32,
        mixed_precision=False, run_id=None, _metrics_buffer=[], scaler=None, log_prefix="[test]",
        _check_stop_requested=lambda: None, load_training_state=lambda _step: None,
        _fast_forward_lr_schedulers=lambda _step: None, load_optimizer_state=lambda _step: True,
        _reassert_config_lr_on_resume=lambda: None)
    params = [p for group in adapter.arch_param_groups() for p in group["params"]]
    trainer.setup_optimizer = lambda *_args: (
        setattr(trainer, "optimizer", torch.optim.SGD(params, lr=0.05)),
        setattr(trainer, "lr_scheduler", torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda _s: 1.0)))
    trainer.save_checkpoint = lambda step, epoch: saved.append(
        adapter.save_checkpoint(step, epoch, tmp_path / f"run_step_{step:06d}"))
    trainer.save_optimizer_state = lambda step: None
    trainer.save_training_state = lambda step, epoch, batch: None
    return trainer


def test_full_finetune_trains_saves_and_resumes_from_its_overlay(release, tmp_path):
    from core.training.ops.ace_music_ops import train_plan_loop
    saved = []
    adapter = _adapter(loader.load_ace_music_lm(release), tmp_path)
    trainer = _loop_trainer(adapter, tmp_path, saved)
    before = {name: trainer.transformer.get_parameter(name).detach().clone() for name in adapter.trained}
    with pytest.raises(ValueError, match="adamw8bit"):
        train_plan_loop(trainer, datasets=_datasets(), total_steps=2, optimizer_type="adamw")
    assert train_plan_loop(trainer, datasets=_datasets(), total_steps=2, batch_size=2, save_every_n_steps=0,
                           optimizer_type="adamw8bit") is False
    assert [path.name for path in saved] == ["run_step_000002.safetensors"]
    lm = trainer.transformer
    assert any(not torch.equal(lm.get_parameter(name), before[name]) for name in ("loop.scale", "loop.decay"))

    resumed = loader.load_ace_music_lm(saved[0])
    _assert_bitwise(lm, resumed["lm"], [name for name in adapter.trained])
    adapter2 = _adapter(resumed, tmp_path)
    trainer2 = _loop_trainer(adapter2, tmp_path, saved)
    trainer2._loaded_checkpoint_path = str(saved[0])
    assert train_plan_loop(trainer2, datasets=_datasets(), total_steps=3, batch_size=2, save_every_n_steps=0,
                           optimizer_type="adamw8bit", resume_from_checkpoint="latest") is False
    assert saved[-1].name == "run_step_000003.safetensors"

    adapter3 = _adapter(loader.load_ace_music_lm(saved[0]), tmp_path, ace_music_train_embeddings=True)
    trainer3 = _loop_trainer(adapter3, tmp_path, saved)
    trainer3._loaded_checkpoint_path = str(saved[0])
    with pytest.raises(ValueError, match="ace_music_train_embeddings"):
        train_plan_loop(trainer3, datasets=_datasets(), total_steps=3, optimizer_type="adamw8bit",
                        resume_from_checkpoint="latest")


def test_new_run_from_a_finetune_keeps_every_tensor_it_changed(release, tmp_path):
    first = _adapter(loader.load_ace_music_lm(release), tmp_path, ace_music_train_embeddings=True)
    with torch.no_grad():
        first.trainer.transformer.embed_tokens.weight.mul_(2)
    path = first.write_checkpoint(1, 0, tmp_path / "first_step_000001")
    second = _adapter(loader.load_ace_music_lm(path), tmp_path)
    assert EMBEDDING not in second.trained and EMBEDDING in second.written()
    again = second.write_checkpoint(1, 0, tmp_path / "second_step_000001")
    _assert_bitwise(loader.load_ace_music_lm(path)["lm"], loader.load_ace_music_lm(again)["lm"])


def test_checkpoint_as_base_routes_ace_music_through_its_loader(release, tmp_path, monkeypatch):
    from core.training.base_trainer import BaseTrainer
    from core.training.ops import ace_music_ops
    path = _adapter(loader.load_ace_music_lm(release), tmp_path).write_checkpoint(4, 0, tmp_path / "run_step_000004")
    seen = []
    monkeypatch.setattr(ace_music_ops, "load_components", lambda trainer: seen.append(trainer.model_path))
    fake = SimpleNamespace(log_prefix="[test]")
    BaseTrainer._load_checkpoint_as_base(fake, str(path))
    assert seen == [str(path)] and fake.is_ace_music and not fake.is_yue2


def _staged(release, tmp_path, stages="plan"):
    """A base LM with a stage-scoped overlay whose q_proj and loop scale differ from the base."""
    adapter = _adapter(loader.load_ace_music_lm(release), tmp_path)
    lm = adapter.trainer.transformer
    with torch.no_grad():
        lm.layers[3].self_attn.q_proj.weight.add_(0.5)
        lm.loop.scale.add_(0.25)
    path = adapter.write_checkpoint(5, 0, tmp_path / "run_step_000005")
    metadata = preflight_finetune(path)["metadata"]
    if stages != "plan":
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            tensors = {key: handle.get_tensor(key) for key in handle.keys()}
        path = tmp_path / "staged.safetensors"
        save_file(tensors, path, metadata={**metadata, STAGES_KEY: stages})
    runtime = loader.load_ace_music_lm(release)["lm"]
    q, scale = runtime.layers[3].self_attn.q_proj.weight, runtime.loop.scale
    base = (q.detach().clone(), scale.detach().clone())
    trained = (lm.layers[3].self_attn.q_proj.weight.detach().clone(), lm.loop.scale.detach().clone())
    overlay = apply_finetune(runtime, preflight_finetune(path), torch.bfloat16, staged=True)
    return runtime, overlay, (q, runtime.loop, base, trained)


def _which(probe):
    q, loop, base, trained = probe
    if torch.equal(q, trained[0]) and torch.equal(loop.scale, trained[1]):
        return "trained"
    assert torch.equal(q, base[0]) and torch.equal(loop.scale, base[1])
    return "base"


def _components(runtime, overlay):
    module = torch.nn.Linear(1, 1)
    return {"lm": runtime, "lm_tokenizer": None, "lm_overlay": overlay,
            "dit": SimpleNamespace(prompt_encoder=module, lyrics_encoder=module, model=module), "decoder": module,
            "sampler_settings": {}, "model_identity": {"release": loader.RELEASE_ID}}


GEN_PARAMS = dict(prompt="lo-fi", lyrics="", audio_duration=10.0, ace_music_abc=False, ace_music_auto_duration=False,
                  temperature=1.0, top_k=50, top_p=1.0, repetition_penalty=1.0, ace_music_penalty_window=50,
                  ace_music_sampler="midpoint", ace_music_steps=None, ace_music_render_mode="windowed",
                  ace_music_redo=16, ace_music_loop_depth=2, ace_music_decoder_half=False,
                  ace_music_listening_master=True, ace_music_score="", loras=[], ace_music_end_allowance_sec=10.0,
                  ace_music_end_fade_sec=2.0)


def _fake_runner(probe, seen, fail_stage):
    from core.models.ace_music.vendor.stages import StageResult, StageRunner
    plan = "<think>\nbpm: 90\ncaption: c\nduration: 10\n</think>"

    class Runner(StageRunner):
        def __init__(self, lm, tokenizer, *, device):
            self.lm, self.warnings, self.first, self.last, self.graphs = lm, [], 100, 200, False

        def encode(self, text):
            return [1]

        def decode(self, ids):
            return plan

        def sample(self, stage, prefix, ids, **kwargs):
            wrapped = type(self.lm.layers[3].self_attn.q_proj).__name__
            seen.append((stage, _which(probe), wrapped))
            if stage == fail_stage:
                raise RuntimeError(f"failed in {stage}")
            return StageResult([150] if stage == "music" else [0], "stop", 1, 0.0, 0.0)
    return Runner


@pytest.mark.parametrize("keep_hot", [False, True])
@pytest.mark.parametrize("fail_stage", ["plan", "music"])
def test_generation_swaps_the_finetune_for_its_stages_and_restores_on_error(release, tmp_path, monkeypatch,
                                                                            keep_hot, fail_stage):
    from core.models.ace_music import pipeline
    runtime, overlay, probe = _staged(release, tmp_path)
    assert _which(probe) == "base"
    seen = []
    monkeypatch.setattr(pipeline, "StageRunner", _fake_runner(probe, seen, fail_stage))
    with pytest.raises(RuntimeError, match=fail_stage):
        pipeline.generate(_components(runtime, overlay), dict(GEN_PARAMS, keep_models_hot=keep_hot), "cpu", 1,
                          lambda: False, lambda *a: None)
    expected = [("plan", "trained", "Linear")] + ([("music", "base", "Linear")] if fail_stage == "music" else [])
    assert seen == expected
    assert _which(probe) == "base"


def test_generation_composes_with_a_stage_scoped_lora(release, tmp_path, monkeypatch):
    from ace_music_training_contract_test import _trained_file
    from core.models.ace_music import pipeline
    from core.pipeline_backends.ace_music import AceMusicMixin
    lora, count = _trained_file(tmp_path)
    runtime, overlay, probe = _staged(release, tmp_path)
    seen = []
    monkeypatch.setattr(pipeline, "StageRunner", _fake_runner(probe, seen, "music"))
    backend = AceMusicMixin()
    backend.ace_music_components = _components(runtime, overlay)
    backend.device = "cpu"
    backend._ace_music_resolve_lora_path = lambda raw: str(raw) if Path(raw).is_file() else None
    with pytest.raises(RuntimeError, match="music"):
        backend._generate_txt2aud_ace_music(dict(GEN_PARAMS, loras=[{"path": str(lora), "strength": 1.0}]))
    assert seen == [("plan", "trained", "CompositeAdapterLayer"), ("music", "base", "Linear")]
    assert _which(probe) == "base" and type(runtime.layers[3].self_attn.q_proj).__name__ == "Linear"


def test_generation_reports_the_stages_that_ran_with_the_finetune(release, tmp_path, monkeypatch):
    from core.models.ace_music import pipeline
    runtime, overlay, probe = _staged(release, tmp_path)
    states = []

    def fake_generate(components, params, device, seed, cancelled, progress, residency, on_stage):
        for stage in ("plan", "music", None):
            on_stage(stage)
            states.append(_which(probe))
        return SimpleNamespace(effective_config={})

    monkeypatch.setattr(pipeline, "_generate", fake_generate)
    result = pipeline.generate(_components(runtime, overlay), dict(GEN_PARAMS), "cpu", 1, lambda: False,
                               lambda *a: None)
    assert states == ["trained", "base", "base"]
    assert result.effective_config["lm_finetune"] == {"file": "run_step_000005.safetensors", "step": "5",
                                                      "apply_stages": ["plan"], "stages": ["plan"]}


@pytest.mark.parametrize("stages, during", [("plan", "base"), ("plan,music", "trained")])
def test_edits_use_the_finetune_only_when_music_is_listed(release, tmp_path, monkeypatch, stages, during):
    from core.models.ace_music import edit
    runtime, overlay, probe = _staged(release, tmp_path, stages)
    seen = []
    monkeypatch.setattr(edit, "StageRunner", _fake_runner(probe, seen, "music"))
    artifacts = SimpleNamespace(metadata={"effective_config": {
        "sampler": "midpoint", "steps": 8, "forwards_per_window": 8, "shift": 1.0, "render_mode": "windowed",
        "redo": 16, "loop_depth": 2, "decoder_half": False}})
    with pytest.raises(RuntimeError, match="music"):
        edit._continue(_components(runtime, overlay), artifacts, None, keep_frames=2, song=None, prefix_ids=[1],
                       kept_ids=[150, 150], limit=4, sampling={}, seed=1, condition=None, device="cpu",
                       cancelled=lambda: False, progress=lambda *a: None, edit={"mode": "retake"}, min_new=0,
                       end_allowance=10.0, end_fade=2.0, long_crossfade=True)
    assert seen == [("music", during, "Linear")]
    assert _which(probe) == "base"


def test_an_overlay_for_every_stage_is_applied_once_at_load(release, tmp_path):
    from core.models.ace_music.lm_finetune import covers_every_stage
    _, _, probe = _staged(release, tmp_path, "music,plan,abc")
    finetune = preflight_finetune(tmp_path / "staged.safetensors")
    assert covers_every_stage(finetune["stages"]) and not covers_every_stage(("plan", "music"))
    lm = loader.load_ace_music_lm(release)["lm"]
    overlay = apply_finetune(lm, finetune, torch.bfloat16, staged=not covers_every_stage(finetune["stages"]))
    assert overlay.resident
    for stage in ("plan", "abc", "music", None):
        overlay.stage(stage)
        assert torch.equal(lm.layers[3].self_attn.q_proj.weight, probe[3][0])
        assert torch.equal(lm.loop.scale, probe[3][1])
