"""Public recipe preservation and real tiny shared-trainer continuation on CPU."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import shutil

import pytest

from core.training.concept_batch_order import ConceptOrderConfig, build_concept_batch_plan
from core.training.concept_exposure import ConceptExposure
from core.training.concept_priority import prioritize_plan


@pytest.mark.parametrize("method", ["lora", "full", "relora", "controlnet"])
def test_real_shared_training_restores_epoch_decision_and_item_history(tmp_path, monkeypatch, method):
    import moss_image_concept_training_test as fixture
    original = fixture.concept
    monkeypatch.setattr(fixture, "concept", lambda randomized=False: {
        **original(randomized), "exposure_priority": "least_mean"})
    fixture.test_real_concept_exposures_and_resume(tmp_path, monkeypatch, method, "cpu_prefetch", True)
    state = json.loads((tmp_path/"resumed/run/run_step_000008_state.json").read_text(encoding="utf-8"))
    assert state["concept_batch_plan"]["exposure_priority"]["mode"] == "least_mean"
    assert state["concept_exposure"]["item_history"]["start_step"] == 0
    assert sum(state["concept_exposure"]["item_history"]["counts"].values()) > 0


@pytest.mark.parametrize("plain", [False, True])
def test_moss_online_journal_owns_priority_before_serializing_execution_order(tmp_path, plain):
    from moss_image_online_concept_test import unit
    from core.models.moss_image import online_concept, online_crop
    trainer, items, datasets, config, _ = unit(tmp_path, plain=plain)
    config = replace(config, exposure_priority="least_total")
    trainer.config["concept_batch_order"]["exposure_priority"] = "least_total"
    tracker = ConceptExposure(tmp_path, "concept", track_items=True)
    tracker.counts.update(cat=100, dog=1)
    trainer._concept_exposure = tracker
    base = build_concept_batch_plan(items, 1, config, 0, 17)
    first = online_concept.prepare(trainer, items, base, datasets, 0, 1, config)
    assert first.exposure_priority is not None
    restored, _, _, _, _ = unit(tmp_path, plain=plain, name="copy")
    restored.config["concept_batch_order"]["exposure_priority"] = "least_total"
    restored._concept_exposure = ConceptExposure(tmp_path, "concept", tracker.state())
    restored._concept_exposure.counts.update(cat=0, dog=10000)
    shutil.copytree(online_crop.root(trainer), online_crop.root(restored), dirs_exist_ok=True)
    restored._moss_online_resume_ref = deepcopy(trainer._moss_online_ref)
    restored._loaded_checkpoint_path = "step_000002.safetensors"
    second = online_concept.prepare(restored, items, base, datasets, 0, 1, config)
    assert restored._danbooru_collector.calls == 0
    assert online_concept.rows(first) == online_concept.rows(second)
    assert first.state(config, 17, "fixed") == second.state(config, 17, "fixed")
    restored._moss_online_resume_step = 2
    state = dict(moss_online_plan=restored._moss_online_resume_ref, global_step=2, epoch=0,
                 concept_batch_plan=restored._moss_online_resume_ref["concept"]["state"], batches_per_epoch=len(first.batches))
    assert online_concept.resume_batch_count(restored, state) == len(first.batches)
    with pytest.raises(ValueError, match="execution batch count"):
        online_concept.resume_batch_count(restored, dict(state, batches_per_epoch=len(first.batches) + 1))


@pytest.mark.parametrize("method", ["lora", "full_finetune", "relora", "controlnet"])
def test_public_create_edit_and_yaml_preserve_enhanced_recipe(tmp_path, monkeypatch, method):
    from api.param_defaults import TRAINING_DEFAULTS
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    settings = {**deepcopy(TRAINING_DEFAULTS["concept_batch_order"]),
        "enabled": True, "exposure_priority": "least_mean", "match_natural_language": True,
        "caption_match_mode": "script_aware", "caption_auto_discover": True,
        "caption_aliases": {"calista_vorn": ["砂庭ルノ", "Vorn Calista"]}}
    _, config = test_public_http_create_edit_and_yaml_preflight(tmp_path, monkeypatch, method,
        return_config=True, extra_training_options=dict(concept_batch_order=settings, text_encoding_mode="cpu_prefetch"))
    assert config["concept_batch_order"] == settings


def test_public_api_rejects_unsupported_migration_before_model_discovery(monkeypatch):
    from api.routes import TrainingRunCreateRequest
    from core.model_loader import ModelLoader
    monkeypatch.setattr(ModelLoader, "detect_model_type", lambda _: (_ for _ in ()).throw(AssertionError("No model load")))
    with pytest.raises(ValueError, match="rebase_remaining"):
        TrainingRunCreateRequest(base_model_path="offline", training_method="lora",
            concept_batch_order=dict(enabled=True, exposure_priority="least_mean"),
            resume_dataset_change_policy="rebase_remaining")


def test_cache_stores_history_independent_plan_and_replays_saved_decision(tmp_path):
    from concept_plan_cache_test import fixture, owner, signature
    from core.training.concept_plan_cache import cached_epoch_plan
    config = ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1, exposure_priority="least_total"))
    tracker = ConceptExposure(tmp_path, "concept", track_items=True)
    calls = []
    def build(*args, **kwargs):
        calls.append(1)
        return build_concept_batch_plan(*args, **kwargs)
    raw = cached_epoch_plan(owner(tmp_path), fixture(), 2, config, 0, 185, build=build)
    first = prioritize_plan(raw, tracker, config, 0)
    tracker.counts.update({f"hero {index}": index * 100 for index in range(6)})
    warm = cached_epoch_plan(owner(tmp_path), fixture(), 2, config, 0, 185, build=build)
    restored = prioritize_plan(warm, tracker, config, 0, saved=first.exposure_priority)
    assert calls == [1]
    assert raw.exposure_priority is None and warm.exposure_priority is None
    assert signature(first, config, 185) == signature(restored, config, 185)


def test_openapi_nested_defaults_match_runtime_and_reject_unknown_fields():
    import yaml
    from api.routes import ConceptBatchOrderRequest
    from api.param_defaults import TRAINING_DEFAULTS
    schema = yaml.safe_load((Path(__file__).parents[2]/"openapi.yaml").read_text(encoding="utf-8"))
    properties = schema["components"]["schemas"]["ConceptBatchOrderRequest"]["properties"]
    defaults = TRAINING_DEFAULTS["concept_batch_order"]
    for key in ("exposure_priority", "caption_match_mode", "caption_auto_discover"):
        assert properties[key]["default"] == defaults[key] == ConceptBatchOrderRequest().model_dump()[key]
    with pytest.raises(ValueError):
        ConceptBatchOrderRequest(exposure_priority="semantic")


@pytest.mark.parametrize("method", ["lora", "full_finetune"])
def test_real_native_rgb_iris_priority_continuation(tmp_path, monkeypatch, method):
    from iris_3b_concept_order_test import test_real_iris_concept_multiplier_resume_matches_continuous
    test_real_iris_concept_multiplier_resume_matches_continuous(tmp_path, monkeypatch, method,
        "cpu_prefetch", True, "strict", 3, concept_options=dict(exposure_priority="least_mean"))


@pytest.mark.parametrize("mode", ["none", "random"])
def test_real_moss_resolution_priority_continuation(tmp_path, monkeypatch, mode):
    import moss_image_concept_resolution_test as fixture
    original = fixture.concept
    monkeypatch.setattr(fixture, "concept", lambda randomized=False: {
        **original(randomized), "exposure_priority": "least_mean"})
    fixture.test_actual_non_crop_concept_resolution_and_pending_resume(tmp_path, monkeypatch,
        "lora", mode, "native", 2, 17)


@pytest.mark.parametrize("curriculum", [False, True])
def test_real_moss_online_priority_and_pending_gradients(tmp_path, monkeypatch, curriculum):
    import moss_image_online_concept_test as fixture
    original = fixture.concept
    monkeypatch.setattr(fixture, "concept", lambda randomized=False: {
        **original(randomized), "exposure_priority": "least_total"})
    fixture.test_actual_online_concept_pending_resume(tmp_path, monkeypatch, "lora", curriculum)
