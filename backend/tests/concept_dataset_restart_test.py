"""Execute the trainer's resume guard without loading a model or dataset."""

import inspect
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.training.base_trainer import BaseTrainer, resolve_concept_resume_seed


class ConceptFixture(SimpleNamespace):
    packed = False

    @property
    def occurrences(self):
        return self.multiplied


@pytest.fixture
def guard():
    source = inspect.getsource(BaseTrainer.train)
    start = source.index("        from core.training.concept_exposure import ConceptExposure")
    end = source.index("        # Timestep distribution: resolve the EFFECTIVE sampler", start)
    return compile(textwrap.dedent(source[start:end]), "<trainer-resume-guard>", "exec")


def context(tmp_path, *, changed=True, policy="existing", concept=True):
    saved_fp = dict(total_item_count=24, image_paths_hash="smoke", dataset_ids=[42, 43, 44])
    current_fp = dict(total_item_count=17683, image_paths_hash="full", dataset_ids=[38, 37, 30])
    state = dict(dataset_fingerprint=saved_fp, batches_per_epoch=24,
                 multi_noise_timesteps=1, epoch=4, batch_idx=24)
    if concept:
        state["concept_batch_plan"] = dict(version=1, config_hash="same", seed=123)
    owner = SimpleNamespace(output_dir=tmp_path, log_prefix="[Test]", config={"seed": -1},
                            _concept_order_seed=456, run_seed_drawn=True,
                            _resume_plan_signature_data=None, _dataset_fingerprint=current_fp if changed else saved_fp,
                            crop_planner=None, optimizer=object(), _concept_multiplier_active=False, is_moss_image=False,
                            _moss_crop_curriculum=None, _moss_concept_resolution=None)
    owner._check_dataset_fingerprint_changed = BaseTrainer._check_dataset_fingerprint_changed.__get__(owner)
    scope = dict(self=owner, _iris_priority_counts=None, _moss_online_concept=False, resume_training_state=state, concept_config=ConceptFixture(
                    fingerprint=lambda: "same", multiplied=False, plan_version=1) if concept else None,
                priority_training=False, resume_dataset_change_policy=policy,
                resume_from_checkpoint="latest", global_step=116, multi_noise_timesteps=1,
                batches_per_epoch=17683 if changed else 24, actual_total_steps=88415,
                start_epoch=4, resume_batch_idx=24, lr_scheduler_type="constant",
                total_steps=None, num_epochs=5, steps_per_epoch=17683,
                resolve_concept_resume_seed=resolve_concept_resume_seed, gradient_accumulation_steps=1,
                progress_callback=None, _concept_preview_provisional=False)
    # Estimates defer to the counting stub each test installs.
    scope["_estimated_concept_counts"] = (lambda seed, start, report_progress=None, known=None:
                                          scope["_preview_concept_counts"](seed, report_progress))
    return scope


@pytest.mark.parametrize("concept", [False, True])
def test_changed_dataset_restarts_epoch_and_keeps_training_progress(guard, tmp_path, concept, capsys):
    scope = context(tmp_path, concept=concept)
    optimizer = scope["self"].optimizer
    exec(guard, scope)
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (0, 0)
    assert scope["resume_training_state"] is None
    assert scope["self"]._resume_structure_changed
    assert scope["global_step"] == 116
    assert scope["actual_total_steps"] == 88415
    assert scope["self"].optimizer is optimizer
    if concept:
        assert scope["self"]._concept_order_seed == 123
        assert "previously seen images" in capsys.readouterr().out


def test_same_dataset_keeps_exact_concept_cursor(guard, tmp_path):
    scope = context(tmp_path, changed=False)
    state = scope["resume_training_state"]
    exec(guard, scope)
    assert scope["resume_training_state"] is state
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (4, 24)
    assert not scope["self"]._resume_structure_changed


def test_explicit_packing_keeps_unprocessed_source_cursor_and_optimizer(guard, tmp_path):
    from core.training.concept_batch_order import ConceptOrderConfig
    scope = context(tmp_path, changed=False)
    c = ConceptOrderConfig.parse({"enabled": True, "tail_packing_mode": "bounded_window",
                                 "tail_packing_resume_policy": "remaining", "batch_multiplier": 3})
    scope.update(concept_config=c, gradient_accumulation_steps=1,
                 update_total_steps_callback=lambda total: None, resume_batch_idx=7)
    saved = scope["resume_training_state"]
    saved.update(batch_idx=7, gradient_accumulation_steps=1)
    saved["concept_batch_plan"].update(version=2, config_hash=c.source_config().fingerprint(), batch_count=24)
    scope["self"]._concept_packing_starts = {}
    scope["self"]._reanchor_lr_schedule_total = lambda total, step: None
    scope["_preview_concept_counts"] = lambda seed, report_progress=None: [22]*5
    scope["self"]._concept_multiplier_active = True
    optimizer = scope["self"].optimizer
    exec(guard, scope)
    assert scope["resume_training_state"] is saved
    assert scope["resume_batch_idx"] == 7 and scope["start_epoch"] == 4
    assert not scope["self"]._resume_structure_changed
    assert scope["self"]._concept_packing_starts == {4: 7}
    assert scope["self"].optimizer is optimizer
    assert scope["actual_total_steps"] == 116 + 22 - 7


@pytest.mark.parametrize("with_state", [True, False])
def test_provisional_preview_is_recounted_once(guard, tmp_path, with_state):
    scope = context(tmp_path, changed=False)
    calls = []
    scope["self"]._concept_multiplier_active = True
    scope["self"]._reanchor_lr_schedule_total = lambda total, step: calls.append(("reanchor", total))
    scope["concept_config"] = ConceptFixture(fingerprint=lambda: "same", multiplied=True, plan_version=1)
    scope.update(_concept_preview_provisional=True, update_total_steps_callback=None,
                 _preview_concept_counts=lambda seed, report_progress=None: calls.append(("count", seed)) or [24] * 5)
    scope["resume_training_state"]["gradient_accumulation_steps"] = 1
    if not with_state:
        scope.update(resume_training_state=None, resume_from_checkpoint=None, global_step=0,
                     start_epoch=0, resume_batch_idx=0)
    exec(guard, scope)
    assert not scope["_concept_preview_provisional"]
    assert [call for call in calls if call[0] == "count"] == [("count", 123 if with_state else 456)]
    # Resumed at the end of epoch 5 of 5: nothing remains after step 116.
    expected = 116 if with_state else 24 * 5
    assert scope["actual_total_steps"] == expected and ("reanchor", expected) in calls


def test_batch_count_only_change_restarts_concept_epoch(guard, tmp_path):
    scope = context(tmp_path, changed=False)
    scope["batches_per_epoch"] = 12
    exec(guard, scope)
    assert scope["resume_training_state"] is None
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (0, 0)


def test_changed_concept_settings_still_refused(guard, tmp_path):
    scope = context(tmp_path)
    scope["resume_training_state"]["concept_batch_plan"]["config_hash"] = "different"
    with pytest.raises(ValueError, match="changing its configuration"):
        exec(guard, scope)


def test_strict_resume_still_refuses_changed_dataset(guard, tmp_path):
    scope = context(tmp_path, policy="strict")
    scope["resume_training_state"].update(resume_order_signature="old", resume_dataset_manifest={})
    scope["self"]._resume_plan_signature = "new"
    scope["self"]._resume_dataset_manifest = {}
    with pytest.raises(ValueError, match="Cannot strictly resume"):
        exec(guard, scope)


def test_remaining_batches_requires_checkpoint_ledger(guard, tmp_path):
    scope = context(tmp_path, policy="rebase_remaining")
    with pytest.raises(ValueError, match="checkpoint has no batch ledger"):
        exec(guard, scope)


def test_existing_mode_cannot_discard_saved_ledger(guard, tmp_path):
    scope = context(tmp_path)
    scope["resume_training_state"]["resume_batch_plan"] = {"version": 1}
    with pytest.raises(ValueError, match="Cannot change resume_dataset_change_policy"):
        exec(guard, scope)


def boundary_context(tmp_path):
    scope = context(tmp_path, changed=False)
    scope.update(num_epochs=10, gradient_accumulation_steps=1,
                 update_total_steps_callback=lambda total: None)
    scope["resume_training_state"].update(gradient_accumulation_steps=1)
    scope["resume_training_state"]["concept_batch_plan"].update(batch_count=24)
    scope["concept_config"].fingerprint = lambda: "new"
    scope["concept_config"].plan_version = 2
    scope["concept_config"].multiplied = True
    scope["_preview_concept_counts"] = lambda seed, report_progress=None: [90 + epoch for epoch in range(10)]
    scope["self"]._reanchor_lr_schedule_total = lambda total, step: None
    return scope


def test_completed_epoch_switches_plan_without_restarting_completed_epochs(guard, tmp_path):
    scope = boundary_context(tmp_path)
    optimizer = scope["self"].optimizer
    exec(guard, scope)
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (5, 0)
    assert scope["global_step"] == 116
    assert scope["self"].optimizer is optimizer
    assert scope["resume_training_state"] is None
    assert scope["actual_total_steps"] == 116 + sum(range(95, 100))
    assert scope["self"]._concept_order_seed == 123


@pytest.mark.parametrize("change", ["cursor", "gas", "mnt", "crop", "strict", "unknown_version"])
def test_plan_switch_requires_a_verified_clean_epoch_boundary(guard, tmp_path, change):
    scope = boundary_context(tmp_path)
    if change == "cursor":
        scope["resume_training_state"]["batch_idx"] -= 1
    elif change == "gas":
        scope["gradient_accumulation_steps"] = 2
    elif change == "mnt":
        scope["multi_noise_timesteps"] = 2
    elif change == "crop":
        scope["self"].crop_planner = object()
    elif change == "strict":
        scope["resume_dataset_change_policy"] = "strict"
    else:
        scope["resume_training_state"]["concept_batch_plan"]["version"] = 99
    with pytest.raises(ValueError, match="unsupported plan version"):
        exec(guard, scope)


def test_resume_after_switch_counts_only_remaining_random_epochs(guard, tmp_path):
    scope = boundary_context(tmp_path)
    state = scope["resume_training_state"]
    state.update(epoch=5, batch_idx=7, batches_per_epoch=95)
    scope.update(start_epoch=5, resume_batch_idx=7)
    state["concept_batch_plan"].update(version=2, config_hash="new", batch_count=95)
    exec(guard, scope)
    assert scope["resume_training_state"] is state
    assert scope["actual_total_steps"] == 116 + sum(range(95, 100)) - 7


def test_completed_epoch_dataset_and_concept_change_follow_existing_policy(guard, tmp_path):
    scope = boundary_context(tmp_path)
    scope["self"]._dataset_fingerprint = {"image_paths_hash": "changed"}
    optimizer = scope["self"].optimizer
    exec(guard, scope)
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (0, 0)
    assert scope["global_step"] == 116
    assert scope["self"].optimizer is optimizer
    assert scope["self"]._resume_structure_changed
    assert scope["resume_training_state"] is None
    assert scope["actual_total_steps"] == 116 + sum(range(90, 100))


@pytest.mark.parametrize("dataset_changed", [False, True])
def test_boundary_restores_saved_random_state_before_later_local_import(tmp_path, dataset_changed):
    import random
    scope = boundary_context(tmp_path)
    if dataset_changed:
        scope["self"]._dataset_fingerprint = {"image_paths_hash": "changed"}
    saved = random.Random(123).getstate()
    scope["resume_training_state"]["random_state"] = saved
    source = inspect.getsource(BaseTrainer.train)
    start = source.index("        from core.training.concept_exposure import ConceptExposure")
    end = source.index("        # Timestep distribution: resolve the EFFECTIVE sampler", start)
    body = textwrap.indent(textwrap.dedent(source[start:end]), "    ")
    # Preserve train()'s local binding: an exec-only guard misses UnboundLocalError.
    wrapper = f"def restore({', '.join(scope)}):\n{body}\n    import random\n    return locals()\n"
    namespace = {}
    exec(compile(wrapper, "<resume-function-scope>", "exec"), namespace)
    previous = random.getstate()
    try:
        result = namespace["restore"](**scope)
        assert result["resume_training_state"] is None
        assert result["start_epoch"] == (0 if dataset_changed else 5)
        assert result["global_step"] == 116
        assert random.getstate() == saved
    finally:
        random.setstate(previous)


def changed_recipe_context(tmp_path):
    scope = boundary_context(tmp_path)
    scope["resume_training_state"]["batch_idx"] = 12
    scope["resume_batch_idx"] = 12
    scope["self"]._dataset_fingerprint = {"image_paths_hash": "added-items"}
    scope["resume_training_state"]["concept_exposure"] = {
        "mode": "concept", "counts": {"hero": 73}, "last_step": {"hero": 115}}
    scope["concept_config"].exposure_priority = "least_mean"
    scope["concept_config"].category = "character"
    return scope


def test_dataset_addition_can_activate_concepts_at_clean_update_seam(guard, tmp_path):
    scope = changed_recipe_context(tmp_path)
    optimizer = scope["self"].optimizer
    exec(guard, scope)
    assert scope["resume_training_state"] is None
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (0, 0)
    assert scope["global_step"] == 116 and scope["self"].optimizer is optimizer
    assert scope["self"]._resume_structure_changed
    tracker = scope["self"]._concept_exposure
    assert tracker.counts["hero"] == 73 and tracker.item_history_start_step == 116
    assert scope["self"]._concept_order_seed == 123


def test_dataset_change_can_enable_epoch_boundary_packing_in_the_new_epoch(guard, tmp_path):
    scope = changed_recipe_context(tmp_path)
    scope["concept_config"].packed = True
    scope["concept_config"].tail_packing_resume_policy = "epoch_boundary"
    scope["self"]._concept_packing_starts = {}
    exec(guard, scope)
    assert scope["resume_training_state"] is None
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (0, 0)
    assert scope["self"]._concept_packing_starts[4] == 0


def test_dataset_change_restarts_a_packed_epoch_that_owns_no_cursor(guard, tmp_path):
    scope = changed_recipe_context(tmp_path)
    scope["resume_training_state"]["concept_batch_plan"].update(version=3, tail_packing={"start_batch": 0})
    scope["concept_config"].packed = True
    scope["concept_config"].tail_packing_resume_policy = "epoch_boundary"
    scope["self"]._concept_packing_starts = {}
    exec(guard, scope)
    assert scope["resume_training_state"] is None
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (0, 0)


@pytest.mark.parametrize("damage", ["unchanged", "strict", "gas", "mnt", "gradients", "ledger",
                                    "online", "runtime", "packed", "unknown", "missing_fp", "bad_cursor"])
def test_changed_dataset_recipe_never_bypasses_continuation_ownership(guard, tmp_path, damage):
    scope = changed_recipe_context(tmp_path)
    if damage == "unchanged":
        scope["self"]._dataset_fingerprint = scope["resume_training_state"]["dataset_fingerprint"]
    elif damage == "strict":scope["resume_dataset_change_policy"] = "strict"
    elif damage == "gas":scope["gradient_accumulation_steps"] = 2
    elif damage == "mnt":scope["multi_noise_timesteps"] = 2
    elif damage == "gradients":scope["resume_training_state"]["occurrence_gradients"] = {"pending": True}
    elif damage == "ledger":scope["resume_training_state"]["resume_batch_plan"] = {"version": 1}
    elif damage == "online":scope["_moss_online_concept"] = True
    elif damage == "runtime":scope["self"]._pending_training_runtime = {"pending": True}
    elif damage == "packed":scope["resume_training_state"]["concept_batch_plan"].update(
        version=3, tail_packing={"start_batch": 7})
    elif damage == "unknown":scope["resume_training_state"]["concept_batch_plan"]["version"] = 99
    elif damage == "missing_fp":scope["resume_training_state"].pop("dataset_fingerprint")
    else:scope["resume_training_state"]["batch_idx"] = 25
    with pytest.raises(ValueError):exec(guard, scope)
