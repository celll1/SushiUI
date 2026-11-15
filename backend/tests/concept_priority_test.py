"""History-driven ordering preserves batch populations and checkpoint suffixes."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
import json
import random
from types import SimpleNamespace

import pytest

from core.training.concept_batch_order import ConceptOrderConfig, build_concept_batch_plan
from core.training.concept_exposure import ConceptExposure
from core.training.concept_priority import history_item_key, prioritize_plan
from core.training.concept_support import validate_concept_order


def config(**extra):
    return ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1,
                                        exposure_priority="least_total", **extra))


def items():
    ds = SimpleNamespace(unique_id="synthetic", caption_config={})
    pairs = []
    for name in ("alice", "bob", "carol", None):
        for index in range(7):
            pairs.append((dict(image_path=f"{name}/{index}.png", width=512 if index % 2 else 768, height=512,
                raw_caption=name or "landscape", is_tags_format=True,
                tag_data=[dict(tag=name or "landscape", category="Character" if name else "General")]), ds))
    return pairs


def population(plan):
    return Counter((history_item_key(item, ds), json.dumps(item.get("_sample_occurrence"), sort_keys=True),
                    json.dumps(item.get("_concept_tail_provenance"), sort_keys=True))
                   for batch in plan.batches for item, ds in batch)


def source_order(plan):
    rows = defaultdict(list)
    for batch in plan.batches:
        for item, ds in batch:
            rows[history_item_key(item, ds)].append((item.get("_sample_occurrence"), item.get("_concept_tail_provenance")))
    return dict(rows)


def test_lower_cumulative_concepts_and_less_observed_images_come_first(tmp_path):
    cfg = config()
    plan = build_concept_batch_plan(items(), 1, cfg, 0, 185)
    tracker = ConceptExposure(tmp_path, "concept", track_items=True)
    tracker.counts.update(alice=1000, bob=100, carol=0)
    original = random.getstate()
    ordered = prioritize_plan(plan, tracker, cfg, 0)
    assert random.getstate() == original
    labels = [label for label in ordered.labels if label is not None]
    assert labels == ["carol"] * 7 + ["bob"] * 7 + ["alice"] * 7
    assert population(ordered) == population(plan)
    for rank, label in enumerate(plan.labels):
        if label is None:
            assert ordered.batches[rank] is plan.batches[rank]
    single = replace(plan, batches=[batch for batch, label in zip(plan.batches, plan.labels) if label == "alice"],
                     labels=["alice"] * 7, replay=[False] * 7)
    for batch in single.batches:
        for item, ds in batch:
            tracker.item_counts[history_item_key(item, ds)] = 30
    newest = single.batches[-1][0]
    tracker.item_counts[history_item_key(*newest)] = 0
    assert prioritize_plan(single, tracker, cfg, 0).batches[0] is single.batches[-1]


@pytest.mark.parametrize("extra", [
    {}, dict(batch_multiplier=3), dict(batch_multiplier_mode="uniform_int", batch_multiplier_min=1, batch_multiplier_max=3),
    dict(replay_interval=2), dict(batch_multiplier=2, replay_interval=2),
    dict(tail_packing_mode="bounded_window", tail_packing_max_focus_boundaries=None),
    dict(tail_packing_mode="bounded_window", batch_multiplier=2, replay_interval=2),
    dict(background_placement="spread", focus_batches=1, local_swap_window=2),
])
def test_permutation_preserves_complete_batches_counts_captions_and_source_order(tmp_path, extra):
    cfg = config(**extra)
    plan = build_concept_batch_plan(items(), 3, cfg, 3, 185)
    tracker = ConceptExposure(tmp_path, "concept", track_items=True, start_step=17)
    tracker.counts.update(alice=1000, bob=100, carol=2)
    result = prioritize_plan(plan, tracker, cfg, 3)
    assert len(result.batches) == len(plan.batches)
    assert result.replay_batches == plan.replay_batches and result.partial_batches == plan.partial_batches
    assert population(result) == population(plan) and source_order(result) == source_order(plan)
    assert {id(batch) for batch in result.batches} == {id(batch) for batch in plan.batches}
    assert Counter(result.labels) == Counter(plan.labels)
    assert Counter(result.replay) == Counter(plan.replay)
    if cfg.packed:
        assert result.tail_packing == plan.tail_packing
        for rank, index in enumerate(result.exposure_priority["permutation"]):
            assert result.member_labels[rank] == plan.member_labels[index]
            assert result.member_replay[rank] == plan.member_replay[index]


def test_mean_metric_distinguishes_population_from_total(tmp_path):
    cfg = config()
    pairs = items()
    pairs = [pair for pair in pairs if pair[0]["raw_caption"] != "bob"] + [
        (dict(pairs[7][0], image_path="bob/only.png"), pairs[0][1])]
    plan = build_concept_batch_plan(pairs, 1, cfg, 0, 1)
    tracker = ConceptExposure(tmp_path, "concept", track_items=True)
    tracker.counts.update(alice=14, bob=10, carol=1000)
    assert next(label for label in prioritize_plan(plan, tracker, cfg, 0).labels if label) == "bob"
    mean = replace(cfg, exposure_priority="least_mean")
    assert next(label for label in prioritize_plan(plan, tracker, mean, 0).labels if label) == "alice"


def test_checkpoint_decision_reproduces_suffix_despite_newer_counts(tmp_path):
    cfg = config(batch_multiplier=2)
    tracker = ConceptExposure(tmp_path, "concept", track_items=True)
    tracker.counts.update(alice=100, carol=2)
    plan = build_concept_batch_plan(items(), 2, cfg, 4, 185)
    first = prioritize_plan(plan, tracker, cfg, 4)
    saved = first.state(cfg, 185, None)
    for batch in first.batches[:5]:
        tracker.record(batch, 20, 2)
    restored = ConceptExposure(tmp_path, "concept", json.loads(json.dumps(tracker.state())), track_items=True)
    restored.counts.update(bob=100000, carol=1000000)
    rebuilt = build_concept_batch_plan(items(), 2, cfg, 4, 185)
    resumed = prioritize_plan(rebuilt, restored, cfg, 4, saved=saved["exposure_priority"])
    assert resumed.state(cfg, 185, None) == saved
    assert population(replace(first, batches=first.batches[5:])) == population(replace(resumed, batches=resumed.batches[5:]))
    saved["exposure_priority"]["permutation"].reverse()
    assert resumed.exposure_priority["permutation"] != saved["exposure_priority"]["permutation"]


@pytest.mark.parametrize("change", ["duplicate", "boolean", "background", "epoch", "source", "version", "mode", "nonlist", "missing"])
def test_broken_epoch_decisions_are_refused(tmp_path, change):
    cfg = config()
    tracker = ConceptExposure(tmp_path, "concept", track_items=True)
    plan = build_concept_batch_plan(items(), 1, cfg, 0, 185)
    saved = deepcopy(prioritize_plan(plan, tracker, cfg, 0).exposure_priority)
    if change == "duplicate": saved["permutation"][1] = saved["permutation"][0]
    elif change == "boolean": saved["permutation"][0] = True
    elif change == "background":
        bg = next(index for index, label in enumerate(plan.labels) if label is None)
        saved["permutation"][0], saved["permutation"][bg] = saved["permutation"][bg], saved["permutation"][0]
    elif change == "epoch": saved["epoch"] = 1
    elif change == "source": saved["input_digest"] = "changed"
    elif change == "version": saved["version"] = True
    elif change == "mode": saved["mode"] = "least_mean"
    elif change == "nonlist": saved["permutation"] = 7
    else: del saved["permutation"]
    with pytest.raises(ValueError, match="priority"):
        prioritize_plan(plan, tracker, cfg, 0, saved=saved)


def test_history_tracks_background_multi_noise_and_moved_source_identity(tmp_path):
    tracker = ConceptExposure(tmp_path, "concept", {"mode": "concept", "counts": {"alice": 100}},
                              track_items=True, start_step=99)
    pair = items()[-1]
    assert not pair[0].get("_concept_exposure_groups")
    tracker.record([pair], 100, 0)
    assert not tracker.item_counts
    tracker.record([pair], 100, 4)
    assert tracker.item_counts[history_item_key(*pair)] == 4
    state = tracker.state()
    tracker.record([pair], 101, 1)
    assert state["item_history"]["counts"][history_item_key(*pair)] == 4
    restored = ConceptExposure(tmp_path, "concept", state)
    assert restored.item_history_start_step == 99
    moved = (dict(pair[0], image_path="moved.png", _sample_identity=pair[0]["image_path"]), pair[1])
    assert history_item_key(*pair) == history_item_key(*moved)
    assert not any(".png" in key for key in state["item_history"]["counts"])


@pytest.mark.parametrize("history", [
    {}, dict(version=True, start_step=0, counts={}), dict(version=1, start_step=-1, counts={}),
    dict(version=1, start_step=0, counts={"not-a-hash": 1}),
    dict(version=1, start_step=0, counts={"a" * 64: True}),
    dict(version=1, start_step=0, counts={"a" * 64: -1}),
])
def test_malformed_sample_history_is_refused(tmp_path, history):
    with pytest.raises(ValueError, match="history"):
        ConceptExposure(tmp_path, "concept", dict(mode="concept", item_history=history))


def test_off_mode_does_not_add_history_or_change_legacy_plan(tmp_path):
    cfg = replace(config(), exposure_priority="off")
    plan = build_concept_batch_plan(items(), 1, cfg, 0, 185)
    tracker = ConceptExposure(tmp_path, "concept")
    assert prioritize_plan(plan, tracker, cfg, 0) is plan
    tracker.record([items()[0]], 1, 1)
    assert "item_history" not in tracker.state() and "exposure_priority" not in plan.state(cfg, 185, None)


def test_recorded_history_cannot_change_character_artist_identity(tmp_path):
    tracker = ConceptExposure(tmp_path, "concept", track_items=True, category="character")
    state = tracker.state()
    assert state["item_history"]["category"] == "character"
    with pytest.raises(ValueError, match="changing category"):
        ConceptExposure(tmp_path, "concept", state, track_items=True, category="artist")


def test_resume_ownership_refuses_unproven_ledger_or_packing_migration():
    with pytest.raises(ValueError, match="rebase_remaining"):
        validate_concept_order("anima", config(), text_encoding_mode="cpu_prefetch",
                               resume_dataset_change_policy="rebase_remaining")
    with pytest.raises(ValueError, match="migrate remaining"):
        config(tail_packing_mode="bounded_window", tail_packing_resume_policy="remaining")


def test_changed_dataset_epoch_keeps_exposure_history_and_optimizer(tmp_path):
    import inspect
    import textwrap
    from concept_dataset_restart_test import context
    from core.training.base_trainer import BaseTrainer
    scope = context(tmp_path)
    scope["concept_config"].exposure_priority = "least_total"
    scope["concept_config"].category = "character"
    tracker = ConceptExposure(tmp_path, "concept", track_items=True, category="character")
    tracker.counts.update(alice=100)
    tracker.record([items()[0]], 1, 7)
    scope["resume_training_state"]["concept_exposure"] = tracker.state()
    optimizer = scope["self"].optimizer
    source = inspect.getsource(BaseTrainer.train)
    begin = source.index("        from core.training.concept_exposure import ConceptExposure")
    end = source.index("        # Timestep distribution: resolve the EFFECTIVE sampler", begin)
    exec(compile(textwrap.dedent(source[begin:end]), "<changed-dataset-exposure>", "exec"), scope)
    assert scope["resume_training_state"] is None
    assert (scope["start_epoch"], scope["resume_batch_idx"]) == (0, 0)
    assert scope["self"].optimizer is optimizer and scope["global_step"] == 116
    assert scope["self"]._concept_exposure.state() == tracker.state()


def test_removed_concepts_keep_history_with_zero_current_targets(tmp_path):
    tracker = ConceptExposure(tmp_path, "concept", track_items=True)
    tracker.set_epoch({"alice": 3, "bob": 2}, {"alice": "alice", "bob": "bob"})
    tracker.counts.update(alice=100, bob=20)
    tracker.set_epoch({"alice": 5, "carol": 1}, {"alice": "alice", "carol": "carol"})
    assert tracker.state()["target_items"] == {"alice": 5, "bob": 0, "carol": 1}
    assert tracker.counts["bob"] == 20


def focus_labels(plan):
    return [label for label in plan.labels if label is not None]


def test_share_mixes_least_exposed_and_original_order(tmp_path):
    plan = build_concept_batch_plan(items(), 1, config(), 0, 185)
    natural = list(dict.fromkeys(focus_labels(plan)))
    tracker = ConceptExposure(tmp_path, "concept", track_items=True)
    tracker.counts.update({natural[0]: 1000, natural[1]: 100, natural[2]: 0})
    least = prioritize_plan(plan, tracker, config(), 0)
    assert prioritize_plan(plan, tracker, config(exposure_priority_share=1.0), 0).batches == least.batches
    original = prioritize_plan(plan, tracker, config(exposure_priority_share=0.0), 0)
    assert focus_labels(original) == focus_labels(plan)
    mixed = prioritize_plan(plan, tracker, config(exposure_priority_share=0.5), 0)
    assert population(mixed) == population(plan) and source_order(mixed) == source_order(plan)

    def rank(ordered, name):
        labels = focus_labels(ordered)
        return sum(index for index, label in enumerate(labels) if label == name) / labels.count(name)
    assert rank(least, natural[2]) < rank(mixed, natural[2]) < rank(original, natural[2])
    assert mixed.exposure_priority["share"] == 0.5


def test_changed_share_reorders_only_the_untrained_suffix(tmp_path):
    plan = build_concept_batch_plan(items(), 1, config(), 0, 185)
    tracker = ConceptExposure(tmp_path, "concept", track_items=True)
    tracker.counts.update(alice=1000, bob=100, carol=0)
    first = prioritize_plan(plan, tracker, config(), 0)
    saved = deepcopy(first.exposure_priority)
    saved.pop("share")  # decisions written before the option existed
    with pytest.raises(ValueError, match="resume batch position"):
        prioritize_plan(plan, tracker, config(exposure_priority_share=0.0), 0, saved=saved)
    cursor = 10
    resumed = prioritize_plan(plan, tracker, config(exposure_priority_share=0.0), 0, saved=saved, resume_position=cursor)
    assert resumed.batches[:cursor] == first.batches[:cursor]
    assert resumed.exposure_priority["rebases"] == [[cursor, 0.0]] and resumed.exposure_priority["share"] == 0.0
    assert population(resumed) == population(plan) and source_order(resumed) == source_order(plan)
    for rank, label in enumerate(plan.labels):
        if label is None:
            assert resumed.batches[rank] is plan.batches[rank]
    again = prioritize_plan(plan, tracker, config(exposure_priority_share=0.0), 0,
                            saved=deepcopy(resumed.exposure_priority), resume_position=15)
    assert again.batches == resumed.batches
    assert prioritize_plan(plan, tracker, config(), 0, saved=saved).batches == first.batches
