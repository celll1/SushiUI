"""Repeated concept exposures may move base resolution within a range of the item's own bucket."""
import json
from types import SimpleNamespace

import pytest

from core.training import exposure_resolution as E
from core.training.bucketing import BucketManager
from core.training.concept_batch_order import ConceptOrderConfig, build_concept_batch_plan, _count_concept_batches
from core.training.sample_occurrence import latent_buffer_key, source_identity

RES = [1024, 1280, 1536, 2048]


@pytest.fixture
def setup(monkeypatch):
    manager = BucketManager(RES, divisibility=32)
    dataset = SimpleNamespace(unique_id="d")
    pairs = []
    sizes = [(4096, 4096), (2400, 1600), (1600, 2000), (1100, 1100), (700, 900)]
    for concept in ("rin", "len"):
        for i in range(12):
            width, height = sizes[i % len(sizes)]
            _, info = manager.assign_image_to_bucket(f"{concept}{i}.png", width, height, dataset_unique_id="d")
            pairs.append(({"image_path": f"{concept}{i}.png", "raw_caption": concept, "is_tags_format": True,
                           "tag_data": json.dumps([{"tag": concept, "category": "Character"}]),
                           "width": info["bucket_width"], "height": info["bucket_height"]}, dataset))
    monkeypatch.setattr(E, "_INSTALLED", None)
    return manager, pairs


def config(**changes):
    return ConceptOrderConfig.parse({"enabled": True, "min_items_per_concept": 2, "batch_multiplier_mode": "uniform_int",
                                     "batch_multiplier_min": 3, "batch_multiplier_max": 5, **changes})


def install(manager, bias="near_reference", low=0.6, high=1.4):
    E.install(E.ExposureResolutions(manager, low, high, bias))


def test_candidates_respect_range_and_never_overenlarge_the_source():
    manager = BucketManager(RES, divisibility=32)
    reference = manager.select_bucket(4096, 4096)
    found = E.candidates(4096, 4096, reference, manager.bucket_lists, 32, 0.6, 1.4)
    assert [round(scale, 3) for _, scale in found] == [0.625, 0.75, 1.0]
    reference = manager.select_bucket(1536, 1536)
    assert [round(scale, 3) for _, scale in E.candidates(1536, 1536, reference, manager.bucket_lists, 32, 0.6, 1.4)] == \
        [0.667, 0.833, 1.0, 1.333]
    # 1600px fills 1536; 2048 would enlarge the source 1.28x, inside 1.4.
    reference = manager.select_bucket(1600, 1600)
    assert 2048 in [bucket.width for bucket, _ in E.candidates(1600, 1600, reference, manager.bucket_lists, 32, 0.6, 1.4)]
    reference = manager.select_bucket(700, 700)
    assert all(scale <= 1 for _, scale in E.candidates(700, 700, reference, manager.bucket_lists, 32, 0.6, 1.4))


def test_off_keeps_the_fingerprint_free_of_new_fields(setup):
    assert config().fingerprint() == config(exposure_resolution_scale_min=0.8, exposure_resolution_bias="uniform").fingerprint()
    assert config().fingerprint() != config(exposure_resolution_mode="vary").fingerprint()


def test_vary_requires_a_multiplier_and_an_installed_bucket_configuration(setup):
    with pytest.raises(ValueError, match="batch multiplier"):
        ConceptOrderConfig.parse({"enabled": True, "exposure_resolution_mode": "vary"})
    with pytest.raises(ValueError, match="resize bucketing"):
        build_concept_batch_plan(setup[1], 4, config(exposure_resolution_mode="vary"), 1, 7)


@pytest.mark.parametrize("bias", E.BIASES)
def test_repeats_move_within_candidates_and_batches_stay_uniform(setup, bias):
    manager, pairs = setup
    install(manager, bias)
    current = config(exposure_resolution_mode="vary", exposure_resolution_bias=bias)
    plan = build_concept_batch_plan(pairs, 4, current, 1, 7)
    resolver = E.installed()
    moved = 0
    for batch in plan.batches:
        assert len({(item["width"], item["height"]) for item, _ in batch}) == 1
        for item, dataset in batch:
            exposure = item["_sample_occurrence"]
            base = next(pair for pair in pairs if pair[0]["image_path"] == item["image_path"])
            allowed = {(bucket.width, bucket.height) for bucket, _ in resolver.choices(base)[0]}
            assert (item["width"], item["height"]) in allowed
            if exposure["kind"] == "base":
                assert (item["width"], item["height"]) == (base[0]["width"], base[0]["height"])
            moved += "bucket" in exposure
    assert moved
    assert _count_concept_batches(pairs, 4, current, 1, 7) == len(plan.batches)
    again = build_concept_batch_plan(pairs, 4, current, 1, 7)
    assert [[(i["image_path"], i["width"]) for i, _ in b] for b in again.batches] == \
        [[(i["image_path"], i["width"]) for i, _ in b] for b in plan.batches]


def test_moved_exposures_have_their_own_latent_key(setup):
    manager, pairs = setup
    install(manager, "uniform")
    plan = build_concept_batch_plan(pairs, 4, config(exposure_resolution_mode="vary", exposure_resolution_bias="uniform"), 1, 7)
    items = [item for batch in plan.batches for item, _ in batch]
    moved = [item for item in items if "bucket" in item["_sample_occurrence"]]
    kept = [item for item in items if "bucket" not in item["_sample_occurrence"]]
    assert moved and kept
    assert all(latent_buffer_key(item) == source_identity(item) for item in kept)
    for item in moved:
        assert latent_buffer_key(item) == f"{source_identity(item)}#{item['width']}x{item['height']}"


def test_plan_cache_round_trip_keeps_exposure_buckets(setup):
    from core.training.concept_plan_cache import _encode_plan, _restore_plan
    manager, pairs = setup
    install(manager, "uniform")
    current = config(exposure_resolution_mode="vary", exposure_resolution_bias="uniform")
    plan = build_concept_batch_plan(pairs, 4, current, 1, 7)
    restored = _restore_plan(json.loads(json.dumps(_encode_plan(plan, pairs, current, 1, 7))), pairs, current, 1, 7, 4)
    shape = lambda p: [[(i["image_path"], i["width"], i["height"]) for i, _ in b] for b in p.batches]
    assert shape(restored) == shape(plan)


def test_resume_ledger_rebuilds_moved_exposures(setup):
    from core.training.resume_batch_plan import make_plan, resolve_suffix
    manager, pairs = setup
    install(manager, "uniform")
    plan = build_concept_batch_plan(pairs, 4, config(exposure_resolution_mode="vary", exposure_resolution_bias="uniform"), 1, 7)
    pairs[0][1].items = [item for item, _ in pairs]
    ledger = make_plan(plan.batches, [pairs[0][1]], "concept", "sig", 1, batch_size=4, exposure_version=2)
    resolved = resolve_suffix(ledger, 0, [[pair] for pair in pairs])
    assert [[(i["image_path"], i["width"]) for i, _ in b] for b in resolved] == \
        [[(i["image_path"], i["width"]) for i, _ in b] for b in plan.batches]


def test_repeat_only_resolutions_need_a_source_that_fills_them():
    manager = BucketManager(RES, divisibility=32)
    extra = BucketManager([2560], divisibility=32).bucket_lists
    reference = manager.select_bucket(4096, 4096)
    found = E.candidates(4096, 4096, reference, manager.bucket_lists, 32, 0.6, 1.4, extra)
    assert (2560, 2560) in [(b.width, b.height) for b, _ in found]
    # 2200 px lands in 2048 but would be enlarged into 2560; base candidates may enlarge, extras may not.
    reference = manager.select_bucket(2200, 2200)
    found = E.candidates(2200, 2200, reference, manager.bucket_lists, 32, 0.6, 1.4, extra)
    assert 2560 not in [b.width for b, _ in found]


def test_repeat_only_resolutions_never_set_the_first_exposure(setup):
    manager, pairs = setup
    E.install(E.ExposureResolutions(manager, 0.6, 1.4, "prefer_up", (2560,)))
    current = config(exposure_resolution_mode="vary", exposure_resolution_bias="prefer_up",
                     exposure_resolution_extra_resolutions=[2560])
    plan = build_concept_batch_plan(pairs, 4, current, 1, 7)
    widths = {(item["_sample_occurrence"]["kind"], item["width"]) for batch in plan.batches for item, _ in batch}
    assert ("multiplier", 2560) in widths and ("base", 2560) not in widths
    assert _count_concept_batches(pairs, 4, current, 1, 7) == len(plan.batches)


def test_empty_repeat_only_list_keeps_the_vary_fingerprint():
    assert config(exposure_resolution_mode="vary").fingerprint() == \
        config(exposure_resolution_mode="vary", exposure_resolution_extra_resolutions=[]).fingerprint()
    assert config(exposure_resolution_mode="vary").fingerprint() != \
        config(exposure_resolution_mode="vary", exposure_resolution_extra_resolutions=[2560]).fingerprint()
    with pytest.raises(ValueError, match="extra_resolutions"):
        config(exposure_resolution_mode="vary", exposure_resolution_extra_resolutions=[2560, 2560])
