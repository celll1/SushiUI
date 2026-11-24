"""Occurrence/order/caption/continuation contracts for bounded tail packing."""

from collections import Counter
from dataclasses import replace
import json
import random
from types import SimpleNamespace

import pytest
import torch

from core.training.concept_batch_order import ConceptOrderConfig, build_concept_batch_plan
from core.training.concept_tail_packing import pack_tails, resume_start
from core.training.resume_batch_plan import make_plan, save_plan, load_plan, resolve_suffix
from core.training.sample_occurrence import OccurrenceItem, make_occurrence, occurrence_batches


def config(**kw):
    return ConceptOrderConfig.parse({"enabled": True, "min_items_per_concept": 1,
        "tail_packing_mode": "bounded_window", **kw})


def sources():
    ds = SimpleNamespace(unique_id="d", caption_config={"normalize_tags": False})
    ds.items = [{"image_path": f"{c}{i}", "width": 512, "height": 512,
                 "bucket_width": 512, "bucket_height": 512, "raw_caption": f"{c}, red, blue",
                 "caption": "old", "is_tags_format": True,
                 "tag_data": [{"tag": c, "category": "Character"}]} for c in "abcde" for i in range(7)]
    return ds, [(item, ds) for item in ds.items]


def atom(pair):
    item, ds = pair
    return ds.unique_id, item["image_path"], json.dumps(item.get("_sample_occurrence"), sort_keys=True)


def test_disabled_fingerprint_and_plan_compatibility():
    ds, items = sources()
    a = config(tail_packing_mode="off", batch_multiplier=3)
    b = replace(a, tail_packing_window_batches=1, tail_packing_max_focus_boundaries=None,
                tail_packing_resume_policy="remaining")
    assert a.fingerprint() == b.fingerprint()
    assert build_concept_batch_plan(items, 4, a, 0, 7).state(a, 7, None) == build_concept_batch_plan(items, 4, b, 0, 7).state(b, 7, None)
    assert a.plan_version == 2


@pytest.mark.parametrize("seed", range(8))
def test_multiset_order_anchors_captions_and_determinism(seed):
    ds, items = sources()
    c = config(batch_multiplier=3, replay_interval=4, background_interval=2)
    old = build_concept_batch_plan(items, 4, c.source_config(), 0, seed)
    new = build_concept_batch_plan(items, 4, c, 0, seed)
    assert Counter(atom(p) for b in old.batches for p in b) == Counter(atom(p) for b in new.batches for p in b)
    old_by_source, new_by_source = {}, {}
    for plan, dest in ((old, old_by_source), (new, new_by_source)):
        for batch in plan.batches:
            assert len({p[0]["image_path"] for p in batch}) == len(batch)
            for p in batch:
                dest.setdefault(p[0]["image_path"], []).append(atom(p))
    assert old_by_source == new_by_source
    captions = {atom(p): p[0]["caption"] for b in old.batches for p in b}
    assert all(isinstance(p[0], OccurrenceItem) and p[0]["caption"] == captions[atom(p)] for b in new.batches for p in b)
    protected = [[atom(p) for p in b] for b, label in zip(old.batches, old.labels) if len(b) == 4 or label is None]
    actual = [[atom(p) for p in b] for b in new.batches if len(b) == 4 and b[0][0]["_concept_tail_provenance"]["original_bs"] == 4
              or b[0][0]["_concept_tail_provenance"]["label"] is None]
    assert protected == actual
    assert new.state(c, seed, None) == build_concept_batch_plan(items, 4, c, 0, seed).state(c, seed, None)
    assert all("_concept_tail_provenance" not in item for item in ds.items)


def test_split_three_plus_three_and_boundary_definition():
    ds, items = sources()
    batches = [items[:3], items[7:10]]
    packed, names, _, provenance, _ = pack_tails(batches, ["a", "b"], [False]*2, 4, 64, 4)
    assert list(map(len, packed)) == [4, 2]
    assert names[0] == ["a"]*3 + ["b"]
    assert provenance[1][0]["original_bs"] == 3
    assert list(map(len, pack_tails(batches, ["a", "b"], [False]*2, 4, 64, 0)[0])) == [3, 3]
    labels = ["a", "b", "a", "b", "a", "b"]
    batches = [[items[i]] for i in range(6)]
    result = pack_tails(batches, labels, [False]*6, 6, 64, 4)[0]
    assert list(map(len, result)) == [5, 1]  # transitions, not distinct concepts


def test_predecessor_blocks_lookahead_across_protected_anchor():
    ds, items = sources()
    b = [[items[0]], items[1:5], [items[1]], [items[5]]]
    packed, _, _, prov, _ = pack_tails(b, ["a"]*4, [False]*4, 4, 64, 4)
    assert [p[0]["image_path"] for p in packed[0]] == ["a0", "a5"]
    assert prov[-1][0]["batch"] == 2


def test_window_background_and_semantic_signature_are_hard_bounds():
    ds, items = sources()
    b = [[items[i]] for i in range(6)]
    b[2][0][0]["_concept_batch_signature"] = {"task": "other"}
    packed, _, _, prov, _ = pack_tails(b, ["a", None, "b", "b", "c", "c"], [False]*6, 4, 2, 4)
    assert [len(x) for x in packed] == [1, 1, 1, 1, 2]
    assert [r["batch"] for g in prov for r in g] == list(range(6))


def test_explicit_suffix_transition_and_regular_resume(tmp_path):
    ds, items = sources()
    c = config(batch_multiplier=3, tail_packing_resume_policy="remaining")
    old = build_concept_batch_plan(items, 4, c.source_config(), 0, 7)
    saved = old.state(c.source_config(), 7, None)
    state = {"batch_idx": 5, "batches_per_epoch": len(old.batches),
             "gradient_accumulation_steps": 1, "multi_noise_timesteps": 1}
    start, transition = resume_start(c, saved, state, 1, 1)
    assert (start, transition) == (5, True)
    new = build_concept_batch_plan(items, 4, c, 0, 7, packing_start_batch=start)
    assert new.state(c, 7, None)["tail_packing"]["source_state"] == saved
    assert [[atom(p) for p in b] for b in new.batches[:5]] == [[atom(p) for p in b] for b in old.batches[:5]]
    assert resume_start(c, new.state(c, 7, None), state, 1, 1) == (5, False)
    ledger = make_plan(new.batches, [ds], "concept", c.fingerprint(), 0, batch_size=4, exposure_version=3)
    loaded = load_plan(tmp_path, save_plan(tmp_path, "test", ledger))
    assert loaded["version"] == 3
    resumed = resolve_suffix(loaded, 7, new.batches)
    assert [[(atom(p), p[0]["_concept_tail_provenance"]) for p in b] for b in resumed] == [[(atom(p), p[0]["_concept_tail_provenance"]) for p in b] for b in new.batches[7:]]


@pytest.mark.parametrize("change", [{"gradient_accumulation_steps": 2}, {"multi_noise_timesteps": 2},
    {"batch_idx": -1}, {"occurrence_gradients": {"pending": True}}, {"batches_per_epoch": 99}])
def test_invalid_mid_epoch_transition_refused(change):
    ds, items = sources()
    c = config(tail_packing_resume_policy="remaining")
    old = build_concept_batch_plan(items, 4, c.source_config(), 0, 7)
    state = {"batch_idx": 1, "batches_per_epoch": len(old.batches), "gradient_accumulation_steps": 1,
             "multi_noise_timesteps": 1, **change}
    with pytest.raises(ValueError, match="completed boundary"):
        resume_start(c, old.state(c.source_config(), 7, None), state, 1, 1)


def test_packed_training_cpu_resume_exact_weights_and_rng():
    ds, items = sources()
    c = config(batch_multiplier=3)
    p = build_concept_batch_plan(items, 4, c, 0, 7)
    def train(parts, state=None):
        torch.manual_seed(12)
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        if state:
            model.load_state_dict(state[0]); opt.load_state_dict(state[1])
        for b in occurrence_batches(parts, "cpu"):
            opt.zero_grad()
            x = torch.tensor([[float(ord(i["image_path"][0])), float(i["image_path"][1:])] for i, _ in b]) / 100
            noise = torch.randn(len(b), 1)
            (model(x)-noise).square().mean().backward(); opt.step()
        return model.state_dict(), opt.state_dict()
    uninterrupted = train(p.batches)
    first = train(p.batches[:7])
    resumed = train(p.batches[7:], first)
    assert all(torch.equal(uninterrupted[0][n], resumed[0][n]) for n in resumed[0])


def test_public_recipe_validation_roundtrip_and_defaults():
    from api.routes import ConceptBatchOrderRequest
    from api.param_defaults import TRAINING_DEFAULTS
    request = ConceptBatchOrderRequest(enabled=True, tail_packing_mode="bounded_window",
                                      tail_packing_max_focus_boundaries=None)
    assert request.tail_packing_window_batches == TRAINING_DEFAULTS["concept_batch_order"]["tail_packing_window_batches"]
    assert ConceptOrderConfig.parse(request.model_dump()).packed
    assert ConceptBatchOrderRequest.model_validate_json(request.model_dump_json()) == request
    for value in (0, True, 1.5, 4097):
        with pytest.raises(ValueError):
            ConceptBatchOrderRequest(tail_packing_window_batches=value)
        with pytest.raises(ValueError):
            config(tail_packing_window_batches=value)


def test_packed_plan_state_survives_the_checkpoint_json_round_trip():
    _, pairs = sources()
    current = config(batch_multiplier=3)
    state = build_concept_batch_plan(pairs, 4, current, 1, 9).state(current, 9, None)
    assert state["tail_packing"]["bs_counts"]
    assert json.loads(json.dumps(state)) == state
