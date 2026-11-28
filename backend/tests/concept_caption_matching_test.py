"""Plan-scoped compiled aliases preserve classification and resume digests."""

from copy import deepcopy
import random
import re
from types import SimpleNamespace

from core.training import concept_batch_order as order


def _legacy_match(caption, aliases):
    text = order.caption_text(caption)
    return any(phrase and re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text)
               for alias in aliases if (phrase := order.caption_text(alias)))


def test_unicode_boundaries_and_auxiliary_captions_preserve_complete_plan(monkeypatch):
    captions = ["Vorn standing", "Vornru", "ＶＯＲＮ＿ＣＡＬＩＳＴＡ, snow", "雪 ルノ", "砂庭ルノ",
                "a+b (test)", "xa+b (test)y", "", "left blue_hair right", "blue haired", "o'neil", "STRASSE"]
    dataset = SimpleNamespace(unique_id="synthetic")
    aliases = {"calista_vorn": ["Vorn", "雪 ルノ", "砂庭ルノ", ""],
               "formula": ["a+b (test)"], "hair": ["blue_hair"], "name": ["o'neil", "Straße"]}
    items = [({"image_path": f"synthetic-{i}.png", "raw_caption": caption,
               "is_tags_format": False, "width": 512, "height": 512}, dataset)
             for i, caption in enumerate(captions)]
    items.append(({"image_path": "tagged.png", "raw_caption": "ignored Vorn", "is_tags_format": True,
                   "tag_data": [{"tag": "unrelated", "category": "Character"}],
                   "_captions_by_type": {"natural_language": {"content": "snow Vorn"}},
                   "width": 512, "height": 512}, dataset))
    for changes in ({}, {"include": ["calista_vorn"], "exclude": ["hair"]},
                    {"batch_multiplier": 2}, {"tail_packing_mode": "bounded_window"}):
        config = order.ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1,
            match_natural_language=True, caption_aliases=aliases, **changes))
        rng_before = random.getstate()
        actual = order.build_concept_batch_plan(deepcopy(items), 2, config, 2, 19)
        with monkeypatch.context() as patch:
            class LegacyPattern:
                def __init__(self, names): self.names = names
                def search(self, caption): return _legacy_match(caption, self.names)
            patch.setattr(order, "_caption_patterns", lambda cfg: {
                name: (LegacyPattern([name, *values]),) for name, values in cfg.caption_aliases.items()})
            reference = order.build_concept_batch_plan(deepcopy(items), 2, config, 2, 19)
        assert actual == reference
        assert actual.state(config, 19, None) == reference.state(config, 19, None)
        assert random.getstate() == rng_before


def test_alias_normalization_happens_once_per_plan_and_caption(monkeypatch):
    calls = []
    original = order.caption_text
    config = order.ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=1,
        match_natural_language=True, caption_aliases={f"concept{i}": [f"alias{i}"] for i in range(50)}))
    dataset = SimpleNamespace(unique_id="synthetic")
    items = [({"image_path": str(i), "raw_caption": f"text {i}", "is_tags_format": False}, dataset) for i in range(20)]
    monkeypatch.setattr(order, "caption_text", lambda value: (calls.append(value), original(value))[1])
    order._classification(items, config, 7)
    assert len(calls) == 50 * 2 + 20
    calls.clear()
    disabled = order.ConceptOrderConfig.parse(dict(enabled=True, match_natural_language=False))
    order._classification(items, disabled, 7)
    assert calls == []


def test_segmentation_preserves_pre_audit_plan_digests():
    cases = [({}, '8007e8c12dc432d01ee967f992f4da4259312d405b792f056afd48041d299b88', 'e4850ded30f17e081bf084841dccb87946acea1ecb79f9d32190ecc897407213'), ({'focus_batches': 1}, 'a141c49f2b8d3c82c6dc14ff40bbd98d2b68fb4f8a63dc2fff79893847b569c9', 'e4850ded30f17e081bf084841dccb87946acea1ecb79f9d32190ecc897407213'), ({'focus_batches': 2, 'local_swap_window': 2}, 'a996ce19a6c15adfd39569a1318a62b9cbd8bf9af0706a0ef6e4bad371e1657f', 'e4850ded30f17e081bf084841dccb87946acea1ecb79f9d32190ecc897407213'), ({'focus_batches': 1, 'background_placement': 'spread', 'replay_interval': 3}, 'd53f2a970994e8b03e51c99fc38a60ebab08a906d1eb340547d6977b5ab97c63', 'e4850ded30f17e081bf084841dccb87946acea1ecb79f9d32190ecc897407213'), ({'focus_batches': 2, 'batch_multiplier': 2}, '14e1dee49f035f656b18fd56d64e63b41411500f4c0bf75c7e4157dea65509d3', 'e4850ded30f17e081bf084841dccb87946acea1ecb79f9d32190ecc897407213'), ({'focus_batches': 1, 'batch_multiplier_mode': 'uniform_int', 'batch_multiplier_min': 1, 'batch_multiplier_max': 3}, '6db549118d74d962e7ea1a9501fdc79cc11ff8cd3c9296567193002b0e457f0b', 'e4850ded30f17e081bf084841dccb87946acea1ecb79f9d32190ecc897407213'), ({'focus_batches': 1, 'tail_packing_mode': 'bounded_window'}, '9ed830e54bf70d9d8ced5a7a99d15db554e603e9893b6dc32ec853946511f247', 'e4850ded30f17e081bf084841dccb87946acea1ecb79f9d32190ecc897407213')]
    for change, digest, classification in cases:
        dataset = SimpleNamespace(unique_id="golden")
        items = [(dict(image_path=f"fixture-{i}.png", raw_caption=f"character{i%4}",
                       tag_data=[dict(tag=f"character{i%4}", category="Character")],
                       is_tags_format=True, bucket_width=512 if i%3 else 768, bucket_height=512), dataset)
                 for i in range(47)]
        config = order.ConceptOrderConfig.parse(dict(enabled=True, min_items_per_concept=2, **change))
        plan = order.build_concept_batch_plan(items, 3, config, 2, 23)
        assert plan.digest == digest
        assert plan.classification_hash == classification
