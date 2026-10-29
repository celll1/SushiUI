"""Named legacy policies and public aliases retain prechange Unicode behavior."""
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

from utils.tag_identity import exact_tag_key, legacy_batch_tag_key, suggestion_tag_key
from core.datasets.queries import parse_exact_tags
from core.training.concept_matching import normalize_name
from core.training.tag_group_utils import normalize_tag_for_matching as training_match
from api.batch_operations import normalize_tag_for_matching as batch_match

ROOT = Path(__file__).resolve().parents[2]
GOLD = json.loads((ROOT / "frontend/tests/fixtures/tag-identity-golden.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", GOLD["cases"])
def test_prechange_python_policies_and_compatibility_exports(case):
    value = case["input"]
    assert legacy_batch_tag_key(value) == batch_match(value) == case["batch"]
    assert suggestion_tag_key(value) == training_match(value) == case["suggestion"]
    assert sorted(parse_exact_tags(value)) == case["exact_tokens"]


def test_semantically_different_policies_are_not_interchangeable():
    assert exact_tag_key("Straße") == "strasse"
    assert suggestion_tag_key("Straße") == "straße"
    assert exact_tag_key("ＡＢＣ") == "ａｂｃ"
    assert normalize_name("ＡＢＣ") == "abc"
    assert legacy_batch_tag_key("__Hero__") == "hero"
    assert suggestion_tag_key("__Hero__") == "  hero  "
    assert exact_tag_key("a_b") != exact_tag_key("a b")
    assert legacy_batch_tag_key("a_b") == legacy_batch_tag_key("a b")
    assert normalize_name("A  B") == "a b" != suggestion_tag_key("A  B")


def test_migration_import_keeps_cli_symbol_without_opening_database(monkeypatch):
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("migration ran on import")))
    spec = importlib.util.spec_from_file_location("synthetic_migration", ROOT / "backend/migrations/build_tag_data_for_existing_captions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.normalize_tag_for_matching is suggestion_tag_key
    assert callable(module.build_tag_data_for_existing_captions)
    assert batch_match is legacy_batch_tag_key and training_match is suggestion_tag_key


def test_native_unicode_whitespace_difference_is_explicit_in_cross_runtime_golden():
    differing = [case["input"] for case in GOLD["cases"] if case["suggestion"] != case["frontend_suggestion"]]
    assert [ord(value[0]) for value in differing] == [0x85, 0xFEFF]
