"""Caption text and tool metadata must remain separate training fields."""

import pytest
from types import SimpleNamespace

from core.datasets.caption_selection import select_training_caption
from utils.caption_detector import classify_field, scan_json_fields


@pytest.mark.parametrize("path", [
    "caption_provenance.model", "caption_provenance.profile",
    "caption_provenance.manual_repair.reason", "caption_provenance.manual_repair.field",
    "aesthetic.adaptation.reference_basis", "aesthetic.classification.background_type",
    "aesthetic.classification.finish_state", "aesthetic.classification.lighting_style",
    "aesthetic.classification.medium", "aesthetic.classification.palette_type",
    "aesthetic.classification.presentation", "aesthetic.classification.rendering_style",
    "manual_correction.reason", "split_merge.axis", "image.format",
    "nested.caption_provenance.model", "_sushi_compact_caption.version",
])
def test_metadata_namespaces_do_not_become_training_text(path):
    assert classify_field(path, "A complete sentence about a blue ceramic teapot.", set()) == (
        "metadata", False, 0.0,
    )
    assert classify_field(path, "blue, ceramic, teapot", {"blue", "ceramic", "teapot"}) == (
        "metadata", False, 0.0,
    )


def test_scan_keeps_caption_and_custom_text_but_classifies_metadata():
    fields = scan_json_fields({
        "caption_provenance": {"model": "blue, ceramic, teapot", "profile": "caption profile"},
        "tags": "blue, ceramic, teapot",
        "caption": "A blue ceramic teapot on a table.",
        "description": "A second description of the scene.",
        "nested": {"custom_text": "A custom natural language caption."},
        "aesthetic": {"classification": {"medium": "watercolor illustration"}},
    }, {"blue", "ceramic", "teapot"})
    by_type = {row["caption_type"]: row for row in fields}
    assert {name for name, row in by_type.items() if row["field_category"] == "training"} == {
        "tags", "caption", "description", "nested.custom_text",
    }
    assert by_type["tags"]["source_field"] == "tags"
    assert by_type["caption"]["is_tags_format"] is False


def test_empty_caption_is_metadata_only_for_that_item():
    assert classify_field("caption", "", set())[0] == "metadata"
    assert classify_field("caption", "A populated caption.", set())[0] == "training"


def test_compact_caption_marker_still_controls_custom_training_type():
    rows = scan_json_fields({
        "compact_caption": "A blue teapot on a table.",
        "_sushi_compact_caption": {"version": 1, "caption_type": "custom_natural_caption"},
    }, set())
    assert len(rows) == 1
    assert rows[0]["caption_type"] == "custom_natural_caption"
    assert rows[0]["field_category"] == "training"


def test_primary_selection_never_substitutes_metadata_or_an_unselected_field():
    def caption(kind, text, category="training", source=None):
        return SimpleNamespace(caption_type=kind, content=text,
            field_category=category, source_field=source or kind)

    metadata = caption("caption_provenance.model", "some-model")
    custom = caption("custom_text", "A custom description.")
    prose = caption("caption", "A blue teapot.")
    natural = caption("natural_language", "A complete description.")
    tags = caption("tags", "blue, ceramic, teapot")
    rows = [metadata, custom, prose, natural, tags]
    assert select_training_caption(rows) is tags
    assert select_training_caption(rows[:-1]) is natural
    assert select_training_caption(rows[:-2]) is prose
    assert select_training_caption(rows, ["caption"]) is prose
    assert select_training_caption(rows, ["missing"]) is None
    assert select_training_caption(rows, [metadata.caption_type]) is None
    assert select_training_caption([metadata, custom]) is custom
    assert select_training_caption([metadata, caption("alias", "some-model", source="image.format")]) is None
    assert select_training_caption([caption("caption", " \n "), tags], ["caption"]) is None
