"""Unit tests for server-side tag search, /schema/bootstrap ETag, and 1-RTT /auth/status."""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _make_isolated_taglist_cache(tmp_path: Path):
    from utils.taglist_cache import TaglistCache

    taglist_dir = tmp_path / "taglist"
    tagother_dir = tmp_path / "tagother"
    taglist_dir.mkdir(parents=True, exist_ok=True)
    tagother_dir.mkdir(parents=True, exist_ok=True)

    (taglist_dir / "General.json").write_text(
        json.dumps(
            {
                "long_hair": 500000,
                "longcat": 12000,
                "short_hair": 300000,
                "rare_tag": 10,
                "deprecated_tag": 0,
                "shared_name": 4000,
            }
        ),
        encoding="utf-8",
    )
    (taglist_dir / "Character.json").write_text(
        json.dumps({"shared_name": 2500, "fixture_character": 200000}),
        encoding="utf-8",
    )
    (taglist_dir / "Artist.json").write_text(json.dumps({"sample_artist": 800}), encoding="utf-8")
    (taglist_dir / "Copyright.json").write_text(json.dumps({"fixture_series": 150000}), encoding="utf-8")
    (taglist_dir / "Meta.json").write_text(json.dumps({"highres": 900000}), encoding="utf-8")
    (taglist_dir / "Model.json").write_text(json.dumps({"sample_model": 100}), encoding="utf-8")
    (tagother_dir / "tag_other_names.json").write_text(
        json.dumps(
            {
                "fixture_character": ["架空チカ", "fixture_alias"],
                "long_hair": ["ロングヘア"],
            }
        ),
        encoding="utf-8",
    )

    # Create a non-singleton instance for isolated testing.
    cache = object.__new__(TaglistCache)
    cache._initialized = False
    cache.__init__()
    cache.initialize(str(tmp_path))
    return cache


def test_taglist_cache_search_word_boundary_priority_and_aliases(tmp_path):
    cache = _make_isolated_taglist_cache(tmp_path)

    # Trailing space enforces word boundary: "long " matches "long_hair", not "longcat".
    res = cache.search_tags("long ", limit=10, filter_mode="all", min_count=50)
    tags = [r["tag"] for r in res]
    assert "long_hair" in tags
    assert "longcat" not in tags

    # Word-start match finds "long_hair" and "short_hair" when querying "hair".
    res_hair = cache.search_tags("hair", limit=10, filter_mode="all", min_count=50)
    assert [r["tag"] for r in res_hair[:2]] == ["long_hair", "short_hair"]

    # Cross-category priority: Character beats General for "shared_name".
    res_shared = cache.search_tags("shared", limit=10, filter_mode="all", min_count=50)
    assert len(res_shared) == 1
    assert res_shared[0]["category"] == "Character"

    # Special tags appear first with count == -1.
    res_special = cache.search_tags("master", limit=10, filter_mode="all", min_count=50)
    assert res_special[0]["tag"] == "masterpiece"
    assert res_special[0]["count"] == -1
    assert res_special[0]["category"] == "Quality"

    # Multilingual alias search resolves original tag, category, and count.
    res_alias = cache.search_tags("架空", limit=10, filter_mode="all", min_count=50)
    assert len(res_alias) == 1
    assert res_alias[0]["tag"] == "fixture_character"
    assert res_alias[0]["category"] == "Character"
    assert res_alias[0]["count"] == 200000
    assert res_alias[0]["alias"] == "架空チカ"

    # Category filter excludes other categories and aliases.
    res_artist = cache.search_tags("sample", limit=10, filter_mode="artist", min_count=50)
    assert [r["tag"] for r in res_artist] == ["sample_artist"]

    # min_count filters out rare tags and skips count==0 deprecated tags.
    assert cache.search_tags("rare", limit=10, filter_mode="all", min_count=50) == []
    res_rare = cache.search_tags("rare", limit=10, filter_mode="all", min_count=5)
    assert [r["tag"] for r in res_rare] == ["rare_tag"]
    assert cache.search_tags("deprecated", limit=10, filter_mode="all", min_count=0) == []


def test_schema_bootstrap_etag_and_304(monkeypatch):
    import asyncio
    from fastapi import Request, Response
    from api import schema_routes

    schema_routes._BOOTSTRAP_STATIC_CACHE = None

    class _FakeQuery:
        def __init__(self, record):
            self._record = record

        def first(self):
            return self._record

    class _FakeDB:
        def __init__(self, record):
            self._record = record

        def query(self, _model):
            return _FakeQuery(self._record)

    def _make_request(headers=None):
        raw_headers = [
            (k.lower().encode("latin-1"), v.encode("latin-1"))
            for k, v in (headers or {}).items()
        ]
        scope = {"type": "http", "method": "GET", "path": "/api/v1/schema/bootstrap", "headers": raw_headers}
        return Request(scope)

    record = SimpleNamespace(
        inpaint_use_dedicated_model=False,
        video_frame_slider_max=121,
        slider_bounds={"width": 4096},
    )
    resp = Response()
    payload = asyncio.run(schema_routes.get_schema_bootstrap(_make_request(), resp, _FakeDB(record)))
    etag1 = resp.headers["ETag"]
    assert resp.headers["Cache-Control"] == "private, no-cache"
    assert payload["generation_settings"]["video_frame_slider_max"] == 121
    assert payload["generation_settings"]["slider_bounds"] == {"width": 4096}
    for key in (
        "generation_defaults",
        "training_defaults",
        "tagger_training_defaults",
        "style_training_defaults",
        "vae_training_defaults",
        "lr_retarget_defaults",
        "lr_trigger_defaults",
        "timestep_defaults_by_arch",
        "bundle_vae_defaults_by_arch",
        "arch_capabilities",
        "media_analysis_defaults",
    ):
        assert key in payload

    # Matching If-None-Match returns 304 Not Modified.
    resp_304 = asyncio.run(
        schema_routes.get_schema_bootstrap(_make_request({"If-None-Match": etag1}), Response(), _FakeDB(record))
    )
    assert isinstance(resp_304, Response)
    assert resp_304.status_code == 304

    # Updating UserSettings produces a new ETag.
    record.video_frame_slider_max = 241
    resp2 = Response()
    asyncio.run(schema_routes.get_schema_bootstrap(_make_request({"If-None-Match": etag1}), resp2, _FakeDB(record)))
    assert resp2.headers["ETag"] != etag1


def test_openapi_documents_new_phase1_endpoints():
    import yaml

    spec = yaml.safe_load((REPO_ROOT / "openapi.yaml").read_text(encoding="utf-8"))
    paths = spec["paths"]
    assert "/schema/bootstrap" in paths
    assert "/tags/search" in paths
    auth_props = paths["/auth/status"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]
    assert "auth_enabled" in auth_props
    assert "authenticated" in auth_props
