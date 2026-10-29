"""Readiness proves declarations, never deployment or GPU/browser acceptance."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError, URLError

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import cpu_readiness as ready


def schemas():
    return {name: {"zero": 0, "flag": False, "unset": None} for name in ready._DEFAULT_ENDPOINTS}


def spec():
    return {"paths": {"/generate/example": {"post": {"parameters": [
        {"$ref": "#/components/parameters/Identity"}]}}},
        "components": {"parameters": {"Identity": {"in": "header", "name": "X-SushiUI-Expected-Model", "required": False}}}}


def test_default_inspection_performs_no_network_and_has_no_publication_claim():
    def forbidden(*_):
        raise AssertionError("implicit metadata request")
    result = ready.publication_state(spec(), schemas(), fetch=forbidden)
    assert result["metadata"] == {"state": "not_checked"}
    assert result["implementation_revision"] == result["frontend_publication"] == result["worker_adoption"] == "unverified"
    assert result["restart_required"] == "not_determined"


def test_even_matching_metadata_does_not_prove_deployment():
    calls = []
    defaults = schemas()
    def fetch(url):
        calls.append(url)
        if url.endswith("/openapi.json"):
            return {"state": "observed"}, spec()
        return {"state": "observed"}, defaults["generation"]
    result = ready.publication_state(spec(), defaults, "http://127.0.0.1:8000", fetch=fetch)
    assert result["metadata"]["openapi_document_equal"] is True
    assert all(row["matches_candidate"] is True for row in result["defaults"].values())
    assert result["implementation_revision"] == "unverified" and result["restart_required"] == "not_determined"
    assert result["gpu_acceptance"] == result["browser_acceptance"] == "not_verified_by_this_tool"
    assert len(calls) == 6 and all(url.startswith("http://127.0.0.1:8000/") for url in calls)


def test_old_contract_and_false_zero_null_default_changes_are_visible():
    defaults = schemas()
    def fetch(url):
        return {"state": "observed"}, {"paths": {}} if url.endswith("/openapi.json") else {"zero": 1, "flag": True}
    result = ready.publication_state(spec(), defaults, "http://127.0.0.1", fetch=fetch)
    assert result["metadata"]["missing_identity_header_routes"] == ["POST /generate/example"]
    assert result["metadata"]["observed_identity_header_routes"] == 0
    assert all(row["matches_candidate"] is False for row in result["defaults"].values())
    assert result["implementation_revision"] == "unverified"


def test_unavailable_metadata_is_not_an_empty_success():
    def fetch(_):
        return {"state": "unavailable", "reason": "http_error", "status": 401}, None
    result = ready.publication_state(spec(), schemas(), "http://127.0.0.1", fetch=fetch)
    assert result["metadata"]["state"] == "unavailable"
    assert all(row["matches_candidate"] is None for row in result["defaults"].values())
    assert "openapi_document_equal" not in result["metadata"]


@pytest.mark.parametrize("origin", ["file:///tmp", "http://user:secret@localhost", "http://localhost/path",
    "http://localhost?secret=1", "http://localhost/#key", "http://localhost:bad", "http://local host"])
def test_origin_rejects_credentials_non_origins_and_invalid_port(origin):
    with pytest.raises(ValueError):
        ready.validate_origin(origin)


def test_header_detection_handles_shared_parameters_case_and_bad_refs():
    value = spec()
    value["paths"]["/shared"] = {"parameters": [{"in": "header", "name": "x-sushiui-expected-model"}], "get": {}}
    value["components"]["parameters"]["cycle"] = {"$ref": "#/components/parameters/cycle"}
    value["paths"]["/bad"] = {"post": {"parameters": [{"$ref": "#/components/parameters/cycle"}, [], None]}}
    value["paths"]["/missing"] = {"get": {"parameters": None}}
    value["paths"]["/invalid"] = {"post": {"parameters": 7}}
    assert ready.identity_header_paths(value) == ["GET /shared", "POST /generate/example"]


class Opener:
    def __init__(self, value=None, error=None):
        self.value = value
        self.error = error
        self.calls = []
    def open(self, request, *, timeout):
        self.calls.append((request.get_method(), timeout))
        if self.error:
            raise self.error
        return io.BytesIO(self.value)


def test_get_only_finite_metadata_fetch_and_no_redirect():
    opener = Opener(b'{"zero":0,"flag":false,"unset":null}')
    status, value = ready.fetch_metadata("http://localhost/openapi.json", opener=opener)
    assert status == {"state": "observed"} and value == {"zero": 0, "flag": False, "unset": None}
    assert opener.calls == [("GET", 5)]
    assert ready._NoRedirect().redirect_request(None, None, None, None, None, None) is None


@pytest.mark.parametrize("raw", [b'{"value":NaN}', b'{"value":Infinity}', b'{"unfinished":', b'[]', b'null'])
def test_invalid_or_nonfinite_metadata_is_refused(raw):
    status, value = ready.fetch_metadata("http://localhost", opener=Opener(raw))
    assert status["state"] == "unavailable" and value is None


def test_fetch_bounds_size_and_sanitizes_http_and_transport_errors(monkeypatch):
    monkeypatch.setattr(ready, "_MAX_RESPONSE_BYTES", 16)
    status, value = ready.fetch_metadata("http://localhost", opener=Opener(b"x" * 17))
    assert status["reason"] == "response_too_large" and value is None
    for error in [HTTPError("http://user:secret@localhost", 503, "private body", {}, None), URLError("private credential")]:
        status, value = ready.fetch_metadata("http://localhost", opener=Opener(error=error))
        assert status["state"] == "unavailable" and value is None
        assert "private" not in json.dumps(status) and "secret" not in json.dumps(status)


def test_actual_census_matches_authorities_without_instantiating_models():
    from core.training.arch import ARCH_REGISTRY
    from core.model_loader import ModelType
    from typing import get_args
    report, _, _ = ready.collect_candidate(ROOT)
    assert report["local_checks_passed"]
    assert report["registry"]["training"] == sorted(ARCH_REGISTRY)
    assert report["registry"]["generation"] == sorted(get_args(ModelType))
    assert report["metric_scalar_projection_count"] == 17
    assert report["cpu_suite"] == report["frontend_verification"] == "not_run_by_this_tool"


def test_unknown_checkout_does_not_invent_revision(tmp_path):
    assert ready.source_state(tmp_path)["revision"] is None


def test_actual_cli_stdout_is_sanitized_json_and_keeps_unverified_gates():
    executable = Path(sys.prefix) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    result = subprocess.run([str(executable), str(ROOT / "tools/cpu_readiness.py")],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    report = json.loads(result.stdout)
    assert report["cpu_import_guard"] == {"cuda_initialized": False, "blocked_runtime_calls": 0}
    assert report["publication"]["metadata"]["state"] == "not_checked"
    assert str(ROOT).replace("\\\\", "/") not in result.stdout.replace("\\\\", "/")
    assert report["source"]["meaning"] == "checkout source; not the running process revision"


def test_generation_only_display_name_does_not_add_training_or_quantization():
    from api.arch_capabilities import ARCH_DISPLAY_NAMES, TRAINING_DECLARED_ARCHS
    from core.models.common.quantization_catalog import QUANTIZED_LINEAR_ARCHS, runtime_int8_archs
    assert ARCH_DISPLAY_NAMES["minimax_music3"] == "MiniMax Music 3"
    assert "minimax_music3" not in TRAINING_DECLARED_ARCHS
    assert "minimax_music3" not in QUANTIZED_LINEAR_ARCHS
    assert "minimax_music3" not in runtime_int8_archs()


def test_runtime_api_prefix_and_document_base_path_do_not_create_false_missing_headers():
    value = spec()
    value["paths"]["/api/v1/generate/example"] = value["paths"].pop("/generate/example")
    assert ready.identity_header_paths(value) == ready.identity_header_paths(spec())


def test_default_diff_reports_only_source_key_names_and_no_values_or_remote_private_keys():
    result = ready.default_difference({"safe": False, "missing": None},
        {"safe": "private-secret-value", "private-remote-key": "credential"})
    assert result == {"missing_candidate_keys": ["missing"], "changed_candidate_keys": ["safe"],
                      "additional_published_key_count": 1}
    assert "private" not in json.dumps(result) and "credential" not in json.dumps(result)


def test_deep_metadata_is_unavailable_instead_of_aborting_the_report():
    raw = b'{"nested":' + b'[' * 2000 + b']' * 2000 + b'}'
    status, value = ready.fetch_metadata("http://localhost", opener=Opener(raw))
    assert status == {"state": "unavailable", "reason": "invalid_metadata"} and value is None
