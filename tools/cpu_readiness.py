"""Inspect CPU declarations and optional published metadata; never authorize deployment."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from typing import get_args
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_TIMEOUT_SECONDS = 5
_HTTP_METHODS = {"get", "post", "put", "delete", "patch", "head", "options"}
_DEFAULT_ENDPOINTS = {
    "generation": "generation", "training": "training", "tagger_training": "tagger-training",
    "style_training": "style-training", "vae_training": "vae-training",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _local_ref(spec, value):
    seen = set()
    while isinstance(value, dict) and "$ref" in value:
        ref = value["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        value = spec
        for part in ref[2:].split("/"):
            value = value.get(part.replace("~1", "/").replace("~0", "~"), {}) if isinstance(value, dict) else {}
    return value


def identity_header_paths(spec):
    result = []
    paths = spec.get("paths", {})
    if not isinstance(paths, dict):
        return []
    for path, methods in paths.items():
        if not isinstance(methods, dict):
            continue
        for method, operation in methods.items():
            if method not in _HTTP_METHODS or not isinstance(operation, dict):
                continue
            parameters = []
            for owner in (methods, operation):
                if isinstance(owner.get("parameters"), list):
                    parameters.extend(owner["parameters"])
            for parameter in parameters:
                parameter = _local_ref(spec, parameter)
                if (isinstance(parameter, dict) and parameter.get("in") == "header"
                    and str(parameter.get("name", "")).lower() == "x-sushiui-expected-model"):
                    api_path = path.removeprefix("/api/v1") if path.startswith("/api/v1/") else path
                    result.append(method.upper() + " " + api_path)
                    break
    return sorted(set(result))


def source_state(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True, encoding="utf-8", stderr=subprocess.DEVNULL).strip()
    try:
        revision = git("rev-parse", "HEAD")
        if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
            raise ValueError("invalid revision")
        return {"revision": revision, "dirty": bool(git("status", "--porcelain")),
                "meaning": "checkout source; not the running process revision"}
    except (OSError, subprocess.CalledProcessError, ValueError):
        return {"revision": None, "dirty": None, "meaning": "source identity unavailable"}


def validate_origin(origin):
    parsed = urlsplit(origin)
    parsed.port
    if (any(char.isspace() for char in origin) or parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None
        or parsed.password is not None or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError("Use an HTTP(S) origin without credentials, path, query or fragment")
    return origin.rstrip("/")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch_metadata(url, *, opener=None):
    opener = opener or build_opener(_NoRedirect())
    request = Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with opener.open(request, timeout=_TIMEOUT_SECONDS) as stream:
            raw = stream.read(_MAX_RESPONSE_BYTES + 1)
        if len(raw) > _MAX_RESPONSE_BYTES:
            return {"state": "unavailable", "reason": "response_too_large"}, None
        value = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))
        if not isinstance(value, dict):
            return {"state": "unavailable", "reason": "invalid_metadata"}, None
        digest(value)
        return {"state": "observed"}, value
    except HTTPError as exc:
        return {"state": "unavailable", "reason": "http_error", "status": exc.code}, None
    except (URLError, OSError, TimeoutError):
        return {"state": "unavailable", "reason": "transport_error"}, None
    except (ValueError, UnicodeError, RecursionError):
        return {"state": "unavailable", "reason": "invalid_metadata"}, None


def default_difference(expected, observed):
    # Report only keys owned by source; never echo values or unknown remote keys.
    return {
        "missing_candidate_keys": sorted(set(expected) - set(observed)),
        "changed_candidate_keys": sorted(key for key in expected.keys() & observed.keys()
                                         if digest(expected[key]) != digest(observed[key])),
        "additional_published_key_count": len(set(observed) - set(expected)),
    }


def publication_state(expected_spec, expected_defaults, origin=None, *, fetch=fetch_metadata):
    result = {
        "implementation_revision": "unverified",
        "frontend_publication": "unverified", "worker_adoption": "unverified",
        "restart_required": "not_determined", "gpu_acceptance": "not_verified_by_this_tool",
        "browser_acceptance": "not_verified_by_this_tool",
    }
    if origin is None:
        return {**result, "metadata": {"state": "not_checked"}}
    origin = validate_origin(origin)
    observation, spec = fetch(origin + "/openapi.json")
    metadata = dict(observation)
    if spec is not None and isinstance(spec.get("paths"), dict):
        expected = set(identity_header_paths(expected_spec))
        observed = set(identity_header_paths(spec))
        metadata.update(openapi_document_equal=digest(spec) == digest(expected_spec),
            expected_identity_header_routes=len(expected), observed_identity_header_routes=len(observed),
            missing_identity_header_routes=sorted(expected - observed))
    elif spec is not None:
        metadata = {"state": "unavailable", "reason": "invalid_openapi"}
    defaults = {}
    for name, suffix in _DEFAULT_ENDPOINTS.items():
        observation, value = fetch(origin + "/api/v1/schema/" + suffix + "-defaults")
        defaults[name] = {**observation, "matches_candidate": digest(value) == digest(expected_defaults[name]) if value is not None else None}
        if value is not None:
            defaults[name].update(default_difference(expected_defaults[name], value))
    return {**result, "metadata": metadata, "defaults": defaults}


async def _schema_defaults():
    from api import schema_routes
    return {name: await getattr(schema_routes, "get_" + suffix.replace("-", "_") + "_defaults")()
            for name, suffix in _DEFAULT_ENDPOINTS.items()}


def collect_candidate(root):
    import yaml
    from api import arch_capabilities as cap, param_defaults
    from core.model_loader import ModelType
    from core.training.arch import ARCH_REGISTRY
    from api.training_metrics_reader import SERIES_FIELDS
    from database.training_metrics import METRIC_COLUMNS

    generation = set(get_args(ModelType))
    training = set(ARCH_REGISTRY)
    issues = []
    if training != set(cap.TRAINING_DECLARED_ARCHS):
        issues.append("training_registry_declarations_differ")
    if training - generation:
        issues.append("training_architecture_missing_from_generation_registry")
    if (generation | training) - set(cap.ARCH_DISPLAY_NAMES):
        issues.append("architecture_display_name_missing")
    if SERIES_FIELDS != METRIC_COLUMNS:
        issues.append("metric_scalar_projections_differ")
    spec = yaml.safe_load((root / "openapi.yaml").read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or not isinstance(spec.get("paths"), dict):
        raise ValueError("Invalid local OpenAPI")
    defaults = asyncio.run(_schema_defaults())
    tables = {name: {"keys": len(value), "sha256": digest(value)}
              for name, value in vars(param_defaults).items() if name.isupper()
              and name.endswith("_DEFAULTS") and isinstance(value, dict)}
    methods = {arch: [method for method in cap.TRAINING_METHODS
                     if method not in cap.TRAINING_UNSUPPORTED.get(arch, {})] for arch in sorted(training)}
    report = {
        "source": source_state(root), "inspection": "candidate_metadata_only",
        "local_checks_passed": not issues, "issues": issues,
        "registry": {"generation": sorted(generation), "training": sorted(training),
                     "generation_only": sorted(generation - training)},
        "declared_capabilities": {"training_methods": methods,
            "training_feature_count": len(cap.TRAINING_FEATURE_PARAMS),
            "generation_feature_count": len(cap.FEATURE_PARAMS),
            "meaning": "declarations and static coverage; not official-weight acceptance"},
        "canonical_default_tables": tables,
        "public_default_schemas": {name: {"keys": len(value), "sha256": digest(value)} for name, value in defaults.items()},
        "openapi": {"paths": len(spec["paths"]), "document_sha256": digest(spec),
                    "identity_header_routes": identity_header_paths(spec)},
        "metric_scalar_projection_count": len(SERIES_FIELDS),
        "cpu_suite": "not_run_by_this_tool", "frontend_verification": "not_run_by_this_tool",
    }
    return report, spec, defaults


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-origin", help="Explicit optional GET-only metadata probe; no credentials or URL path")
    parser.add_argument("--out", type=Path, help="Write sanitized JSON to this explicit path, otherwise stdout")
    args = parser.parse_args(argv)
    if args.backend_origin is not None:
        try:
            validate_origin(args.backend_origin)
        except ValueError:
            parser.error("Invalid backend origin; credentials and paths are not accepted")
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "backend")]
    # Suppress imported libraries' local-path chatter from the portable report.
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        from tools.run_cpu_contracts import install_cpu_guard
        torch, blocked = install_cpu_guard()
        report, spec, defaults = collect_candidate(root)
        initialized = torch.cuda.is_initialized()
    report["cpu_import_guard"] = {"cuda_initialized": initialized, "blocked_runtime_calls": len(blocked)}
    report["publication"] = publication_state(spec, defaults, args.backend_origin)
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0 if report["local_checks_passed"] and not initialized and not blocked else 1


if __name__ == "__main__":
    raise SystemExit(main())
