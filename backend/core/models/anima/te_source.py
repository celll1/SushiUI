"""Anima Qwen geometry and exact external-encoder checkpoint references."""
import json
import os
from pathlib import Path

from core.models.common.component_identity import (
    ComponentIndex, ComponentResolutionError, cached_hf_candidates,
    directory_files, read_reference, reference_metadata, sibling_shard_names, validate_reference,
)
from .discovery import inspect_anima_component_candidate, detect_anima_split_layout

TE_TYPE = "qwen3_06b"
OFFICIAL_SHA256 = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
OFFICIAL_SOURCE = dict(repo_id="circlestone-labs/Anima",
    revision="e26179e4b23bcb3a9e91b4ad2961a76ab9644d43",
    path="split_files/text_encoders/qwen_3_06b_base.safetensors")


def checkpoint_reference(path):
    source = Path(path)
    if source.is_dir():
        split = detect_anima_split_layout(str(source))
        if split is None:
            return None
        source = Path(split["dit"])
    if not source.exists() and Path(str(source) + ".index.json").is_file():
        source = Path(str(source) + ".index.json")
    if not source.is_file():
        return None
    from safetensors import safe_open
    if source.name.endswith(".safetensors.index.json"):
        value = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ComponentResolutionError("Invalid Anima checkpoint shard index")
        reference = read_reference(value.get("metadata"))
        for name in sibling_shard_names(value.get("weight_map")):
            with safe_open(str(source.parent / name), framework="pt", device="cpu") as handle:
                if read_reference(handle.metadata()) != reference:
                    raise ComponentResolutionError("Anima index and shards disagree on text-encoder identity")
    elif source.suffix == ".safetensors":
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            reference = read_reference(handle.metadata())
    else:
        return None
    if reference is not None and reference["te_type"] != TE_TYPE:
        raise ComponentResolutionError("Anima checkpoint declares an incompatible text-encoder family")
    return reference


def compatible(path):
    if Path(path).is_file():
        return inspect_anima_component_candidate(path, "text_encoder")["compatible"]
    try:
        config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
        return (isinstance(config, dict) and config.get("model_type") == "qwen3" and config.get("hidden_size") == 1024 and
                config.get("num_hidden_layers") == 28 and config.get("vocab_size") == 151936 and
                bool(directory_files(path)))
    except (OSError, ValueError):
        return False


def candidates(dit_path, models_root=None, companion_path=None):
    from core.models.common.model_root import configured_model_roots
    directories = []
    for anchor in (dit_path, companion_path):
        if not anchor:
            continue
        source = Path(anchor)
        directories.append(source.parent if source.is_file() else source)
        split = detect_anima_split_layout(str(source))
        if split and split.get("text_encoder"):
            directories.append(Path(split["text_encoder"]).parent)
    for root in configured_model_roots(models_root):
        for suffix in ("", "text_encoders", "anima_components", "split_files/text_encoders",
                       "anima/split_files/text_encoders", "anima/text_encoders"):
            directories.append(Path(root) / suffix)
    found = {}
    for directory in dict.fromkeys(directories):
        if not directory.is_dir():
            continue
        try:
            entries = [directory, *sorted(directory.iterdir())]
        except OSError:
            continue
        for item in entries:
            if item.is_dir() and not (item / "config.json").is_file():
                continue
            if item.is_file() and item.suffix != ".safetensors":
                continue
            if compatible(str(item)):
                found.setdefault(os.path.normcase(os.path.realpath(item)), str(item))
    return list(found.values())


def _public_identity(reference):
    reference = validate_reference(reference)
    if reference["te_type"] != TE_TYPE:
        raise ComponentResolutionError("Anima requires a Qwen3-0.6B component identity")
    # A locator copied from another checkpoint is a search hint, not public provenance.
    reference.pop("source", None)
    if reference["format"] == "single_file" and reference["sha256"] == OFFICIAL_SHA256:
        reference["source"] = dict(OFFICIAL_SOURCE)
    return reference


def describe(path, *, index=None):
    index = index or ComponentIndex()
    return _public_identity(index.describe(path, TE_TYPE))


def confirm_loaded(path, expected):
    actual = describe(path)
    if any(actual[field] != expected[field] for field in ("format", "sha256", "size")):
        raise ComponentResolutionError("Text encoder changed during model loading; select a stable artifact and reload")


def resolve_declared(path, *, explicit=None, models_root=None, companion_path=None, index=None):
    """Return a verified selection, or None for legacy checked discovery."""
    expected = checkpoint_reference(path)
    if expected is None and explicit is None:
        return None
    if explicit is not None:
        if not compatible(explicit):
            raise ComponentResolutionError("Select a compatible Anima Qwen3-0.6B safetensors file or complete local HF directory")
        return str(Path(explicit).resolve())
    index = index or ComponentIndex()
    selected = index.resolve(expected, compatible=compatible)
    if selected is not None:
        return selected
    available = candidates(path, models_root, companion_path)
    available.extend(cached_hf_candidates(expected))
    selected = index.resolve(expected, available, compatible=compatible)
    if selected is None:
        source = expected.get("source", {})
        locator = source.get("repo_id", "unknown public origin")
        raise ComponentResolutionError(
            f"The checkpoint's text encoder is unavailable (SHA-256 {expected['sha256']}; {locator}). "
            "Select text_encoder_file explicitly to locate it or deliberately use a compatible replacement. "
            "No different encoder was selected or downloaded automatically.")
    return selected


def export_metadata(trainer):
    reference = getattr(trainer, "_anima_te_reference", None)
    if reference is None:
        if getattr(trainer, "_anima_te_provenance_required", False):
            raise ComponentResolutionError("Anima checkpoint save requires the loaded text-encoder identity")
        return {}
    return reference_metadata(_public_identity(reference))


def validate_resume(path, actual):
    expected = checkpoint_reference(path)
    if expected is not None and (actual is None or any(expected[field] != actual[field] for field in ("format", "sha256", "size"))):
        raise ComponentResolutionError("Anima adapter resume requires the recorded text encoder; explicitly select it before continuing")


def validate_adapter_references(files, actual, *, explicit=False):
    from core.adapters import AdapterIncompatible
    for item in files:
        expected = read_reference(item.metadata)
        if expected is None:
            continue
        matches = actual is not None and all(expected[field] == actual[field] for field in ("te_type", "format", "sha256", "size"))
        if not matches and not explicit:
            raise AdapterIncompatible(
                "Anima adapter requires another text encoder; select text_encoder_file explicitly before applying it",
                code="lora_text_encoder_identity_mismatch")
