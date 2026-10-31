"""Save-time dataset provenance bound to each completed debug latent file."""
import json
import os
from pathlib import Path
from uuid import uuid4


def _version(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _text(value):
    return (value.strip() or None) if isinstance(value, str) else None


def _sample(item, dataset):
    config = getattr(dataset, "dataset_config", None) or {}
    dataset_id = config.get("dataset_id", getattr(dataset, "dataset_id", None))
    dataset_id = dataset_id if type(dataset_id) is int and dataset_id > 0 else None
    name = _text(getattr(dataset, "dataset_name", None)) or _text(getattr(dataset, "name", None))
    unique_id = _text(getattr(dataset, "unique_id", None))
    online = bool(item.get("_danbooru"))
    result = {"dataset_id": None if online else dataset_id,
            "dataset_name": None if online else name,
            "dataset_unique_id": None if online else unique_id,
            "source_kind": "danbooru" if online else "dataset" if dataset_id or unique_id else "unknown"}
    path = item.get("image_path")
    if not online and isinstance(path, str) and path.strip():
        result["image_path"] = path
    return result


def capture_debug_sources(directory, batch, log_prefix="[Trainer]"):
    if directory is None:
        return None
    try:
        directory = Path(directory)
        samples = [_sample(item, dataset) for item, dataset in batch]
        if not samples:
            return None
        return {"directory": directory,
                "before": {path.name: _version(path) for path in directory.glob("*.pt")},
                "provenance": {"sample_index": 0, "samples": samples}}
    except Exception as error:
        print(f"{log_prefix} [debug_latents] dataset metadata capture failed: {error}")
        return None


def publish_debug_sources(capture, log_prefix="[Trainer]"):
    if capture is None:
        return
    try:
        for path in capture["directory"].glob("*.pt"):
            version = _version(path)
            if capture["before"].get(path.name) == version:
                continue
            payload = {"version": 1, "latent_file": version, "provenance": capture["provenance"]}
            target = path.with_suffix(".source.json")
            pending = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
            try:
                pending.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                os.replace(pending, target)
            finally:
                pending.unlink(missing_ok=True)
    except Exception as error:
        print(f"{log_prefix} [debug_latents] dataset metadata save failed: {error}")


def read_debug_sources(latent_file):
    try:
        path = Path(latent_file)
        source = path.with_suffix(".source.json")
        if source.stat().st_size > 1024 * 1024:
            return None
        data = json.loads(source.read_text(encoding="utf-8"))
        if data.get("version") != 1 or data.get("latent_file") != _version(path):
            return None
        provenance = data["provenance"]
        samples, index = provenance["samples"], provenance["sample_index"]
        if not isinstance(samples, list) or type(index) is not int or not 0 <= index < len(samples):
            return None
        for sample in samples:
            if not isinstance(sample, dict) or sample.get("source_kind") not in {"dataset", "danbooru", "unknown"}:
                return None
            value = sample.get("dataset_id")
            if value is not None and (type(value) is not int or value < 1):
                return None
            if any(sample.get(key) is not None and not isinstance(sample[key], str)
                   for key in ("dataset_name", "dataset_unique_id")):
                return None
            if "image_path" in sample and not isinstance(sample["image_path"], str):
                return None
        return {"sample_index": index, "samples": [
            {**{key: sample.get(key) for key in ("dataset_id", "dataset_name", "dataset_unique_id", "source_kind")},
             **({"image_path": sample["image_path"]} if "image_path" in sample else {})}
            for sample in samples]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
