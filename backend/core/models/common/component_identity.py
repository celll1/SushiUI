"""Portable component declarations and a user-local exact-file index."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile

from filelock import FileLock

METADATA_KEY = "component.te.reference"


class ComponentResolutionError(ValueError):
    """A declared component needs an explicit, compatible owner selection."""


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_reference(value):
    required = {"schema_version", "component", "te_type", "format", "sha256", "size"}
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - {"source"}:
        raise ComponentResolutionError("Invalid text-encoder identity fields")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ComponentResolutionError("Unsupported text-encoder identity version")
    if value["component"] != "text_encoder" or value["format"] not in ("single_file", "hf_directory"):
        raise ComponentResolutionError("Invalid text-encoder identity format")
    if not isinstance(value["te_type"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,63}", value["te_type"]):
        raise ComponentResolutionError("Invalid text-encoder family")
    if not isinstance(value["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", value["sha256"]):
        raise ComponentResolutionError("Text-encoder identity requires full SHA-256")
    if type(value["size"]) is not int or value["size"] <= 0:
        raise ComponentResolutionError("Invalid text-encoder identity size")
    if "source" in value:
        source = value["source"]
        if not isinstance(source, dict) or set(source) != {"repo_id", "revision", "path"}:
            raise ComponentResolutionError("HF source requires repo_id, immutable revision and relative path")
        repo = source["repo_id"]
        if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repo) or ".." in repo:
            raise ComponentResolutionError("Invalid public HF repository id")
        if not isinstance(source["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", source["revision"]):
            raise ComponentResolutionError("HF source requires an immutable commit")
        path = source["path"]
        if (not isinstance(path, str) or len(path) > 512 or "\\" in path or ":" in path or
                path.startswith("/") or any(part in (".", "..") for part in path.split("/")) or
                (path and (str(PurePosixPath(path)) != path or not re.fullmatch(r"[A-Za-z0-9_./-]+", path)))):
            raise ComponentResolutionError("HF component path must be repository-relative")
    return json.loads(_encoded(value))


def read_reference(metadata):
    if metadata is not None and not isinstance(metadata, dict):
        raise ComponentResolutionError("Malformed checkpoint component metadata")
    raw = (metadata or {}).get(METADATA_KEY)
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ComponentResolutionError("Malformed checkpoint text-encoder identity") from exc
    return validate_reference(value)


def reference_metadata(reference):
    return {METADATA_KEY: _encoded(validate_reference(reference))}


def _signature(path):
    stat = Path(path).stat()
    change = stat.st_ctime_ns
    if os.name == "nt":
        # Windows st_ctime is creation time, not the file's ChangeTime.
        import ctypes
        from ctypes import wintypes
        class BasicInfo(ctypes.Structure):
            _fields_ = [(name, ctypes.c_longlong) for name in ("creation", "access", "write", "change")] + [("attributes", wintypes.DWORD)]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                      wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.CreateFileW(str(Path(path).resolve()), 0x80, 7, None, 3, 0, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            info = BasicInfo()
            if not kernel.GetFileInformationByHandleEx(handle, 0, ctypes.byref(info), ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())
            change = info.change
        finally:
            kernel.CloseHandle(handle)
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, change]


def sibling_shard_names(mapping):
    if not isinstance(mapping, dict) or not mapping:
        raise ComponentResolutionError("Invalid component shard index")
    names = set()
    for name in mapping.values():
        if (not isinstance(name, str) or not name or name in (".", "..")
                or Path(name).name != name or "\\" in name or ":" in name):
            raise ComponentResolutionError("Component shard paths must be sibling files")
        names.add(name)
    return sorted(names)


def directory_files(directory):
    """Enumerate a complete HF encoder without opening model tensors."""
    root = Path(directory)
    if not (root / "config.json").is_file():
        raise ComponentResolutionError("Text-encoder directory requires config.json")
    # Transformers prefers monolithic weights even when a shard index coexists.
    weights = [root / name for name in ("model.safetensors", "pytorch_model.bin") if (root / name).is_file()]
    indices = [root / name for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json") if (root / name).is_file()]
    for index in indices:
        data = json.loads(index.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ComponentResolutionError("Invalid component shard index")
        weights.extend(root / name for name in sibling_shard_names(data.get("weight_map")))
    if not weights or any(not path.is_file() for path in weights):
        raise ComponentResolutionError("Text-encoder directory has missing weight shards")
    assets = [path for path in root.iterdir() if path.is_file() and
              path.suffix in (".json", ".model", ".txt") and path.name != "README.txt"]
    return sorted(set(weights + assets), key=lambda path: path.name)


def artifact_signature(path):
    root = Path(path).resolve()
    if root.is_file():
        return ("single_file", tuple(_signature(root)))
    files = directory_files(root)
    return ("hf_directory", tuple((part.name, tuple(_signature(part))) for part in files))


@contextmanager
def stable_artifact(path):
    before = artifact_signature(path)
    yield
    if artifact_signature(path) != before:
        raise ComponentResolutionError("Text encoder changed during model loading; reload a stable artifact")


class ComponentIndex:
    """Local paths never leave this cache; checkpoints carry only exact identity."""

    def __init__(self, cache_file=None):
        if cache_file is None:
            from config.settings import settings
            cache_file = Path(settings.cache_dir) / "component_content_index.json"
        self.path = Path(cache_file)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(self.path) + ".lock", timeout=120)

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("schema_version") == 1 and isinstance(data.get("files"), dict) and isinstance(data.get("artifacts"), dict):
                return data
        except (OSError, ValueError, AttributeError):
            pass
        return {"schema_version": 1, "files": {}, "artifacts": {}}

    def _write(self, data):
        fd, temporary = tempfile.mkstemp(prefix=self.path.name, dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(_encoded(data))
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _hash(self, path, data):
        path = path.resolve()
        key = os.path.normcase(str(path))
        before = _signature(path)
        cached = data["files"].get(key, {})
        if not isinstance(cached, dict):
            cached = {}
        if cached.get("signature") == before:
            value = cached.get("sha256")
            if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
                return value, False
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(4 * 1024 * 1024):
                digest.update(chunk)
        if _signature(path) != before:
            raise ComponentResolutionError("Text-encoder artifact changed while hashing; retry after the writer finishes")
        result = digest.hexdigest()
        data["files"][key] = dict(signature=before, sha256=result)
        return result, True

    def describe(self, path, te_type, *, source=None):
        root = Path(path).resolve()
        with self.lock:
            data = self._read()
            dirty = False
            if root.is_file():
                digest, dirty = self._hash(root, data)
                size = root.stat().st_size
                format_name = "single_file"
            elif root.is_dir():
                files = directory_files(root)
                manifest = []
                for part in files:
                    part_digest, changed = self._hash(part, data)
                    dirty |= changed
                    manifest.append([part.name, part_digest, part.stat().st_size])
                if files != directory_files(root):
                    raise ComponentResolutionError("Text-encoder directory changed while hashing")
                if any(data["files"][os.path.normcase(str(part.resolve()))]["signature"] != _signature(part) for part in files):
                    raise ComponentResolutionError("Text-encoder directory changed while hashing")
                digest = hashlib.sha256(_encoded(manifest).encode()).hexdigest()
                size = sum(item[2] for item in manifest)
                format_name = "hf_directory"
            else:
                raise ComponentResolutionError("Text-encoder artifact is unavailable; select its local replacement explicitly")
            reference = dict(schema_version=1, component="text_encoder", te_type=te_type,
                             format=format_name, sha256=digest, size=size)
            if source is not None:
                reference["source"] = source
            reference = validate_reference(reference)
            key = os.path.normcase(str(root))
            if data["artifacts"].get(key) != reference:
                data["artifacts"][key] = reference
                dirty = True
            if dirty:
                self._write(data)
        return reference

    def candidates(self, te_type):
        with self.lock:
            return [path for path, reference in self._read()["artifacts"].items()
                    if isinstance(reference, dict) and reference.get("te_type") == te_type and Path(path).exists()]

    def file_digest(self, path, algorithm="sha256"):
        if algorithm not in ("sha256", "git_blob_sha1"):
            raise ValueError("Unsupported component digest")
        path = Path(path).resolve()
        with self.lock:
            data = self._read()
            result, dirty = self._hash(path, data)
            entry = data["files"][os.path.normcase(str(path))]
            if algorithm == "git_blob_sha1":
                result = entry.get(algorithm)
                if result is None:
                    before = _signature(path)
                    digest = hashlib.sha1(b"blob " + str(path.stat().st_size).encode() + b"\0")
                    with path.open("rb") as stream:
                        while chunk := stream.read(1024 * 1024):
                            digest.update(chunk)
                    if _signature(path) != before:
                        raise ComponentResolutionError("Component changed while verifying public Git blob")
                    result = digest.hexdigest()
                    entry[algorithm] = result
                    dirty = True
            if dirty:
                self._write(data)
        return result

    def resolve(self, reference, candidates=(), *, compatible=None):
        reference = validate_reference(reference)
        seen = set()
        for candidate in [*self.candidates(reference["te_type"]), *candidates]:
            key = os.path.normcase(os.path.realpath(candidate))
            if key in seen or not Path(candidate).exists():
                continue
            seen.add(key)
            if reference["format"] == "single_file" and (not Path(candidate).is_file() or Path(candidate).stat().st_size != reference["size"]):
                continue
            if compatible is not None and not compatible(str(candidate)):
                continue
            try:
                actual = self.describe(candidate, reference["te_type"])
            except (OSError, ValueError):
                continue
            if all(actual[field] == reference[field] for field in ("format", "sha256", "size")):
                return str(Path(candidate).resolve())
        return None


def cached_hf_candidates(reference):
    """Read already cached pinned snapshots; never contact or download from Hub."""
    reference = validate_reference(reference)
    source = reference.get("source")
    from huggingface_hub.constants import HF_HUB_CACHE
    cache = Path(HF_HUB_CACHE)
    candidates = []
    if source is not None and cache.is_dir():
        want = ("models--" + source["repo_id"].replace("/", "--")).lower()
        for repository in cache.iterdir():
            if repository.name.lower() != want:
                continue
            folder = repository / "snapshots"
            if folder.is_dir():
                snapshots = [folder / source["revision"], *sorted(folder.iterdir())]
                candidates.extend(str(snapshot / source["path"]) for snapshot in snapshots
                                  if snapshot.is_dir() and (snapshot / source["path"]).exists())
    if reference["format"] == "single_file" and cache.is_dir():
        candidates.extend(str(root / "blobs" / reference["sha256"]) for root in cache.glob("models--*")
                          if (root / "blobs" / reference["sha256"]).is_file())
    return list(dict.fromkeys(candidates))
