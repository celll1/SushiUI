"""Portable identity is exact, local reuse is CPU-only, cached and race checked."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import pytest

from core.models.common import component_identity as identity


def store(tmp_path):
    return identity.ComponentIndex(tmp_path / "user-cache" / "index.json")


def encoder_dir(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text('{"model_type":"test"}')
    (tmp_path / "model.safetensors").write_bytes(b"tiny weight fixture")
    (tmp_path / "tokenizer.json").write_text('{"version":"1"}')
    return tmp_path


def test_file_identity_is_portable_and_round_trips(tmp_path):
    path = tmp_path / "owner-private-checkpoint.bin"
    path.write_bytes(b"weights")
    reference = store(tmp_path).describe(path, "test")
    encoded = identity.reference_metadata(reference)
    assert identity.read_reference(encoded) == reference
    assert str(tmp_path) not in str(encoded) and path.name not in str(encoded)
    assert reference["sha256"] == hashlib.sha256(b"weights").hexdigest()


@pytest.mark.parametrize("field,value", [
    ("schema_version", True), ("schema_version", 2), ("sha256", "abc"),
    ("sha256", "A" * 64), ("size", 0), ("size", True),
    ("te_type", "C:/private/encoder"), ("format", "pickle"),
    ("local_path", "/home/private/weights"), ("component", "vae"),
])
def test_invalid_or_private_reference_fields_rejected(tmp_path, field, value):
    path = tmp_path / "weights"; path.write_bytes(b"a")
    reference = store(tmp_path).describe(path, "test")
    reference[field] = value
    with pytest.raises(identity.ComponentResolutionError):
        identity.reference_metadata(reference)


@pytest.mark.parametrize("path", ["C:/Users/name/weights", "/home/name/weights", "../weights", "a/../weights",
    "a\\weights", "https://host/weights?token=secret", "a//b", "./model.safetensors"])
def test_remote_locator_never_accepts_local_or_traversal_paths(tmp_path, path):
    model = tmp_path / "weights"; model.write_bytes(b"a")
    reference = store(tmp_path).describe(model, "test")
    reference["source"] = dict(repo_id="publisher/model", revision="a" * 40, path=path)
    with pytest.raises(identity.ComponentResolutionError):
        identity.validate_reference(reference)


@pytest.mark.parametrize("source", [
    {"repo_id": "https://user:secret@hf.co/a/b", "revision": "a" * 40, "path": "model"},
    {"repo_id": "publisher/model", "revision": "main", "path": "model"},
    {"repo_id": "publisher/model", "revision": "a" * 40, "path": "model", "token": "secret"},
])
def test_locator_rejects_mutable_revision_and_credentials(tmp_path, source):
    model = tmp_path / "weights"; model.write_bytes(b"a")
    with pytest.raises(identity.ComponentResolutionError):
        store(tmp_path).describe(model, "test", source=source)


def test_renamed_moved_copy_resolves_by_content_without_copying(tmp_path):
    first = tmp_path / "original"; first.write_bytes(b"correct")
    index = store(tmp_path); reference = index.describe(first, "test")
    first.unlink()
    moved = tmp_path / "another-machine-name"; moved.write_bytes(b"correct")
    wrong = tmp_path / "preferred-name"; wrong.write_bytes(b"corrupt")
    assert index.resolve(reference, [str(wrong), str(moved)]) == str(moved.resolve())
    assert moved.read_bytes() == b"correct" and wrong.read_bytes() == b"corrupt"
    assert index.resolve(reference, []) == str(moved.resolve())


def test_warm_index_never_rereads_weight_payload(tmp_path, monkeypatch):
    path = tmp_path / "weights"; path.write_bytes(b"correct")
    reference = store(tmp_path).describe(path, "test")
    original = Path.open
    def guarded(self, *args, **kwargs):
        assert self.resolve() != path.resolve(), "warm hash must use file attributes, not payload"
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded)
    assert store(tmp_path).resolve(reference) == str(path.resolve())


def test_same_size_and_restored_mtime_still_invalidates(tmp_path):
    path = tmp_path / "weights"; path.write_bytes(b"correct")
    index = store(tmp_path); before = index.describe(path, "test")
    stat = path.stat(); path.write_bytes(b"changed")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    after = index.describe(path, "test")
    assert before["sha256"] != after["sha256"]
    assert index.resolve(before) is None


def test_directory_manifest_is_relocatable_and_tracks_tokenizer(tmp_path):
    first = encoder_dir(tmp_path / "first")
    second = encoder_dir(tmp_path / "second")
    index = store(tmp_path)
    reference = index.describe(first, "test")
    assert index.describe(second, "test") == reference
    (second / "tokenizer.json").write_text('{"version":"2"}')
    assert index.describe(second, "test")["sha256"] != reference["sha256"]


def test_sharded_directory_requires_every_indexed_weight(tmp_path):
    path = encoder_dir(tmp_path / "encoder")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    with pytest.raises(identity.ComponentResolutionError, match="missing weight"):
        store(tmp_path).describe(path, "test")
    for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        (path / name).write_bytes(b"shard")
    assert store(tmp_path).describe(path, "test")["format"] == "hf_directory"


@pytest.mark.parametrize("name", ["../outside.bin", "C:/outside.bin", "/outside.bin", "nested\\shard.bin"])
def test_shard_traversal_refused(tmp_path, name):
    path = encoder_dir(tmp_path / "encoder")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": name}}))
    with pytest.raises(identity.ComponentResolutionError):
        identity.directory_files(path)


def test_concurrent_index_writers_preserve_other_artifacts(tmp_path):
    paths = []
    for i in range(4):
        path = tmp_path / str(i); path.write_bytes(str(i).encode()); paths.append(path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(lambda path: store(tmp_path).describe(path, "test"), paths))
    assert len(store(tmp_path).candidates("test")) == 4
    assert len({item["sha256"] for item in result}) == 4


def test_changed_during_hash_is_not_admitted(tmp_path, monkeypatch):
    path = tmp_path / "weights"; path.write_bytes(b"correct")
    original = identity._signature
    count = 0
    def unstable(candidate):
        nonlocal count
        count += 1
        signature = original(candidate)
        if count > 1: signature[-1] += 1
        return signature
    monkeypatch.setattr(identity, "_signature", unstable)
    with pytest.raises(identity.ComponentResolutionError, match="changed while"):
        store(tmp_path).describe(path, "test")


def test_hf_probe_only_uses_existing_files(tmp_path, monkeypatch):
    import huggingface_hub.constants
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "hf-cache"))
    path = tmp_path / "weights"; path.write_bytes(b"weights")
    reference = store(tmp_path).describe(path, "test", source=dict(repo_id="publisher/model", revision="a" * 40, path="encoder.safetensors"))
    root = tmp_path / "hf-cache/models--publisher--model/snapshots" / ("a" * 40)
    root.mkdir(parents=True); (root / "encoder.safetensors").write_bytes(b"weights")
    assert identity.cached_hf_candidates(reference) == [str(root / "encoder.safetensors")]
    path.unlink()
    assert store(tmp_path).resolve(reference, identity.cached_hf_candidates(reference)) == str((root / "encoder.safetensors").resolve())


def test_content_addressed_hf_blob_can_be_reused_without_repository_hint(tmp_path, monkeypatch):
    import huggingface_hub.constants
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "hf-cache"))
    path = tmp_path / "weights"; path.write_bytes(b"weights")
    reference = store(tmp_path).describe(path, "test"); path.unlink()
    blob = tmp_path / "hf-cache/models--publisher--model/blobs" / reference["sha256"]
    blob.parent.mkdir(parents=True); blob.write_bytes(b"weights")
    assert store(tmp_path).resolve(reference, identity.cached_hf_candidates(reference)) == str(blob.resolve())


def test_public_git_blob_hash_cached_and_invalidated(tmp_path, monkeypatch):
    path = tmp_path / "config.json"; path.write_bytes(b"{}")
    index = store(tmp_path)
    assert index.file_digest(path, "git_blob_sha1") == hashlib.sha1(b"blob 2\0{}").hexdigest()
    original = Path.open
    def no_payload(self, *args, **kwargs):
        assert self.resolve() != path.resolve()
        return original(self, *args, **kwargs)
    with monkeypatch.context() as context:
        context.setattr(Path, "open", no_payload)
        assert index.file_digest(path, "git_blob_sha1") == hashlib.sha1(b"blob 2\0{}").hexdigest()
    path.write_bytes(b"[]")
    assert index.file_digest(path, "git_blob_sha1") == hashlib.sha1(b"blob 2\0[]").hexdigest()


@pytest.mark.parametrize("mapping", [None, [], "shard", {}, {"a": []}, {"a": None}, {"a": ""}, {"a": "."}, {"a": ".."}])
def test_malformed_shard_mapping_has_actionable_error(tmp_path, mapping):
    path = encoder_dir(tmp_path / "encoder")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(identity.ComponentResolutionError):
        identity.directory_files(path)


@pytest.mark.parametrize("metadata", [[], "wrong", 1])
def test_malformed_metadata_container_is_refused(metadata):
    with pytest.raises(identity.ComponentResolutionError):
        identity.read_reference(metadata)


def test_warm_index_does_not_rewrite_file_or_reread_payload(tmp_path, monkeypatch):
    path = tmp_path / "weights"; path.write_bytes(b"correct")
    index = store(tmp_path)
    reference = index.describe(path, "test")
    git_blob = index.file_digest(path, "git_blob_sha1")
    monkeypatch.setattr(index, "_write", lambda *a: pytest.fail("unchanged index must not be rewritten"))
    original = Path.open
    def no_payload(self, *args, **kwargs):
        assert self.resolve() != path.resolve()
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", no_payload)
    assert index.describe(path, "test") == reference
    assert index.file_digest(path) == reference["sha256"]
    assert index.file_digest(path, "git_blob_sha1") == git_blob


@pytest.mark.parametrize("directory", [False, True])
def test_stable_artifact_detects_restored_bytes_and_timestamp(tmp_path, directory):
    root = encoder_dir(tmp_path / "encoder") if directory else tmp_path / "weights"
    path = root / "model.safetensors" if directory else root
    if not directory: path.write_bytes(b"correct")
    original = path.read_bytes(); before = path.stat()
    with pytest.raises(identity.ComponentResolutionError, match="changed during"):
        with identity.stable_artifact(root):
            path.write_bytes(b"x" * len(original))
            path.write_bytes(original)
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_stable_artifact_keeps_original_loader_error(tmp_path):
    path = tmp_path / "weights"; path.write_bytes(b"correct")
    with identity.stable_artifact(path):
        assert path.is_file()
    with pytest.raises(RuntimeError, match="original loader error"):
        with identity.stable_artifact(path):
            path.write_bytes(b"changed")
            raise RuntimeError("original loader error")



@pytest.mark.parametrize("filename,index_name", [
    ("model.safetensors", "model.safetensors.index.json"),
    ("pytorch_model.bin", "pytorch_model.bin.index.json"),
])
def test_mixed_directory_tracks_monolithic_weights_in_identity_and_load_guard(tmp_path, filename, index_name):
    path = tmp_path / "encoder"
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"test"}')
    (path / index_name).write_text(json.dumps({"weight_map": {"a": "shard.safetensors"}}))
    (path / "shard.safetensors").write_bytes(b"indexed fixture")
    selected = path / filename
    selected.write_bytes(b"version A")
    index = store(tmp_path)
    reference = index.describe(path, "test")
    with pytest.raises(identity.ComponentResolutionError, match="changed during"):
        with identity.stable_artifact(path):
            selected.write_bytes(b"version B")
    assert index.describe(path, "test")["sha256"] != reference["sha256"]
    assert index.resolve(reference) is None
