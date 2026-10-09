"""Stage complete Iris ReLoRA saves and restore overwritten files on failure."""
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from .relora_artifacts import file_digest, resolve_base


def bundle_path(adapter):
    path = Path(adapter)
    return path.with_name(path.stem + "_relora_bundle.json")


def _leaf(name):
    if (not isinstance(name, str) or not name or name in {".", ".."}
            or any(character in name for character in "/\\:") or ".." in name):
        raise ValueError("Iris ReLoRA bundle members must be sibling files")
    return name


def _required(adapter, ema, repa):
    stem = Path(adapter).stem
    files = {stem + ".safetensors", stem + "_relora_base.safetensors",
             stem + "_state.json", stem + "_optimizer.pt"}
    if repa:
        files.add(stem + ".repa.safetensors")
    if ema:
        run, step = stem.rsplit("_step_", 1)
        ema_stem = run + "_ema_step_" + step
        files.update({stem + "_ema_state.pt", ema_stem + ".safetensors",
                      ema_stem + "_relora_base.safetensors"})
        if repa:
            files.add(ema_stem + ".repa.safetensors")
    return files


def read_manifest(adapter):
    path = bundle_path(adapter)
    if path.resolve() != path.parent.resolve() / path.name:
        raise ValueError("Iris ReLoRA manifest escapes its directory")
    if not path.is_file():
        raise ValueError("Iris ReLoRA resume requires a complete bundle manifest")
    record = json.loads(path.read_text(encoding="utf-8"))
    return _validate_record(adapter, record)


def _validate_record(adapter, record):
    if (not isinstance(record, dict)
            or set(record) != {"schema_version", "step", "epoch", "ema", "repa", "files"}
            or type(record["schema_version"]) is not int or record["schema_version"] != 1
            or any(type(record[key]) is not int or record[key] < 0 for key in ("step", "epoch"))
            or any(type(record[key]) is not bool for key in ("ema", "repa"))
            or not isinstance(record["files"], dict) or not record["files"]):
        raise ValueError("Invalid Iris ReLoRA bundle manifest")
    for name, digest in record["files"].items():
        _leaf(name)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid Iris ReLoRA bundle digest")
    required = _required(adapter, record["ema"], record["repa"])
    if not set(record["files"]).issubset(required | {Path(adapter).stem + "_gradients.pt"}):
        raise ValueError("Unexpected Iris ReLoRA bundle member")
    if not required.issubset(record["files"]):
        raise ValueError("Iris ReLoRA bundle is missing required members")
    return record


def validate_bundle(adapter):
    from safetensors import safe_open
    adapter = Path(adapter)
    record = read_manifest(adapter)
    parent = adapter.parent.resolve()
    for name, expected in record["files"].items():
        member = adapter.parent / name
        if member.resolve().parent != parent:
            raise ValueError("Iris ReLoRA bundle member escapes its directory")
        if not member.is_file() or file_digest(member) != expected:
            raise ValueError(f"Iris ReLoRA bundle member missing or SHA-256 mismatch: {name}")
    with safe_open(str(adapter), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    if metadata.get("step") != str(record["step"]) or metadata.get("epoch") != str(record["epoch"]):
        raise ValueError("Iris ReLoRA bundle counters disagree with the adapter")
    resolve_base(adapter, metadata)
    state = json.loads(adapter.with_name(adapter.stem + "_state.json").read_text(encoding="utf-8"))
    if (not isinstance(state, dict)
            or any(type(state.get(key)) is not int for key in ("global_step", "epoch"))
            or state["global_step"] != record["step"] or state["epoch"] != record["epoch"]):
        raise ValueError("Iris ReLoRA bundle counters disagree with training state")
    return record


def _publish(staged_adapter, directory, backup):
    record = validate_bundle(staged_adapter)
    manifest = bundle_path(staged_adapter).name
    names = sorted(record["files"]) + [manifest]
    old_manifest = directory / manifest
    stale = set(read_manifest(directory / staged_adapter.name)["files"]) if old_manifest.is_file() else set()
    old_names = [manifest] + sorted((set(names) | stale) - {manifest})
    originals = {}
    for name in old_names:
        target = directory / _leaf(name)
        if target.exists():
            _sibling(target, directory)
            originals[name] = file_digest(target)
    _write_journal(backup.parent, staged_adapter.name, previous=read_manifest(directory / staged_adapter.name)
                   if old_manifest.is_file() else None, following=record, originals=originals)
    moved, installed = [], []
    try:
        for name in old_names:
            target = directory / _leaf(name)
            if target.exists():
                if not target.is_file() or target.resolve().parent != directory.resolve():
                    raise ValueError("Iris ReLoRA bundle target is not a sibling file")
                os.replace(target, backup / name)
                moved.append(name)
        for name in names:
            os.replace(staged_adapter.parent / name, directory / name)
            installed.append(name)
    except BaseException:
        try:
            for name in reversed(installed):
                (directory / name).unlink()
            for name in reversed(moved):
                os.replace(backup / name, directory / name)
        except BaseException as rollback_error:
            raise RuntimeError(f"Iris ReLoRA rollback failed; recovery files retained at {backup}") from rollback_error
        raise


def save_bundle(trainer, step, epoch, batch_idx, multi_noise_timesteps, save_kind):
    from core.training.base_trainer import CHECKPOINT_BUNDLE_STAGES
    directory = Path(trainer.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    recover_transactions(directory, require_quiescent=True)
    transaction = Path(tempfile.mkdtemp(prefix=f".iris-relora-save-{os.getpid()}-", dir=directory))
    staged, backup = transaction / "new", transaction / "old"
    staged.mkdir(); backup.mkdir()
    try:
        _write_journal(transaction, f"{trainer.run_name}_step_{step:06d}.safetensors")
    except BaseException:
        if transaction.resolve().parent != directory.resolve():
            raise ValueError("Iris ReLoRA transaction escaped its output directory")
        shutil.rmtree(transaction)
        raise
    previous_kind = getattr(trainer, "_checkpoint_save_kind", None)
    published = False
    try:
        if trainer.run_id is not None:
            trainer._log_metrics_to_db(step=step, force_flush=True)
        trainer._flush_layer_offload_conductors()
        trainer.output_dir = staged
        trainer._checkpoint_save_kind = save_kind
        try:
            trainer.save_checkpoint(step, epoch)
            trainer.save_training_state(step, epoch, batch_idx, multi_noise_timesteps)
            trainer.save_optimizer_state(step)
            trainer.save_ema_state(step)
            trainer._save_ema_checkpoint(step, epoch)
        finally:
            trainer.output_dir = directory
            if previous_kind is None:
                del trainer._checkpoint_save_kind
            else:
                trainer._checkpoint_save_kind = previous_kind
        adapter = staged / f"{trainer.run_name}_step_{step:06d}.safetensors"
        if any(not member.is_file() for member in staged.iterdir()):
            raise ValueError("Iris ReLoRA bundle requires file-based sidecars")
        record = {"schema_version":1, "step":int(step), "epoch":int(epoch),
                  "ema":bool(getattr(trainer, "use_ema", False)),
                  "repa":bool(getattr(trainer, "repa_enable", False)),
                  "files":{member.name:file_digest(member) for member in staged.iterdir()}}
        bundle_path(adapter).write_text(json.dumps(record, sort_keys=True, indent=2), encoding="utf-8")
        before = set(directory.iterdir()) - {directory / adapter.name}
        _publish(adapter, directory, backup)
        published = True
        trainer._begin_checkpoint_bundle(step)
        for stage in CHECKPOINT_BUNDLE_STAGES:
            trainer._note_checkpoint_bundle_stage(step, stage)
        trainer._last_periodic_checkpoint_step = step
        trainer._iris_relora_rollback_step = None
        trainer._record_checkpoint_db_row(step=step, epoch=epoch, before_entries=before)
    except BaseException:
        trainer._iris_relora_rollback_step = step
        journal = transaction / "transaction.json"
        try:
            record = json.loads(journal.read_text(encoding="utf-8"))
            record["phase"] = "failed"
            _write_json(journal, record)
        except OSError:
            pass
        raise
    finally:
        # Preserve backups if restoring them failed.
        if published or not any(backup.iterdir()):
            if transaction.resolve().parent != directory.resolve():
                raise ValueError("Iris ReLoRA transaction escaped its output directory")
            shutil.rmtree(transaction)


def _sibling(path, directory):
    if not path.is_file() or path.is_symlink() or path.resolve() != directory.resolve() / path.name:
        raise ValueError(f"Iris ReLoRA recovery member is not a sibling file: {path.name}")


def _write_json(path, record):
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(record, stream, sort_keys=True, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_journal(transaction, adapter, *, previous=None, following=None, originals=None):
    _write_json(transaction / "transaction.json", {"schema_version":1, "pid":os.getpid(),
        "phase":"writing", "adapter":_leaf(adapter), "previous":previous,
        "next":following, "original_files":originals or {}})


def _process_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return ctypes.get_last_error() != 87
    try:
        code = wintypes.DWORD()
        return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
    finally:
        kernel.CloseHandle(handle)


def _read_journal(transaction):
    path = transaction / "transaction.json"
    _sibling(path, transaction)
    record = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or set(record) != {"schema_version", "pid", "phase", "adapter", "previous", "next", "original_files"}
            or type(record["schema_version"]) is not int or record["schema_version"] != 1
            or type(record["pid"]) is not int or record["pid"] <= 0
            or not isinstance(record["phase"], str) or record["phase"] not in {"writing", "failed"}
            or not isinstance(record["original_files"], dict)):
        raise ValueError("Invalid Iris ReLoRA transaction journal")
    adapter = _leaf(record["adapter"])
    if not re.fullmatch(r".+_step_[0-9]+\.safetensors", adapter):
        raise ValueError("Invalid Iris ReLoRA transaction adapter")
    previous, following = record["previous"], record["next"]
    for manifest in (previous, following):
        if manifest is not None:
            _validate_record(adapter, manifest)
    allowed = {bundle_path(adapter).name}
    for manifest in (previous, following):
        if manifest is not None:
            allowed.update(manifest["files"])
    for name, digest in record["original_files"].items():
        _leaf(name)
        if name not in allowed or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid Iris ReLoRA transaction originals")
    if (previous is not None) != (bundle_path(adapter).name in record["original_files"]):
        raise ValueError("Iris ReLoRA transaction lost its original manifest identity")
    if following is None and (previous is not None or record["original_files"]):
        raise ValueError("Iris ReLoRA transaction has originals without a publication plan")
    return record


def _recover_transaction(directory, transaction, journal):
    adapter = directory / journal["adapter"]
    marker = bundle_path(adapter)
    staged, backup = transaction / "new", transaction / "old"
    for child in (staged, backup):
        if not child.is_dir() or child.resolve() != transaction.resolve() / child.name:
            raise ValueError("Iris ReLoRA recovery directory escapes its transaction")
    allowed = _required(adapter, True, True) | {adapter.stem + "_gradients.pt", marker.name}
    for child in (staged, backup):
        for path in child.iterdir():
            _sibling(path, child)
            if path.name not in allowed and path.name.removesuffix(".tmp") not in allowed:
                raise ValueError("Unexpected Iris ReLoRA recovery file")
    if any(path.name not in {"new", "old", "transaction.json", "transaction.json.tmp"} for path in transaction.iterdir()):
        raise ValueError("Unexpected Iris ReLoRA transaction file")
    following, previous = journal["next"], journal["previous"]
    if following is not None and marker.is_file():
        current = read_manifest(adapter)
        if current == following:
            validate_bundle(adapter)
            return "kept_new"
        if current != previous:
            raise ValueError("Iris ReLoRA recovery found a changed manifest")
    originals = journal["original_files"]
    planned = dict(following["files"]) if following is not None else {}
    sources = {}
    for name, digest in originals.items():
        target, saved = directory / name, backup / name
        if target.exists():
            _sibling(target, directory)
            actual = file_digest(target)
            if actual not in {digest, planned.get(name)}:
                raise ValueError(f"Iris ReLoRA recovery found changed bytes: {name}")
        if saved.is_file():
            _sibling(saved, backup)
            if file_digest(saved) != digest:
                raise ValueError(f"Iris ReLoRA recovery backup SHA-256 mismatch: {name}")
            sources[name] = saved
        elif target.is_file() and file_digest(target) == digest:
            sources[name] = target
        else:
            raise ValueError(f"Iris ReLoRA recovery original is missing: {name}")
    extras = []
    for name, digest in planned.items():
        target = directory / name
        if name not in originals and target.exists():
            _sibling(target, directory)
            if file_digest(target) != digest:
                raise ValueError(f"Iris ReLoRA recovery found changed new bytes: {name}")
            extras.append(target)
    if following is None and any(backup.iterdir()):
        raise ValueError("Iris ReLoRA unstaged transaction contains backups")
    # Restore the old commit marker last.
    for name in sorted(sources, key=lambda name: name == marker.name):
        source = sources[name]
        if source.parent == backup:
            os.replace(source, directory / name)
    for target in extras:
        target.unlink()
    if previous is not None:
        validate_bundle(adapter)
    elif following is not None:
        marker.unlink(missing_ok=True)
    return "restored_old" if originals else "discarded_staging"


def recover_transactions(directory, *, require_quiescent=False):
    directory = Path(directory)
    recovered = []
    for transaction in sorted(directory.glob(".iris-relora-save-*")):
        if not transaction.is_dir() or transaction.resolve() != directory.resolve() / transaction.name:
            raise ValueError("Iris ReLoRA transaction escapes its output directory")
        if not (transaction / "transaction.json").is_file():
            match = re.fullmatch(r"\.iris-relora-save-([0-9]+)-.+", transaction.name)
            if match is None:
                raise ValueError("Iris ReLoRA transaction has no journal")
            if _process_alive(int(match.group(1))):
                if require_quiescent:
                    raise ValueError("Iris ReLoRA output contains an active save transaction")
                continue
            children = {path.name for path in transaction.iterdir()}
            if not children.issubset({"new", "old", "transaction.json.tmp"}):
                raise ValueError("Iris ReLoRA unjournaled transaction has unknown files")
            temporary = transaction / "transaction.json.tmp"
            if temporary.exists():
                _sibling(temporary, transaction)
            for name in ("new", "old"):
                child = transaction / name
                if child.exists() and (not child.is_dir() or child.resolve() != transaction.resolve() / child.name or any(child.iterdir())):
                    raise ValueError("Iris ReLoRA unjournaled transaction contains saved files")
            if transaction.resolve().parent != directory.resolve():
                raise ValueError("Iris ReLoRA unjournaled transaction escaped")
            shutil.rmtree(transaction)
            recovered.append({"adapter":None, "outcome":"discarded_unjournaled"})
            continue
        journal = _read_journal(transaction)
        if journal["phase"] == "writing" and _process_alive(journal["pid"]):
            if require_quiescent:
                raise ValueError("Iris ReLoRA output contains an active save transaction")
            continue
        outcome = _recover_transaction(directory, transaction, journal)
        if transaction.resolve().parent != directory.resolve():
            raise ValueError("Iris ReLoRA transaction escaped during recovery")
        shutil.rmtree(transaction)
        recovered.append({"adapter":journal["adapter"], "outcome":outcome})
    return recovered


def export_bundle(adapter, archive):
    """Export a verified snapshot; never publish mismatched member bytes."""
    from hashlib import sha256
    from zipfile import ZipFile, ZIP_STORED
    adapter = Path(adapter)
    marker = bundle_path(adapter)
    raw = marker.read_bytes()
    record = validate_bundle(adapter)
    if json.loads(raw) != record:
        raise ValueError("Iris ReLoRA manifest changed during export")
    with ZipFile(archive, "w", compression=ZIP_STORED, allowZip64=True) as output:
        for name, expected in sorted(record["files"].items()):
            member = adapter.parent / name
            _sibling(member, adapter.parent)
            digest = sha256()
            with member.open("rb") as source, output.open(name, "w", force_zip64=True) as target:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
                    target.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Iris ReLoRA member changed during export: {name}")
        if marker.read_bytes() != raw:
            raise ValueError("Iris ReLoRA manifest changed during export")
        output.writestr(marker.name, raw)
    return Path(archive)
