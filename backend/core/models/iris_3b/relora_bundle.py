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
    if path.resolve().parent != path.parent.resolve():
        raise ValueError("Iris ReLoRA manifest escapes its directory")
    if not path.is_file():
        raise ValueError("Iris ReLoRA resume requires a complete bundle manifest")
    record = json.loads(path.read_text(encoding="utf-8"))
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
    transaction = Path(tempfile.mkdtemp(prefix=".iris-relora-save-", dir=directory))
    staged, backup = transaction / "new", transaction / "old"
    staged.mkdir(); backup.mkdir()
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
        raise
    finally:
        # Preserve backups if restoring them failed.
        if published or not any(backup.iterdir()):
            if transaction.resolve().parent != directory.resolve():
                raise ValueError("Iris ReLoRA transaction escaped its output directory")
            shutil.rmtree(transaction)
