"""Checkpoint download archives with contained paths and temporary-file cleanup."""
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_STORED

from fastapi import HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from safetensors import SafetensorError


def cleanup_archive(directory):
    directory = Path(directory)
    if (directory.resolve() != directory.absolute()
            or directory.parent.resolve() != Path(tempfile.gettempdir()).resolve()
            or not directory.name.startswith("ckpt_zip_")):
        raise ValueError("Checkpoint temporary archive escaped its owned directory")
    shutil.rmtree(directory)


def _iris_bundle_adapter(path):
    from core.models.iris_3b.relora_bundle import bundle_path
    if bundle_path(path).exists():
        return path
    if path.suffix != ".safetensors":
        return None
    from safetensors import safe_open
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
    except Exception:
        return None
    if "iris_relora_base" not in metadata:
        return None
    if "_ema_step_" in path.stem:
        run, step = path.stem.rsplit("_ema_step_", 1)
        return path.with_name(f"{run}_step_{step}.safetensors")
    return path


def checkpoint_response(output_dir, filename, *, variant="training"):
    output_dir = Path(output_dir).resolve()
    if (not filename or filename in {".", ".."}
            or any(character in filename for character in "/\\:")):
        raise HTTPException(status_code=403, detail="Invalid checkpoint filename")
    path = output_dir / filename
    if not path.exists():
        path = output_dir / "checkpoints" / filename
    path = path.resolve()
    if not path.is_relative_to(output_dir) or path == output_dir:
        raise HTTPException(status_code=403, detail="Access denied")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Checkpoint file not found")
    if not path.is_file() and not path.is_dir():
        raise HTTPException(status_code=400, detail="Not a file or directory")
    if variant == "evaluation":
        from core.models.moss_image.schedule_free_export import published
        artifact = published(path)
        if artifact is None:
            raise HTTPException(status_code=404, detail="Evaluation checkpoint not found")
        path = Path(artifact["path"]).resolve()
        if not path.is_relative_to(output_dir):
            raise HTTPException(status_code=403, detail="Access denied")
    adapter = None if path.is_dir() else _iris_bundle_adapter(path)
    if adapter is None and path.is_file():
        return FileResponse(str(path), filename=path.name, media_type="application/octet-stream")
    temporary = Path(tempfile.mkdtemp(prefix="ckpt_zip_"))
    archive = temporary / (path.name + ".zip" if path.is_dir() else path.stem + ".zip")
    try:
        if adapter is not None:
            from core.models.iris_3b.relora_bundle import export_bundle, read_manifest
            record = read_manifest(adapter)
            if path.name not in record["files"]:
                raise ValueError("Requested checkpoint is not a member of its Iris ReLoRA bundle")
            export_bundle(adapter, archive)
        else:
            with ZipFile(archive, "w", compression=ZIP_STORED, allowZip64=True) as output:
                for member in sorted(path.rglob("*")):
                    if member.is_symlink() or not member.resolve().is_relative_to(path):
                        raise HTTPException(status_code=403, detail="Checkpoint directory member escapes its directory")
                    if member.is_file():
                        output.write(member, member.relative_to(path).as_posix())
    except (ValueError, FileNotFoundError, SafetensorError) as error:
        cleanup_archive(temporary)
        raise HTTPException(status_code=409, detail=f"Checkpoint bundle is not ready: {error}") from error
    except HTTPException:
        cleanup_archive(temporary)
        raise
    except Exception as error:
        cleanup_archive(temporary)
        raise HTTPException(status_code=500, detail=f"Failed to archive checkpoint: {error}") from error
    return FileResponse(str(archive), filename=archive.name, media_type="application/zip",
                        background=BackgroundTask(cleanup_archive, temporary))
