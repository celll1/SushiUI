"""Publish fitted Iris modules while copying native weight payload bytes."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from safetensors import safe_open
import torch

from .initialized_export import validate_output_name
from .fitting import InitializationCancelled, state_digest
from .provenance import checkpoint_metadata as initialization_metadata, validate_record
from .spec import checkpoint_metadata, read_checkpoint_metadata, _unique_object

_DTYPES = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}


def export_initialized_iris(model,cfg,source,output_name,*,cancelled=None):
    from core.models.iris_3b.loader import inspect_package,configuration
    from core.models.iris_3b.residual_unet import validate_topology_identity
    from core.rewiring.artifacts import read_artifact_declarations
    source=Path(source).resolve(strict=True)
    if not source.is_file() or source.suffix.lower()!=".safetensors":
        raise ValueError("Iris initialized export requires a standalone native weight file")
    inspected,weights,prefixed=inspect_package(source)
    if weights.resolve()!=source or inspected.model!=cfg.model:
        raise ValueError("Iris initialization source/configuration mismatch")
    topology,lineage=read_artifact_declarations(source)
    if topology is not None or lineage is not None:
        raise ValueError("Iris initialization requires a native source without U-Net lineage")
    validate_output_name(output_name)
    output=source.parent/output_name
    if output.exists() or output.is_symlink():
        raise FileExistsError("Initialized export never overwrites an existing file")
    spec=validate_topology_identity(getattr(model,"_residual_unet_spec",None),cfg.model)
    record=validate_record(getattr(model,"_hybrid_initialization",None),spec)
    modules=getattr(model,"rewiring_modules",None)
    if modules is None or modules.declaration!=spec:
        raise ValueError("Initialized export requires matching fitted Iris modules")
    state={name:value.detach().cpu().contiguous().clone() for name,value in modules.state_dict().items()}
    if state_digest(state)!=record["initialized_weights_sha256"]:
        raise ValueError("Initialized Iris module weights changed after fitting")
    if any(value.dtype not in _DTYPES or not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Initialized modules require finite floating weights")
    source_prefix="transformer." if prefixed else ""

    def check_cancel():
        if cancelled is not None and cancelled():
            raise InitializationCancelled("Initialized model export cancelled")

    temporary = None
    try:
        check_cancel()
        with source.open("rb") as stream:
            before = os.fstat(stream.fileno())
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError("Truncated native safetensors header")
            length = struct.unpack("<Q", prefix)[0]
            if not 0 < length <= 16*1024*1024:
                raise ValueError("Invalid native safetensors header length")
            raw_header = stream.read(length)
            header = json.loads(raw_header, object_pairs_hook=_unique_object)
            with safe_open(str(source), framework="pt", device="cpu") as handle:
                metadata = handle.metadata() or {}
                keys = set(handle.keys())
            if read_checkpoint_metadata(metadata) is not None:
                raise ValueError("Native source topology changed during initialization export")
            tensor_prefix = "transformer."
            native_keys = set(model.state_dict())-{ "rewiring_modules."+name for name in state }
            expected_keys = {source_prefix+name for name in native_keys}
            if keys != expected_keys:
                raise ValueError("Iris native tensor layout differs from the initialization source")
            if not prefixed:
                header = {(key if key=="__metadata__" else tensor_prefix+key):value for key,value in header.items()}
            metadata = deepcopy(metadata)
            metadata.update(checkpoint_metadata(spec))
            metadata.update(initialization_metadata(record, spec))
            metadata.update(model_type="iris_3b", format="pt", has_text_encoder="false", has_vae="false")
            metadata["iris_3b_config"] = json.dumps(configuration(cfg))
            header["__metadata__"] = metadata
            body_length = before.st_size-8-length
            offset = body_length
            encoded_tensors = []
            for name, value in sorted(state.items()):
                payload = value.reshape(-1).view(torch.uint8).numpy().tobytes()
                key = tensor_prefix+"rewiring_modules."+name
                header[key] = dict(dtype=_DTYPES[value.dtype], shape=list(value.shape),
                                   data_offsets=[offset, offset+len(payload)])
                encoded_tensors.append(payload)
                offset += len(payload)
            encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            encoded += b" "*(-len(encoded)%8)
            if len(encoded) > 16*1024*1024:
                raise ValueError("Initialized safetensors header exceeds size limit")
            source_hash = hashlib.sha256(prefix+raw_header)
            with tempfile.NamedTemporaryFile(dir=source.parent, prefix=".sushi-hybrid-", suffix=".tmp",
                                             delete=False) as target:
                temporary = Path(target.name)
                target.write(struct.pack("<Q", len(encoded)))
                target.write(encoded)
                while chunk := stream.read(8*1024*1024):
                    check_cancel()
                    source_hash.update(chunk)
                    target.write(chunk)
                for payload in encoded_tensors:
                    check_cancel()
                    target.write(payload)
                target.flush()
                os.fsync(target.fileno())
            after = os.fstat(stream.fileno())
            identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if identity(before) != identity(after) or identity(before) != identity(source.stat()):
                raise ValueError("Native source changed during initialization export")
            if source_hash.hexdigest() != record["source_sha256"]:
                raise ValueError("Native source checksum differs from initialization provenance")
        with safe_open(str(temporary), framework="pt", device="cpu") as handle:
            if read_checkpoint_metadata(handle.metadata() or {}) != spec:
                raise ValueError("Initialized export topology verification failed")
            for name, value in state.items():
                if not torch.equal(handle.get_tensor(tensor_prefix+"rewiring_modules."+name), value):
                    raise ValueError("Initialized export module verification failed")
        check_cancel()
        os.link(temporary, output)
        return {"model_path": str(output), "initialization": deepcopy(record)}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
