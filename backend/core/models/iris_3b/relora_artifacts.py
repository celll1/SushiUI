"""Merged Iris base companions for ReLoRA adapter artifacts."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re

META_BASE="iris_relora_base"


def file_digest(path):
    digest=sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def native_base(model):
    from .lora import iter_lora_slots
    from core.adapters import is_adapter_covered
    restored=[]
    try:
        for parent,attribute,_ in list(iter_lora_slots(model)):
            layer=getattr(parent,attribute)
            if not is_adapter_covered(layer):continue
            if getattr(layer,"ADAPTER_ALGORITHM",None)!="lora" or hasattr(layer,"dora_scale"):
                raise ValueError("Iris ReLoRA base export requires ordinary LoRA targets")
            original=getattr(layer,"original_module",None)
            if original is None:raise ValueError("Iris ReLoRA target has no original module")
            restored.append((parent,attribute,layer))
            setattr(parent,attribute,original)
        yield model
    finally:
        for parent,attribute,layer in reversed(restored):setattr(parent,attribute,layer)


def write_base(trainer,adapter_path,step,epoch):
    from .loader import save_model
    from .training_quantization import packed_contract
    if packed_contract(trainer.transformer) is not None:
        raise ValueError("Iris ReLoRA base export requires a floating model")
    path=Path(adapter_path)
    companion=path.with_name(path.stem+"_relora_base.safetensors")
    temporary=companion.with_name(companion.name+".tmp")
    count=int(trainer.merge_count)-int("_premerge_" in path.stem)
    if count<0:raise ValueError("Iris ReLoRA completed merge count is negative")
    try:
        with native_base(trainer.transformer) as base:
            save_model(base,trainer.iris_3b_config,temporary,
                extra_metadata={"iris_relora_completed_merges":str(count),
                                "step":str(step),"epoch":str(epoch)})
        temporary.replace(companion)
    finally:
        temporary.unlink(missing_ok=True)
    return {"schema_version":1,"file":companion.name,"sha256":file_digest(companion),
            "completed_merges":count,"step":int(step),"epoch":int(epoch)}


def resolve_base(adapter_path,metadata):
    encoded=metadata.get(META_BASE)
    if encoded is None:return None
    try:record=json.loads(encoded)
    except (TypeError,ValueError) as error:raise ValueError("Invalid Iris ReLoRA base record") from error
    fields={"schema_version","file","sha256","completed_merges","step","epoch"}
    if not isinstance(record,dict) or set(record)!=fields:
        raise ValueError("Invalid Iris ReLoRA base record fields")
    if type(record["schema_version"]) is not int or record["schema_version"]!=1:
        raise ValueError("Unsupported Iris ReLoRA base record version")
    if any(type(record[key]) is not int or record[key]<0 for key in ("completed_merges","step","epoch")):
        raise ValueError("Invalid Iris ReLoRA base counters")
    leaf=record["file"]
    if (not isinstance(leaf,str) or not leaf.endswith("_relora_base.safetensors")
            or any(value in leaf for value in ("/","\\",":",".."))):
        raise ValueError("Iris ReLoRA base reference must be a sibling filename")
    if not isinstance(record["sha256"],str) or re.fullmatch(r"[0-9a-f]{64}",record["sha256"]) is None:
        raise ValueError("Invalid Iris ReLoRA base SHA-256")
    path=Path(adapter_path).parent/leaf
    if path.resolve().parent!=Path(adapter_path).parent.resolve():
        raise ValueError("Iris ReLoRA base reference escapes its sibling directory")
    if metadata.get("step")!=str(record["step"]) or metadata.get("epoch")!=str(record["epoch"]):
        raise ValueError("Iris ReLoRA adapter counters disagree with the base reference")
    if not path.is_file():raise FileNotFoundError(f"Iris ReLoRA merged base is missing: {path}")
    if file_digest(path)!=record["sha256"]:raise ValueError("Iris ReLoRA merged base SHA-256 mismatch")
    from core.models.common.single_file_format import read_metadata
    base_metadata=read_metadata(str(path))
    if (base_metadata.get("model_type")!="iris_3b"
            or base_metadata.get("iris_relora_completed_merges")!=str(record["completed_merges"])
            or base_metadata.get("step")!=str(record["step"])
            or base_metadata.get("epoch")!=str(record["epoch"])):
        raise ValueError("Iris ReLoRA merged base metadata mismatch")
    return path
