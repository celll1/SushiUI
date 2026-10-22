"""Merged Iris base companions for ReLoRA adapter artifacts."""
from contextlib import contextmanager, ExitStack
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


def bundled_decoder(trainer):
    encoder=getattr(trainer,"iris_3b_encoder",None)
    from .training_references import reference_capable
    if (reference_capable(encoder) or any(name.startswith("lora_te1_") for name in getattr(trainer,"lora_layers",{}))
            or getattr(encoder,"_iris_decoder_checkpoint_identity",None)):
        return encoder.decoder
    return None


def write_base(trainer,adapter_path,step,epoch):
    from .loader import save_model
    from .training_references import reference_capable
    from .training_quantization import packed_contract
    if packed_contract(trainer.transformer) is not None:
        raise ValueError("Iris ReLoRA base export requires a floating model")
    path=Path(adapter_path)
    companion=path.with_name(path.stem+"_relora_base.safetensors")
    temporary=companion.with_name(companion.name+".tmp")
    count=int(trainer.merge_count)-int("_premerge_" in path.stem)
    if count<0:raise ValueError("Iris ReLoRA completed merge count is negative")
    try:
        source_decoder=bundled_decoder(trainer)
        reference_encoder=trainer.iris_3b_encoder if reference_capable(trainer.iris_3b_encoder) else None
        with ExitStack() as stack:
            base = stack.enter_context(native_base(trainer.transformer))
            text_decoder = None
            if source_decoder is not None:
                from .text_artifacts import decoder_artifact
                decoder = stack.enter_context(native_base(source_decoder))
                if reference_encoder is None:
                    text_decoder = decoder_artifact(decoder)
            save_model(base,trainer.iris_3b_config,temporary,text_decoder=text_decoder,reference_encoder=reference_encoder,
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


def resume_base(trainer):
    if not any(cls.__name__=="ReLoRATrainer" for cls in type(trainer).__mro__):
        return trainer.model_path
    requested=getattr(trainer,"resume_from_checkpoint",None)
    if not requested:return trainer.model_path
    from core.training.lora_trainer import resolve_lora_resume_checkpoint
    from core.models.common.single_file_format import read_metadata
    from .loader import inspect_package
    from .relora_bundle import recover_transactions
    recover_transactions(trainer.output_dir, require_quiescent=True)
    if str(requested).lower() != "latest":
        parents = {(Path(trainer.output_dir) / requested).parent, Path(requested).parent}
        for parent in parents:
            if parent != Path(".") and parent.resolve() != Path(trainer.output_dir).resolve():
                recover_transactions(parent, require_quiescent=True)
    checkpoint=resolve_lora_resume_checkpoint(trainer,requested)
    if checkpoint is None:return trainer.model_path
    metadata=read_metadata(str(checkpoint))
    from .relora_bundle import validate_bundle
    validate_bundle(checkpoint)
    companion=resolve_base(checkpoint,metadata)
    state_path=checkpoint.with_name(checkpoint.stem+"_state.json")
    if not state_path.is_file():raise ValueError("Iris ReLoRA resume requires its training state")
    state=json.loads(state_path.read_text(encoding="utf-8"))
    decode_rng_state(state, trainer.device)
    count=state.get("merge_count",0)
    if type(count) is not int or count<0:raise ValueError("Invalid Iris ReLoRA resume merge count")
    if companion is None:
        if count:raise ValueError("Iris ReLoRA resume is missing its merged base record")
        return trainer.model_path
    record=json.loads(metadata[META_BASE])
    if count!=record["completed_merges"] or state.get("global_step")!=record["step"]:
        raise ValueError("Iris ReLoRA training state disagrees with the merged base")
    original=inspect_package(trainer.model_path)[0]
    restored=inspect_package(companion)[0]
    from dataclasses import asdict
    if asdict(original.model)!=asdict(restored.model):
        raise ValueError("Iris ReLoRA resume base architecture differs from the selected model")
    reset=state.get("relora_optimizer_reset")
    if reset is not None:
        if (not isinstance(reset,dict) or set(reset)!={"step","strategy"}
                or type(reset["step"]) is not int or not 0<=reset["step"]<=record["step"]
                or reset["strategy"] not in {"full_reset","magnitude_pruning","random_pruning"}):
            raise ValueError("Invalid Iris ReLoRA optimizer reset record")
        if reset["strategy"]=="full_reset" and reset["step"]==record["step"]:
            trainer._iris_relora_empty_reset_step=record["step"]
    trainer._iris_relora_resume_checkpoint=str(checkpoint)
    trainer._iris_relora_resume_base=str(companion)
    return str(companion)


def validate_model_base(model,path,metadata):
    if META_BASE not in metadata:return
    resolve_base(path,metadata)
    required=json.loads(metadata[META_BASE])["sha256"]
    if getattr(model,"_iris_relora_base_sha256",None)!=required:
        raise ValueError("Iris ReLoRA adapter requires its recorded merged base checkpoint")


def decode_rng_state(state, device):
    import torch
    saved = state.get("relora_rng_state")
    if saved is None:
        raise ValueError("Iris ReLoRA resume requires its step RNG state")
    if not isinstance(saved, dict) or set(saved) != {"cpu", "cuda"}:
        raise ValueError("Invalid Iris ReLoRA RNG state")

    def tensor(values):
        if (not isinstance(values, list) or not values
                or any(type(value) is not int or not 0 <= value <= 255 for value in values)):
            raise ValueError("Invalid Iris ReLoRA RNG bytes")
        return torch.tensor(values, dtype=torch.uint8)

    cpu = tensor(saved["cpu"])
    cuda = tensor(saved["cuda"]) if saved["cuda"] is not None else None
    if cpu.numel() != torch.random.get_rng_state().numel():
        raise ValueError("Incompatible Iris ReLoRA CPU RNG state")
    probe = torch.Generator(device="cpu")
    try:
        probe.set_state(cpu)
    except RuntimeError as error:
        raise ValueError("Invalid Iris ReLoRA CPU RNG state") from error
    if torch.device(device).type == "cuda" and cuda is None:
        raise ValueError("Iris ReLoRA CUDA RNG state is missing")
    return cpu, cuda


@contextmanager
def resume_identity(trainer, step):
    """Read source companions without renaming the continued run."""
    checkpoint = getattr(trainer, "_iris_relora_resume_checkpoint", None)
    if not getattr(trainer, "is_iris_3b", False) or checkpoint is None:
        yield
        return
    path = Path(checkpoint)
    run, saved_step = path.stem.rsplit("_step_", 1)
    if step != int(saved_step):
        yield
        return
    directory, name = trainer.output_dir, trainer.run_name
    try:
        trainer.output_dir, trainer.run_name = path.parent, run
        yield
    finally:
        trainer.output_dir, trainer.run_name = directory, name
