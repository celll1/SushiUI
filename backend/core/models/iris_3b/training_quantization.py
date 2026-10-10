"""Iris frozen packed-base function contract for training and generation."""
from contextlib import contextmanager
import json
from api.param_defaults import TRAINING_DEFAULTS

BASE_FORWARD="iris_dequant_autograd_v1"


def packed_contract(model):
    from core.models.ideogram4.vendor.int8_linear import Int8Linear
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    counts={"int8":0,"fp8":0,"int8_convrot":0}
    dtypes=set();fp8_storage=set()
    for module in model.modules():
        if isinstance(module,ConvRotInt8Linear):kind="int8_convrot"
        elif isinstance(module,Int8Linear):kind="int8"
        elif isinstance(module,Fp8Linear):kind="fp8"
        else:continue
        if isinstance(module,Fp8Linear):fp8_storage.add(str(module.weight.dtype).removeprefix("torch."))
        counts[kind]+=1;dtypes.add(str(module.compute_dtype).removeprefix("torch."))
    if not sum(counts.values()):return None
    if len(dtypes)!=1:raise ValueError("Iris packed base requires one compute dtype")
    result={"execution":BASE_FORWARD,"formats":counts,"compute_dtype":dtypes.pop()}
    if "float8_e5m2" in fp8_storage:
        result["fp8_storage_dtypes"]=sorted(fp8_storage)
        result["execution"]="iris_dequant_autograd_v2_fp32_e5_scales"
    return result


def pin_dequantized(model):
    from core.models.ideogram4.vendor.int8_linear import Int8Linear
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    snapshots=[]
    for module in model.modules():
        flags={}
        if isinstance(module,Int8Linear):flags['_allow_int8_mm']=False
        if isinstance(module,Fp8Linear):flags['_allow_scaled_mm']=False
        if isinstance(module,ConvRotInt8Linear):flags['_force_dequant']=True
        if not flags:continue
        snapshots.append((module,{key:getattr(module,key) for key in flags}))
        for key,value in flags.items():setattr(module,key,value)
    return snapshots


def checkpoint_metadata(owner):
    value=getattr(owner,"iris_packed_base_training",None)
    return {} if value is None else {"iris_packed_base_training":json.dumps(value,sort_keys=True)}


def validate_resume(owner,metadata):
    expected=checkpoint_metadata(owner).get("iris_packed_base_training")
    actual=metadata.get("iris_packed_base_training")
    if (actual is None)!=(expected is None) or (actual is not None and json.loads(actual)!=json.loads(expected)):
        raise ValueError("Iris adapter resume packed-base function does not match this run")


@contextmanager
def generation_policy(model,files):
    actual=packed_contract(model)
    for file in files:
        raw=file.metadata.get("iris_packed_base_training")
        if raw is not None and json.loads(raw)!=actual:
            raise ValueError("Iris adapter requires its saved packed-base function, formats and compute dtype")
    snapshots=pin_dequantized(model) if any('iris_packed_base_training' in file.metadata for file in files) else []
    try:yield
    finally:
        for module,flags in snapshots:
            for key,value in flags.items():setattr(module,key,value)



def resolve_fp8_base_dtype(options):
    value=options.get("fp8_base_dtype",TRAINING_DEFAULTS["fp8_base_dtype"])
    if value is None or value=="":return None
    if value not in ("fp8_e4m3fn","fp8_e5m2") or not isinstance(value,str):
        raise ValueError("Iris fp8_base_dtype requires fp8_e4m3fn, fp8_e5m2 or null")
    return value


def preflight_fp8_resume(trainer):
    selected=resolve_fp8_base_dtype(trainer.config)
    from core.training.ops.training_method import is_full_finetune
    requested=getattr(trainer,"resume_from_checkpoint",None)
    if selected is None or not requested or is_full_finetune(trainer):return
    from core.training.lora_trainer import resolve_lora_resume_checkpoint
    from core.models.common.single_file_format import read_metadata
    checkpoint=resolve_lora_resume_checkpoint(trainer,requested)
    if checkpoint is None:return
    raw=read_metadata(str(checkpoint)).get("iris_packed_base_training")
    required=json.loads(raw) if raw is not None else None
    if not isinstance(required,dict) or not isinstance(required.get("formats"),dict):
        raise ValueError("Iris adapter resume packed-base function does not match this run")
    formats=required['formats']
    storage=required.get('fp8_storage_dtypes',['float8_e4m3fn'])
    expected='float8_e4m3fn' if selected=='fp8_e4m3fn' else 'float8_e5m2'
    if (not formats.get('fp8') or formats.get('int8') or formats.get('int8_convrot')
            or storage!=[expected] or required.get('compute_dtype')!=str(trainer.weight_dtype).removeprefix('torch.')):
        raise ValueError("Iris adapter resume packed-base function does not match this run")


def _same_packed_artifact(left,right):
    import torch
    from safetensors import safe_open
    with safe_open(str(left),framework="pt",device="cpu") as a, safe_open(str(right),framework="pt",device="cpu") as b:
        if a.metadata()!=b.metadata() or set(a.keys())!=set(b.keys()):return False
        for key in a.keys():
            x,y=a.get_tensor(key),b.get_tensor(key)
            if x.dtype!=y.dtype or x.shape!=y.shape or not torch.equal(x.view(torch.uint8),y.view(torch.uint8)):
                return False
    return True


def apply_fp8_training_base(trainer,model,cfg):
    selected=resolve_fp8_base_dtype(trainer.config)
    if selected is None:return
    from core.training.ops.training_method import is_full_finetune
    if is_full_finetune(trainer):
        from core.training.training_events import emit_training_warning
        emit_training_warning("Iris fp8_base_dtype is unused in full-parameter training; the base stays floating.",
            code="fp8_base_dtype_ignored",prefix=trainer.log_prefix)
        return
    import torch
    target=torch.float8_e4m3fn if selected=="fp8_e4m3fn" else torch.float8_e5m2
    actual=packed_contract(model)
    if actual is not None:
        from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
        storages={module.weight.dtype for module in model.modules() if isinstance(module,Fp8Linear)}
        if actual['formats']['int8'] or actual['formats']['int8_convrot'] or storages!={target}:
            raise ValueError("Iris fp8_base_dtype conflicts with the existing packed base")
        trainer.iris_runtime_fp8_base_path=str(trainer.model_path)
        return
    from .quantization import convert_model
    report=convert_model(model,"fp8" if selected=="fp8_e4m3fn" else "fp8_e5m2")
    if not report['converted']:raise ValueError("Iris FP8 conversion found no aligned Linear slots")
    from .loader import save_model
    from .relora_artifacts import file_digest
    from pathlib import Path
    output=Path(trainer.output_dir);output.mkdir(parents=True,exist_ok=True)
    path=output/f"iris_{selected}_base.safetensors"
    temporary=path.with_name('.'+path.name+'.tmp')
    try:
        size=sum(value.numel()*value.element_size() for value in model.state_dict().values())
        save_model(model,cfg,temporary,max_shard_bytes=max(1,size))
        if path.exists():
            if file_digest(path)!=file_digest(temporary) and not _same_packed_artifact(path,temporary):
                raise ValueError("Iris FP8 base already exists with different weights; use a fresh output directory")
        else:temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)
    trainer.iris_runtime_fp8_base_path=str(path.resolve())
    print(f"{trainer.log_prefix} Iris {selected}: {report['converted']} packed Linear slots; generation base: {path}")
