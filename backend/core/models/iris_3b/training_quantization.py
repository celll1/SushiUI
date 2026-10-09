"""Iris frozen packed-base function contract for training and generation."""
from contextlib import contextmanager
import json

BASE_FORWARD="iris_dequant_autograd_v1"


def packed_contract(model):
    from core.models.ideogram4.vendor.int8_linear import Int8Linear
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    counts={"int8":0,"fp8":0,"int8_convrot":0}
    dtypes=set()
    for module in model.modules():
        if isinstance(module,ConvRotInt8Linear):kind="int8_convrot"
        elif isinstance(module,Int8Linear):kind="int8"
        elif isinstance(module,Fp8Linear):kind="fp8"
        else:continue
        counts[kind]+=1;dtypes.add(str(module.compute_dtype).removeprefix("torch."))
    if not sum(counts.values()):return None
    if len(dtypes)!=1:raise ValueError("Iris packed base requires one compute dtype")
    return {"execution":BASE_FORWARD,"formats":counts,"compute_dtype":dtypes.pop()}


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
