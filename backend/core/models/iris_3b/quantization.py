"""Strict packed Linear slots with Iris shared-core reference preservation."""
import torch
from torch import nn


def replace_linear(model,path,replacement):
    original=model.get_submodule(path)
    parent,_,attribute=path.rpartition(".")
    setattr(model.get_submodule(parent),attribute,replacement)
    for module in model.modules():
        core=getattr(module,"_core",None)
        if isinstance(core,tuple) and len(core)==1 and core[0] is original:
            module._core=(replacement,)



def install_packed_runtime(model,dtype):
    from types import MethodType
    # Packed timestep MLPs have buffers, so native next(parameters()) has no dtype.
    def forward(embedder,time):
        batch=time.shape[0]
        embedding=embedder.timestep_embedding(time.reshape(-1)).to(dtype)
        return embedder.mlp(embedding).reshape(batch,1,-1)
    model.t_embedder.forward=MethodType(forward,model.t_embedder)


def _install_e5_runtime(module):
    from types import MethodType
    import torch.nn.functional as F
    def dequant(layer,x):
        # E5 row scales can underflow in FP16 before multiplication.
        weight=(layer.weight.float()*layer.weight_scale.float()[:,None]).to(x.dtype)
        bias=layer.bias.to(x.dtype) if layer.bias is not None else None
        return F.linear(x,weight,bias)
    module._dequant_forward=MethodType(dequant,module)
    module._allow_scaled_mm=False


def prepare_packed(model,state,dtype):
    from core.models.common.convrot_marker import supported_int8_convrot_marker
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear,require_convrot_int8_runtime
    from core.models.ideogram4.vendor.int8_linear import Int8Linear
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    codes={torch.int8:"I8",torch.float8_e4m3fn:"F8_E4M3",torch.float8_e5m2:"F8_E5M2",torch.float32:"F32",torch.uint8:"U8"}
    header={key:{"shape":list(value.shape),"dtype":codes.get(value.dtype,str(value.dtype))}
            for key,value in state.items()}
    markers={}
    for key,value in state.items():
        if not key.endswith(".comfy_quant"):continue
        if value.dtype!=torch.uint8 or value.ndim!=1 or not 0<value.numel()<=4096:
            raise ValueError(f"Invalid Iris ConvRot marker: {key}")
        config=supported_int8_convrot_marker(key,value,header,path="Iris checkpoint")
        if config is None:raise ValueError(f"Unsupported Iris quantization marker: {key}")
        markers[key.removesuffix(".comfy_quant")]=config
    expected=model.state_dict()
    planned=[]
    allowed=set(expected)
    for key,value in state.items():
        if not key.endswith(".weight") or value.dtype not in (torch.int8,torch.float8_e4m3fn,torch.float8_e5m2):continue
        path=key.removesuffix(".weight")
        try:original=model.get_submodule(path)
        except AttributeError as exc:raise ValueError(f"Unknown Iris packed Linear: {path}") from exc
        if not isinstance(original,nn.Linear) or tuple(value.shape)!=(original.out_features,original.in_features):
            raise ValueError(f"Iris packed Linear geometry mismatch: {path}")
        scale=state.get(path+".weight_scale")
        shapes={(original.out_features,)}
        if path in markers:shapes.add((original.out_features,1))
        if scale is None or scale.dtype!=torch.float32 or tuple(scale.shape) not in shapes:
            raise ValueError(f"Iris packed Linear requires per-row FP32 scale: {path}")
        if not torch.isfinite(scale).all() or (scale<=0).any():
            raise ValueError(f"Iris packed Linear scale must be finite and positive: {path}")
        if value.is_floating_point() and not torch.isfinite(value.float()).all():
            raise ValueError(f"Iris packed weight is nonfinite: {path}")
        allowed.add(path+".weight_scale")
        if path in markers:allowed.add(path+".comfy_quant")
        planned.append((path,original,value.dtype))
    if set(state)!=allowed:
        raise ValueError(f"Iris packed state mismatch: missing={sorted(allowed-set(state))[:8]}, unexpected={sorted(set(state)-allowed)[:8]}")
    for key,value in state.items():
        if key in expected and tuple(value.shape)!=tuple(expected[key].shape):
            raise ValueError(f"Iris tensor geometry mismatch: {key}")
        if key in expected and not key.endswith(".weight") and not value.is_floating_point():
            raise ValueError(f"Iris nonfloating native tensor: {key}")
    if markers:require_convrot_int8_runtime()
    for path,original,kind in planned:
        if path in markers:
            replacement=ConvRotInt8Linear(original.in_features,original.out_features,
                original.bias is not None,dtype,device="meta",**markers[path])
        elif kind==torch.int8:
            replacement=Int8Linear(original.in_features,original.out_features,
                original.bias is not None,dtype,device="meta")
        else:
            with torch.device("meta"):
                replacement=Fp8Linear(original.in_features,original.out_features,original.bias is not None,dtype)
                replacement.weight=torch.empty(original.weight.shape,dtype=kind,device="meta")
                if kind==torch.float8_e5m2:_install_e5_runtime(replacement)
        replace_linear(model,path,replacement)
        state[path+".weight_scale"]=state[path+".weight_scale"].reshape(-1)
    install_packed_runtime(model,dtype)
    return model.state_dict()


def convert_model(model,format,*,progress_callback=None,component="transformer"):
    from core.models.common.convrot_export import rotate_and_quantize,convrot_marker_fields
    from core.models.common.quantized_checkpoint_guard import encode_comfy_quant_marker
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from core.models.ideogram4.vendor.int8_linear import Int8Linear,quantize_weight_to_int8
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear,quantize_weight_to_fp8
    from core.adapters import is_adapter_covered
    if component not in ("transformer","text_encoder"):raise ValueError("Unknown Iris conversion component")
    if format not in ("int8","int8_convrot","fp8","fp8_e5m2"):raise ValueError(f"Unsupported Iris quantization: {format}")
    if any(is_adapter_covered(module) for module in model.modules()):
        raise ValueError("Quantize Iris before installing adapters")
    if any(isinstance(module,(Int8Linear,Fp8Linear)) for module in model.modules()):
        raise ValueError("Iris conversion requires original floating weights")
    if any(value.device.type!="cpu" for value in (*model.parameters(),*model.buffers())):
        raise ValueError("Iris conversion requires CPU-resident weights")
    linear_parameters={id(value) for layer in model.modules() if isinstance(layer,nn.Linear)
                       for value in layer.parameters(recurse=False)}
    for name,value in model.named_parameters():
        if id(value) in linear_parameters:continue
        if value.dtype not in (torch.float32,torch.float16,torch.bfloat16):
            raise ValueError(f"Iris conversion requires floating native parameters: {name}")
        if not torch.isfinite(value).all():raise ValueError(f"Iris nonfinite native parameter: {name}")
    marker=encode_comfy_quant_marker(convrot_marker_fields()) if format=="int8_convrot" else None
    dtype=next(model.parameters()).dtype
    audit=[];planned=[]
    for path,original in list(model.named_modules()):
        if not isinstance(original,nn.Linear):continue
        alignment=256 if format=="int8_convrot" else 16 if format.startswith("fp8") else 8
        output_alignment=16 if format.startswith("fp8") else 8
        if original.weight.dtype not in (torch.float32,torch.float16,torch.bfloat16):
            raise ValueError(f"Iris conversion requires floating native weights: {path}")
        if not torch.isfinite(original.weight).all():raise ValueError(f"Iris nonfinite conversion weight: {path}")
        if original.bias is not None and not torch.isfinite(original.bias).all():
            raise ValueError(f"Iris nonfinite conversion bias: {path}")
        if original.in_features%alignment or original.out_features%output_alignment:continue
        weight=original.weight.detach().float()
        if format=="int8_convrot":
            packed,scale=rotate_and_quantize(weight)
            replacement=ConvRotInt8Linear(original.in_features,original.out_features,
                original.bias is not None,original.weight.dtype,convrot_groupsize=256,
                marker_numel=marker.numel(),device="cpu")
            replacement.comfy_quant=marker.clone()
            from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
            recovered=dequantize_int8_convrot_weight(packed,scale,256)
        else:
            if format=="int8":
                packed,scale=quantize_weight_to_int8(weight)
                replacement=Int8Linear(original.in_features,original.out_features,
                    original.bias is not None,original.weight.dtype,device="cpu")
            else:
                if format=="fp8":packed,scale=quantize_weight_to_fp8(weight)
                else:
                    maximum=torch.finfo(torch.float8_e5m2).max
                    scale=weight.abs().amax(dim=1).clamp_min(1e-12)/maximum
                    packed=(weight/scale[:,None]).clamp(-maximum,maximum).to(torch.float8_e5m2)
                replacement=Fp8Linear(original.in_features,original.out_features,
                    original.bias is not None,original.weight.dtype)
                if format=="fp8_e5m2":_install_e5_runtime(replacement)
            recovered=packed.float()*scale.reshape(-1,1)
        replacement.weight=packed.contiguous()
        replacement.weight_scale=scale.reshape(-1).float().contiguous()
        if original.bias is not None:replacement.bias=original.bias.detach().clone()
        replacement.train(original.training)
        planned.append((path,original,replacement))
        error=(recovered-weight).square().mean().sqrt()/weight.square().mean().sqrt().clamp_min(1e-12)
        audit.append({"path":path,"shape":list(weight.shape),"relative_weight_rms_error":float(error)})
        if progress_callback is not None:progress_callback(len(audit),path)
    if planned:
        aliases=[(module,module._core) for module in model.modules() if hasattr(module,"_core")]
        owners=[(model.get_submodule(path.rpartition(".")[0]),path.rpartition(".")[2],original)
                for path,original,_ in planned]
        embedder=model.t_embedder if component=="transformer" else None
        previous_forward=embedder.__dict__.get("forward") if embedder is not None else None
        try:
            for path,_,replacement in planned:replace_linear(model,path,replacement)
            if embedder is not None:install_packed_runtime(model,dtype)
        except BaseException:
            for parent,attribute,original in owners:setattr(parent,attribute,original)
            for module,core in aliases:module._core=core
            if embedder is not None:
                if previous_forward is None:embedder.__dict__.pop("forward",None)
                else:embedder.forward=previous_forward
            raise
    return {"format":format,"converted":len(audit),"layers":audit}


def _materialized_weight(child,dtype,path):
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from core.models.ideogram4.vendor.int8_linear import Int8Linear
    weight=child.weight.detach().to(device="cpu")
    scale=child.weight_scale.detach().to(device="cpu")
    shapes={(child.out_features,)}
    if isinstance(child,ConvRotInt8Linear):shapes.add((child.out_features,1))
    dtypes={torch.int8} if isinstance(child,Int8Linear) else {torch.float8_e4m3fn,torch.float8_e5m2}
    if (weight.dtype not in dtypes or tuple(weight.shape)!=(child.out_features,child.in_features)
        or scale.dtype!=torch.float32 or tuple(scale.shape) not in shapes
        or not torch.isfinite(scale).all() or (scale<=0).any()):
        raise ValueError(f"Iris invalid packed geometry or scale: {path}")
    if isinstance(child,ConvRotInt8Linear):
        from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
        from core.models.common.quantized_checkpoint_guard import decode_comfy_quant_marker
        marker=child.comfy_quant.detach().to(device="cpu")
        if (marker.dtype!=torch.uint8 or marker.ndim!=1 or not 0<marker.numel()<=4096
            or decode_comfy_quant_marker(marker)!={"format":"int8_tensorwise","convrot":True,"convrot_groupsize":256}
            or child.convrot_groupsize!=256 or child.in_features%256):
            raise ValueError(f"Iris invalid ConvRot marker: {path}")
        weight=dequantize_int8_convrot_weight(weight,scale.reshape(-1,1),child.convrot_groupsize).to(dtype)
    else:
        weight=((weight.float()*scale.float().reshape(-1,1)).to(dtype)
                if weight.dtype==torch.float8_e5m2
                else weight.to(dtype)*scale.to(dtype).reshape(-1,1))
    if not torch.isfinite(weight).all():raise ValueError(f"Iris nonfinite materialized weight: {path}")
    return weight.contiguous()


def copied_native_state(model,expected):
    """Copy a native floating snapshot without changing packed base execution."""
    from core.models.ideogram4.vendor.int8_linear import Int8Linear
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    dtype=next(model.parameters()).dtype
    if dtype not in (torch.float32,torch.float16,torch.bfloat16):
        raise ValueError("Iris copied initialization requires a floating compute dtype")
    state=model.state_dict()
    packed={path:child for path,child in model.named_modules() if isinstance(child,(Int8Linear,Fp8Linear))}
    extras={path+".weight_scale" for path in packed}
    extras.update(path+".comfy_quant" for path,child in packed.items() if isinstance(child,ConvRotInt8Linear))
    if set(state)!=set(expected)|extras:
        raise ValueError("Iris copied initialization state mismatch")
    copied={}
    for name,target in expected.items():
        value=state[name]
        if tuple(value.shape)!=tuple(target.shape):
            raise ValueError(f"Iris copied initialization geometry mismatch: {name}")
        path,_,attribute=name.rpartition(".")
        if attribute=="weight" and path in packed:
            copied[name]=_materialized_weight(packed[path],dtype,path)
        else:
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"Iris copied initialization requires finite floating native tensors: {name}")
            copied[name]=value.detach().to(device="cpu",copy=True)
    return copied


def materialize_model(model,dtype):
    from core.models.ideogram4.vendor.int8_linear import Int8Linear
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    if dtype not in (torch.float32,torch.float16,torch.bfloat16):
        raise ValueError("Iris materialization requires a floating training dtype")
    counts={"int8":0,"fp8":0,"int8_convrot":0}
    targets=[(path,child) for path,child in model.named_modules()
             if isinstance(child,(Int8Linear,Fp8Linear))]
    if any(child.weight.device.type!="cpu" for _,child in targets):
        raise ValueError("Iris materialization requires CPU-resident packed weights")
    for path,child in targets:
        weight=_materialized_weight(child,dtype,path)
        kind=("int8_convrot" if isinstance(child,ConvRotInt8Linear)
              else "int8" if isinstance(child,Int8Linear) else "fp8")
        replacement=nn.Linear(child.in_features,child.out_features,bias=child.bias is not None,
                              device="meta",dtype=dtype)
        replacement.weight=nn.Parameter(weight.detach().contiguous())
        if child.bias is not None:replacement.bias=nn.Parameter(child.bias.detach().to(dtype).clone())
        replacement.train(child.training)
        replace_linear(model,path,replacement)
        counts[kind]+=1
    if not targets:return getattr(model,"_iris_full_initialization",None)
    install_packed_runtime(model,dtype)
    report={"schema_version":1,"formats":counts,"weight_dtype":str(dtype).removeprefix("torch."),
            "lossy_source":True,"execution":"materialized_floating"}
    model._iris_full_initialization=report
    return report


def restore_initialization(model,raw):
    import json
    if raw is None:return
    value=json.loads(raw)
    if (not isinstance(value,dict) or set(value)!={"schema_version","formats","weight_dtype","lossy_source","execution"}
        or type(value["schema_version"]) is not int or value["schema_version"]!=1
        or value["execution"]!="materialized_floating" or value["lossy_source"] is not True
        or value["weight_dtype"] not in {"float32","float16","bfloat16"}
        or not isinstance(value["formats"],dict) or set(value["formats"])!={"int8","fp8","int8_convrot"}
        or any(type(count) is not int or count<0 for count in value["formats"].values())
        or not sum(value["formats"].values())):
        raise ValueError("Invalid Iris full initialization metadata")
    model._iris_full_initialization=value
