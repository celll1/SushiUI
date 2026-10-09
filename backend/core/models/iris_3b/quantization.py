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


def prepare_packed(model,state,dtype):
    from core.models.common.convrot_marker import supported_int8_convrot_marker
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear,require_convrot_int8_runtime
    from core.models.ideogram4.vendor.int8_linear import Int8Linear
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    codes={torch.int8:"I8",torch.float8_e4m3fn:"F8_E4M3",torch.float32:"F32",torch.uint8:"U8"}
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
        if not key.endswith(".weight") or value.dtype not in (torch.int8,torch.float8_e4m3fn):continue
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
        replace_linear(model,path,replacement)
        state[path+".weight_scale"]=state[path+".weight_scale"].reshape(-1)
    install_packed_runtime(model,dtype)
    return model.state_dict()


def convert_model(model,format,*,progress_callback=None):
    from core.models.common.convrot_export import rotate_and_quantize,convrot_marker_fields
    from core.models.common.quantized_checkpoint_guard import encode_comfy_quant_marker
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from core.models.ideogram4.vendor.int8_linear import Int8Linear,quantize_weight_to_int8
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear,quantize_weight_to_fp8
    from core.adapters import is_adapter_covered
    if format not in ("int8","int8_convrot","fp8"):raise ValueError(f"Unsupported Iris quantization: {format}")
    if any(is_adapter_covered(module) for module in model.modules()):
        raise ValueError("Quantize Iris before installing adapters")
    if any(parameter.device.type!="cpu" for parameter in model.parameters()):
        raise ValueError("Iris offline conversion requires CPU-resident parameters")
    marker=encode_comfy_quant_marker(convrot_marker_fields()) if format=="int8_convrot" else None
    dtype=next(model.parameters()).dtype
    audit=[]
    for path,original in list(model.named_modules()):
        if not isinstance(original,nn.Linear):continue
        alignment=256 if format=="int8_convrot" else 16 if format=="fp8" else 8
        output_alignment=16 if format=="fp8" else 8
        if original.in_features%alignment or original.out_features%output_alignment:continue
        weight=original.weight.detach().float()
        if not torch.isfinite(weight).all():raise ValueError(f"Iris nonfinite conversion weight: {path}")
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
                packed,scale=quantize_weight_to_fp8(weight)
                replacement=Fp8Linear(original.in_features,original.out_features,
                    original.bias is not None,original.weight.dtype)
            recovered=packed.float()*scale.reshape(-1,1)
        replacement.weight=packed.contiguous()
        replacement.weight_scale=scale.reshape(-1).float().contiguous()
        if original.bias is not None:replacement.bias=original.bias.detach().clone()
        replace_linear(model,path,replacement)
        error=(recovered-weight).square().mean().sqrt()/weight.square().mean().sqrt().clamp_min(1e-12)
        audit.append({"path":path,"shape":list(weight.shape),"relative_weight_rms_error":float(error)})
        if progress_callback is not None:progress_callback(len(audit),path)
    install_packed_runtime(model,dtype)
    return {"format":format,"converted":len(audit),"layers":audit}
