"""MOSS target addresses and the shared adapter key codec/session boundary."""
import math
import torch.nn as nn
from core.adapters import (AdapterComponent, AdapterSession, PreparedBranch, SHAPE_MISMATCH,
    CompositeAdapterLayer, LoRALinearLayer, MiniMaxH3LoRALinearLayer, build_adapter_branch, lora_branch_dtype)
from core.models.common.convrot_int8_linear import ConvRotInt8Linear
from core.models.krea2.krea2_lora import (declared_branch_count,
    flatten_to_key, normalise_lora_state_dict)


def iter_targets(model):
    types=(nn.Linear,ConvRotInt8Linear,LoRALinearLayer,CompositeAdapterLayer)
    for index,block in enumerate(model.layers):
        for key,current in block.proj.items():
            if isinstance(current,types):yield f'layers.{index}.proj.{key}',block.proj,key,current
    projection=model.text_embedder
    if isinstance(projection.proj,types):yield 'text_embedder.proj',projection,'proj',projection.proj
    for index,block in enumerate(projection.blocks):
        for attr in ('qkv','proj','ffn_gate','ffn_up','ffn_down'):
            current=getattr(block,attr)
            if isinstance(current,types):yield f'text_embedder.blocks.{index}.{attr}',block,attr,current


def iter_slots(model):
    for path,parent,slot,_ in iter_targets(model):yield parent,slot,path


def block_name(path):
    parts=path.split('.')
    if parts[0]=='layers':return f'MMB{int(parts[1]):02d}'
    if parts[:2]==['text_embedder','blocks']:return f'TREF{int(parts[2]):02d}'
    return 'BASE'


def build_branch(request):
    group=request.prepared.get(request.module_path)
    if group is None:return None
    branch=build_adapter_branch(request.base,group,layer_cls=MiniMaxH3LoRALinearLayer,
        lora_dtype=getattr(request.base,'compute_dtype',lora_branch_dtype(request.base)),lora_name=request.module_path)
    weights=request.file.unet_layer_weights
    multiplier=weights.get(request.module_path,weights.get(block_name(request.module_path),1.))
    return branch if branch is SHAPE_MISMATCH else PreparedBranch(branch,request.file.strength*multiplier)


def prepare_file(file):
    from core.adapters import AdapterIncompatible
    declared=file.metadata.get('model_type')
    if declared is not None and declared!='moss_image':
        raise AdapterIncompatible('MOSS adapter declares another model architecture')
    groups=normalise_lora_state_dict(file.tensors)
    allowed=set(groups)|{block_name(path) for path in groups}
    for key,value in file.unet_layer_weights.items():
        if key not in allowed or isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise AdapterIncompatible('MOSS layer weights require a declared module path/block and finite numeric strength')
    return groups


def make_session(resolve_path,warn,*,base_latent=None):
    return AdapterSession(resolve_path=resolve_path,warn=warn,architecture='moss_image',
        label='MOSS-Image adapter',prepare_file=prepare_file,base_latent=base_latent,
        count_declared_branches=lambda tensors,_components:declared_branch_count(tensors))


def component(model):
    return AdapterComponent(name='transformer',module=model,iter_targets=iter_slots,build_branch=build_branch)
