"""MOSS target addresses and the shared adapter key codec/session boundary."""
import math
import torch
import torch.nn as nn
from core.adapters import (AdapterComponent, AdapterSession, PreparedBranch, SHAPE_MISMATCH,
    is_adapter_covered, MiniMaxH3LoRALinearLayer, build_adapter_branch, lora_branch_dtype)
from core.models.common.convrot_int8_linear import ConvRotInt8Linear
from core.models.krea2.krea2_lora import (
    flatten_to_key, normalise_lora_state_dict, _krea2_stem)


def iter_targets(model):
    types=(nn.Linear,ConvRotInt8Linear)
    for index,block in enumerate(model.layers):
        for key,current in block.proj.items():
            if isinstance(current,types) or is_adapter_covered(current):yield f'layers.{index}.proj.{key}',block.proj,key,current
    projection=model.text_embedder
    if isinstance(projection.proj,types) or is_adapter_covered(projection.proj):yield 'text_embedder.proj',projection,'proj',projection.proj
    for index,block in enumerate(projection.blocks):
        for attr in ('qkv','proj','ffn_gate','ffn_up','ffn_down'):
            current=getattr(block,attr)
            if isinstance(current,types) or is_adapter_covered(current):yield f'text_embedder.blocks.{index}.{attr}',block,attr,current


def iter_slots(model):
    for path,parent,slot,_ in iter_targets(model):yield parent,slot,path


def block_name(path):
    parts=path.split('.')
    if parts[:3]==['text_encoder','visual','blocks']:return f'QVE{int(parts[3]):02d}'
    if parts[:2]==['text_encoder','visual']:return 'QVEBASE'
    if parts[:3]==['text_encoder','language_model','layers']:return f'QTE{int(parts[3]):02d}'
    if parts[0]=='layers':return f'MMB{int(parts[1]):02d}'
    if parts[:2]==['text_embedder','blocks']:return f'TREF{int(parts[2]):02d}'
    return 'BASE'


def build_branch(request):
    group=request.prepared.get(request.module_path)
    if group is None:return None
    dtype=getattr(request.base,'compute_dtype',lora_branch_dtype(request.base))
    from .convrot_training import KEY as CONVROT_KEY
    from .fp8_base import KEY as FP8_KEY
    materialized='moss_relora_materialization' in request.file.metadata
    if group.algorithm!='lora' or group.weight_decompose or CONVROT_KEY in getattr(request.file,'metadata',{}) or FP8_KEY in getattr(request.file,'metadata',{}) or 'moss_visual_adapter' in request.file.metadata or materialized:
        # Rounding factors or magnitudes can amplify errors across the deep DiT.
        factor_dtype=None
        for name,value in group.items():
            if name!='alpha' and value.is_floating_point():
                factor_dtype=value.dtype if factor_dtype is None else torch.promote_types(factor_dtype,value.dtype)
        if factor_dtype is not None:dtype=factor_dtype
    branch=build_adapter_branch(request.base,group,layer_cls=MiniMaxH3LoRALinearLayer if group.algorithm=="lora" else None,
        lora_dtype=dtype,lora_name=request.module_path)
    from core.rewiring.spec import META_SPEC
    structural=META_SPEC in request.file.metadata
    fixed_text=request.module_path.startswith('text_encoder.') and request.file.metadata.get('moss_text_update')=='frozen'
    from .control_conditioning import KEY as CONDITIONING
    if branch is not SHAPE_MISMATCH and (structural or fixed_text or CONDITIONING in request.file.metadata or materialized):
        from .full_text import align_cpu_storage
        align_cpu_storage(nn.ParameterList(branch.trainable_parameters()))
    weights=request.file.unet_layer_weights
    multiplier=weights.get(request.module_path,weights.get(block_name(request.module_path),1.))
    return branch if branch is SHAPE_MISMATCH else PreparedBranch(branch,request.file.strength*multiplier)


def prepare_file(file):
    from .frozen_refiner import read as read_refiner
    read_refiner(file.metadata)
    from .external_artifact import prepare_file as prepare_external
    prepare_external(file)
    from .reference_training import read_conditioning as read_references
    read_references(file.metadata)
    from .vision_adapters import read as read_visual
    read_visual(file.metadata,file.tensors)
    from core.adapters import AdapterIncompatible
    from .convrot_training import read_record
    read_record(file.metadata)
    from .fp8_base import read_record as fp8_record
    fp8_record(file.metadata)
    from .lora_frozen_text import validate as validate_frozen_text
    validate_frozen_text(file.tensors,file.metadata)
    declared=file.metadata.get('model_type')
    if declared is not None and declared!='moss_image':
        raise AdapterIncompatible('MOSS adapter declares another model architecture')
    if file.metadata.get('moss_lora_layout','paths-v1') not in ('paths-v1','paths-v2'):
        raise AdapterIncompatible('Unsupported MOSS adapter target layout')
    from .relora_materialization import read_record as materialization_record
    try:record=materialization_record(file.metadata)
    except ValueError as exc:raise AdapterIncompatible(str(exc)) from exc
    marker=record is not None
    if marker and not set(record['targets'])<=set(declared_paths(file.tensors)):
        raise AdapterIncompatible('Invalid MOSS ReLoRA materialization declaration')
    from .partition_global import read_payload,NAME as GLOBAL_NAME
    global_payload=read_payload(file.metadata,file.tensors)
    groups=normalise_lora_state_dict(file.tensors)
    if marker:
        from .relora_materialization import FORMAT,DECOMPOSED_FORMAT
        if any(group.weight_decompose and record['format']!=DECOMPOSED_FORMAT or record['format']==FORMAT and group.algorithm!='lora' for group in groups.values()):
            raise AdapterIncompatible('MOSS legacy materialization requires ordinary LoRA tensors; additive v2 requires non-decomposed tensors')
        if record['format']==DECOMPOSED_FORMAT and (not groups or any(not group.weight_decompose for group in groups.values())):
            raise AdapterIncompatible('MOSS decomposed v3 requires weight-decomposed tensors')
    allowed=set(groups)|{block_name(path) for path in groups}
    if global_payload is not None:allowed.add(GLOBAL_NAME)
    for key,value in file.unet_layer_weights.items():
        if key not in allowed or isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise AdapterIncompatible('MOSS layer weights require a declared module path/block and finite numeric strength')
    return groups


def declared_paths(tensors):
    from core.adapters.groups import declared_groups
    return declared_groups(tensors,_krea2_stem)


def make_session(resolve_path,warn,*,base_latent=None):
    def count(tensors,components):
        return sum(('text_encoder' if path.startswith('text_encoder.') else 'transformer') in components
            for path in declared_paths(tensors))
    def zero(file,counts):
        if not file.tensors and getattr(file,'_moss_external_record',None) is not None:return None
        if file.declared_branches==0 and declared_paths(file.tensors):
            warn('MOSS adapter has no branches in the enabled components','lora_no_targets')
            return None
        return f'MOSS adapter has no matching targets ({counts.mismatched} shape mismatches)'
    return MossAdapterSession(resolve_path=resolve_path,warn=warn,architecture='moss_image',
        label='MOSS-Image adapter',prepare_file=prepare_file,base_latent=base_latent,
        count_declared_branches=count,describe_zero_targets=zero)


def component(model):
    return AdapterComponent(name='transformer',module=model,iter_targets=iter_slots,build_branch=build_branch)


class MossAdapterSession(AdapterSession):
    def _parse(self,index,config):
        from api.param_defaults import LORA_ITEM_DEFAULTS
        return super()._parse(index,dict(LORA_ITEM_DEFAULTS,**config))

    def __init__(self,**kwargs):
        super().__init__(**kwargs);self._moss_global_owned=[];self._moss_step=None

    def load(self,configs,components):
        result=super().load(configs,components)
        if not self._moss_global_owned:self._moss_step=None
        elif self._moss_step is not None:super().set_step(*self._moss_step)
        return result

    def set_step(self,current_step,total_steps):
        super().set_step(current_step,total_steps);self._moss_step=(current_step,total_steps)

    def global_file_active(self,file):
        if not file.apply_to_unet or not file.strength:return False
        if file.step_range is None or self._moss_step is None:return True
        current,total=self._moss_step
        start,end=(int(value/1000*total) for value in file.step_range)
        return start<=current<=end

    def file_active(self,file):
        return super().file_active(file) or any(entry['file'] is file and entry['active']() for entry in self._moss_global_owned)

    def execution_signature(self,component_names=None):
        signature=super().execution_signature(component_names)
        if component_names is not None and 'transformer' not in component_names:return signature
        return signature+tuple((id(entry['module']),'global:'+entry['file'].branch_name,entry['active']()) for entry in self._moss_global_owned)
