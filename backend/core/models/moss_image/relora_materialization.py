"""Explicit FP32 merge targets retain the original packed inference lineage."""
import torch
from torch import nn

FORMAT='owned-convrot-fp32-v1'
ADDITIVE_FORMAT='owned-convrot-fp32-additive-v2'
DECOMPOSED_FORMAT='owned-convrot-fp32-decomposed-v3'


def export_tag(record):
    return {FORMAT:'cumulative_fp32_v1',ADDITIVE_FORMAT:'additive_fp32_v2',DECOMPOSED_FORMAT:'decomposed_fp32_v3'}[record['format']]


def read_record(metadata):
    import json
    raw=metadata.get('moss_relora_materialization')
    if raw is None:return None
    try:
        record=json.loads(raw)
        if (not isinstance(record,dict) or set(record)!={'format','source_sha256','targets','execution_targets'}
                or record['format'] not in (FORMAT,ADDITIVE_FORMAT,DECOMPOSED_FORMAT)
                or metadata.get('moss_relora_export')!=export_tag(record)
                or record['format']!=FORMAT and metadata.get('moss_relora_merges')!='0'):
            raise ValueError()
        names=record['targets'];execution=record['execution_targets'];identity=record['source_sha256']
        if not isinstance(names,list) or any(not isinstance(name,str) for name in names) or len(set(names))!=len(names):raise ValueError()
        if (not isinstance(execution,list) or not execution
                or any(not isinstance(name,str) or not name.startswith(('layers.','text_embedder.','text_encoder.language_model.layers.')) for name in execution)
                or len(set(execution))!=len(execution) or not set(names)<=set(execution)):
            raise ValueError()
        if not isinstance(identity,str) or len(identity)!=64 or any(char not in '0123456789abcdef' for char in identity):raise ValueError()
    except (ValueError,TypeError,KeyError) as exc:
        raise ValueError('Invalid MOSS ReLoRA materialization declaration') from exc
    return record


def prepare_lora(trainer,path):
    """Prepare explicit FP32 bases for new or inherited adapters."""
    if hasattr(trainer,'relora_merge_every'):return
    from api.param_defaults import TRAINING_DEFAULTS as D
    from safetensors import safe_open
    metadata={}
    if path:
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
    record=read_record(metadata)
    optin=trainer.config.get('full_finetune_dequantize_int8_base',D['full_finetune_dequantize_int8_base'])
    if record is None:
        if not optin:return
        if path:raise ValueError('MOSS LoRA materialization requires an initializer or resume with a saved declaration')
    else:
        if metadata.get('model_type')!='moss_image':raise ValueError('MOSS inherited materialization requires a MOSS artifact')
        if not optin:raise ValueError('MOSS LoRA inherited ConvRot requires explicit floating materialization')
    if (trainer.weight_dtype!=torch.float32
            or trainer.training_dtype!=torch.float32 or trainer.lora_dtype!=torch.float32 or trainer.mixed_precision):
        raise ValueError('MOSS LoRA materialization requires FP32 base/training/factors and mixed_precision=false')
    from .text_adapters import bind_frozen_identity
    if record is not None and record['source_sha256']!=bind_frozen_identity(trainer):
        raise ValueError('MOSS inherited materialization frozen-source identity differs')
    if (getattr(trainer.transformer,'_residual_unet_spec',None) or {}).get('parent_grid') and not hasattr(trainer,'_moss_parent_lora_base_digest'):
        from .relora import parent_source_digest
        trainer._moss_parent_lora_base_digest=parent_source_digest(trainer.transformer)
    converted=materialize_owned(trainer)
    if record is None and converted is None:
        raise ValueError('MOSS new LoRA materialization requires packed targets or a decoded execution scope')
    if record is not None and converted!=record:raise ValueError('MOSS inherited materialization ownership/execution differs')
    if converted is not None:trainer._moss_relora_materialization=converted



def materialize_owned(trainer):
    from api.param_defaults import TRAINING_DEFAULTS as D
    config=getattr(trainer,'config',{})
    optin=config.get('full_finetune_dequantize_int8_base',D['full_finetune_dequantize_int8_base'])
    from .lora import iter_targets
    from .text_adapters import targets,bind_frozen_identity
    from .training_depth import adapter_target_allowed
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear,materialize_convrot_linears
    dit=bool(getattr(trainer,'train_unet',D['train_unet']));choice=config.get('train_adapter')
    bridge=dit if choice is None else bool(choice)
    selected=[]
    body=list(iter_targets(trainer.transformer))
    for path,parent,slot,current in body:
        if (bridge if path.startswith('text_embedder.') else dit) and adapter_target_allowed(trainer,path):
            selected.append((path,parent,slot,current))
    frozen=getattr(trainer,'_moss_lora_frozen_text',False) and (not hasattr(trainer,'relora_merge_every') or getattr(trainer,'_moss_frozen_text_materialized',False))
    text=bool(getattr(trainer,'train_text_encoder',D['train_text_encoder'])) or frozen
    if text:selected.extend(targets(trainer.text_encoder))
    packed=[item for item in selected if isinstance(item[3],ConvRotInt8Linear)]
    if packed and not optin:raise ValueError('MOSS ReLoRA owned ConvRot targets require explicit floating materialization')
    execution={path for path,_,_,_ in packed}
    if text or bridge:
        execution.update(path for path,_,_,current in body if isinstance(current,ConvRotInt8Linear))
    if not execution:return None
    identity=bind_frozen_identity(trainer)
    from .full_text import align_cpu_storage
    names=[]
    for path,parent,slot,current in packed:
        holder=nn.Module();holder.add_module('target',current)
        materialize_convrot_linears(holder,torch.float32)
        replacement=holder.target.requires_grad_(False).train(current.training)
        align_cpu_storage(replacement)
        if isinstance(parent,nn.ModuleDict):parent[slot]=replacement
        else:setattr(parent,slot,replacement)
        names.append(path)
    for path,_,_,current in body:
        if path in execution and isinstance(current,ConvRotInt8Linear):current._force_dequant=True
    spec=trainer.adapter.adapter_spec
    record_format=DECOMPOSED_FORMAT if spec.weight_decompose else ADDITIVE_FORMAT if spec.algorithm in ('loha','lokr') else FORMAT
    return dict(format=record_format,source_sha256=identity,targets=sorted(names),execution_targets=sorted(execution))


def install_execution(session,files,components):
    import json
    from core.adapters.composite import CompositeAdapterLayer,get_module_slot
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    installed=[];receipts=[]
    def restore():
        for parent,slot,composite,key in reversed(installed):
            composite.remove_base_execution(key)
            if not len(composite) and not composite._base_execution_requests and get_module_slot(parent,slot) is composite:composite.detach(parent,slot)
        session._moss_materialization_receipts=[]
    try:
        for file in files:
            marker=file.metadata.get('moss_relora_materialization')
            if not marker:continue
            record=json.loads(marker);receipts.append(dict(record,artifact=file.name))
            for path in record['execution_targets']:
                text=path.startswith('text_encoder.')
                owner=next((item for item in components if item.name==('text_encoder' if text else 'transformer') and item.enabled),None)
                if owner is None:continue
                relative=path.removeprefix('text_encoder.') if text else path
                parent_path,slot=relative.rsplit('.',1);parent=owner.module.get_submodule(parent_path)
                current=get_module_slot(parent,slot)
                base=current.original_module if isinstance(current,CompositeAdapterLayer) else current
                if not isinstance(base,ConvRotInt8Linear):continue
                composite=CompositeAdapterLayer.attach(parent,slot)
                key=f'moss-relora:{id(session)}:{file.branch_name}'
                composite.add_base_execution(key,'dequantized',lambda file=file:session.file_active(file))
                installed.append((parent,slot,composite,key))
    except BaseException:
        restore();raise
    session._moss_materialization_receipts=receipts
    return restore
