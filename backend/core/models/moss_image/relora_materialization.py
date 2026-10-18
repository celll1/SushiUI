"""Explicit FP32 merge targets retain the original packed inference lineage."""
import torch
from torch import nn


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
    text=bool(getattr(trainer,'train_text_encoder',D['train_text_encoder']))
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
    return dict(format='owned-convrot-fp32-v1',source_sha256=identity,targets=sorted(names),execution_targets=sorted(execution))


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
