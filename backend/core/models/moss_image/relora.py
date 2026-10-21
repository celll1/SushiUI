"""Cumulative FP32 ReLoRA exports remain relative to the original floating base."""
import torch


def tensor_digest(value):
    import hashlib
    # Hash the existing buffer without an embedding-sized bytes copy.
    raw=value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def base_digest(model,*,exclude_prefixes=()):
    import hashlib
    result=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        if name.startswith(exclude_prefixes):continue
        result.update(name.encode());result.update(str((value.dtype,tuple(value.shape))).encode())
        result.update(tensor_digest(value).encode())
    return result.hexdigest()


def parent_source_digest(model,*,exclude_prefixes=()):
    from .partition_global import NAME
    excluded=(NAME+'.',) if getattr(model,'_moss_global_source_identity',None)=='none' else ()
    return base_digest(model,exclude_prefixes=(*excluded,*exclude_prefixes))


def initialize(trainer):
    if hasattr(trainer,'_moss_relora_history'):return
    from .relora_materialization import materialize_owned
    converted=materialize_owned(trainer)
    if converted is not None:trainer._moss_relora_materialization=converted
    spec=getattr(trainer.transformer,'_residual_unet_spec',None)
    parent=(spec or {}).get('parent_grid')
    aligned=getattr(trainer.transformer,'vae_latent_bridge',None) is not None
    from .training_options import artifact_topology
    if spec is not None and getattr(trainer,'model_path',None) and artifact_topology(trainer.model_path) is None:
        # New structural payloads are checkpoint-owned, so initialization RNG cannot identify the source.
        identity=parent_source_digest(trainer.transformer,exclude_prefixes=('rewiring_modules.','rewiring_preservation.','rewiring_detail_gates.'))
    else:identity=parent_source_digest(trainer.transformer) if parent or aligned else base_digest(trainer.transformer)
    from api.param_defaults import TRAINING_DEFAULTS as D
    from .vision_training import active as visual_active
    if converted is not None or getattr(trainer,'train_text_encoder',D['train_text_encoder']) or getattr(trainer,'_moss_lora_frozen_text',False) or visual_active(trainer):
        import hashlib
        from .text_adapters import bind_frozen_identity
        identity=hashlib.sha256((identity+bind_frozen_identity(trainer)).encode()).hexdigest()
    trainer._moss_relora_base_digest=identity
    trainer._moss_relora_history=[]


def require_floating_text_artifact(path,*,label='ReLoRA'):
    import json
    from .loader import component_paths
    from core.models.common.convrot_export import read_safetensors_header
    from .full_text import read_record
    record=read_record(path)
    if record is not None:
        if record.get('execution') is not None:raise ValueError(f'MOSS Qwen {label} requires explicit materialization of owned packed language weights')
        return
    root=component_paths(path,require_native_vae=False)['text_encoder']
    index=root/'model.safetensors.index.json'
    keys=json.loads(index.read_text(encoding='utf-8-sig'))['weight_map'] if index.is_file() else read_safetensors_header(str(root/'model.safetensors'))[0]
    if any(key.endswith(('.weight_scale','.comfy_quant')) for key in keys):
        raise ValueError(f'MOSS Qwen {label} requires floating text weights; use explicit Full materialization for ConvRot ownership')


def resume_path(path):
    from pathlib import Path
    path=Path(path)
    return path.with_name(path.stem+'.moss-resume')


def file_digest(path):
    import hashlib
    with open(path,'rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def resume_recipe(trainer):
    import json
    recipe={key:getattr(trainer,key) for key in ('relora_merge_every','relora_merge_unit',
        'restart_warmup_steps','optimizer_reset_strategy','optimizer_pruning_ratio')}
    if getattr(trainer,'_moss_lora_frozen_text',False):recipe['frozen_qwen']=trainer._moss_frozen_text_recipe
    converted=getattr(trainer,'_moss_relora_materialization',None)
    if converted is not None:recipe['materialization']=converted
    from .relora_accumulation import recipe as accumulation_recipe
    accumulation=accumulation_recipe(trainer)
    if accumulation is not None:recipe['accumulation']=accumulation
    from .relora_structural import recipe as structural_recipe
    structural=structural_recipe(trainer)
    if structural is not None:recipe['structural']=structural
    from .partition import recipe as partition_recipe
    partition=partition_recipe(getattr(trainer,'config',{}),getattr(trainer,'transformer',None))
    if partition is not None:recipe['partition']=partition
    from .cfg_null import sigma_recipe
    sigma=sigma_recipe(getattr(trainer,'config',{}))
    if sigma is not None:recipe['sigma_null']=sigma
    from .attention import query_chunk_recipe
    query_chunks=query_chunk_recipe(getattr(trainer,'config',{}))
    if query_chunks is not None:recipe['full_kv_query_chunks']=query_chunks
    from .vision_training import active as visual_active,runtime_recipe
    if visual_active(trainer):
        recipe['visual']=dict(runtime=runtime_recipe(trainer),declaration=trainer._moss_visual_record)
    from .frozen_refiner import ATTR
    frozen=getattr(trainer.transformer,ATTR,None)
    if frozen is not None:recipe['frozen_refiner']=frozen
    return json.dumps(recipe,sort_keys=True)


def save_resume(adapter,layers,path):
    """Keep exact merged FP32 targets and live factors separate from inference weights."""
    import json,os
    from safetensors.torch import save_file
    trainer=adapter.trainer
    if not trainer._moss_relora_history:return
    from .relora_structural import split_layers
    layers,_=split_layers(layers)
    values={}
    for name,layer in layers.items():
        for key,value in (('base',layer.original_module.weight),('down',layer.lora_down.weight),('up',layer.lora_up.weight)):
            values[name+'.'+key]=value.detach().float().cpu().contiguous().clone()
    metadata=dict(format='moss-relora-resume-v1',artifact_sha256=file_digest(path),
        base_sha256=trainer._moss_relora_base_digest,rank=str(adapter.lora_rank),alpha=str(adapter.lora_alpha),
        merges=str(len(trainer._moss_relora_history)),targets=json.dumps(sorted(layers)),recipe=resume_recipe(trainer))
    target=resume_path(path);temporary=target.with_suffix('.tmp')
    try:
        save_file(values,str(temporary),metadata=metadata)
        os.replace(temporary,target)
    finally:
        temporary.unlink(missing_ok=True)


def restore_resume(trainer,path,metadata):
    import json
    from safetensors import safe_open
    from safetensors.torch import load_file
    merges=int(metadata.get('moss_relora_merges','0'))
    target=resume_path(path)
    if not target.is_file():raise ValueError('MOSS continuation after a merge requires its exact merged-base resume companion')
    with safe_open(str(target),framework='pt',device='cpu') as handle:record=handle.metadata() or {}
    expected=dict(format='moss-relora-resume-v1',artifact_sha256=file_digest(path),
        base_sha256=trainer._moss_relora_base_digest,rank=str(trainer.lora_rank),alpha=str(trainer.lora_alpha),
        merges=str(merges),recipe=resume_recipe(trainer))
    if any(record.get(key)!=value for key,value in expected.items()):
        raise ValueError('MOSS ReLoRA resume companion identity/rank/alpha/merge count mismatch')
    from .relora_structural import split_layers,prepare_restore
    layers,payloads=split_layers(trainer.lora_layers);names=sorted(layers)
    if json.loads(record.get('targets','[]'))!=names:raise ValueError('MOSS ReLoRA resume target ownership mismatch')
    values=load_file(str(target));cumulative=load_file(str(path));rank=trainer.lora_rank
    from .external_artifact import split_payload
    cumulative,_,_=split_payload(cumulative,metadata,target_dim=trainer.transformer.config.text_dim)
    keys={name+'.'+key for name in names for key in ('base','down','up')}
    if set(values)!=keys:raise ValueError('MOSS ReLoRA resume companion tensor keys mismatch')
    expected_keys={name+'.'+key for name in names for key in ('lora_down.weight','lora_up.weight','alpha')}
    expected_keys.update(name+'.'+key for name,layer in payloads.items() for key in layer.branch_tensors())
    from .lora_frozen_text import prepare_restore as prepare_frozen_restore
    frozen,frozen_keys=prepare_frozen_restore(trainer,cumulative,metadata)
    expected_keys.update(frozen_keys)
    if set(cumulative)!=expected_keys:raise ValueError('MOSS ReLoRA cumulative target ownership mismatch')
    if any(value.dtype!=torch.float32 or not torch.isfinite(value).all() for key,value in cumulative.items() if key not in frozen_keys):
        raise ValueError('MOSS ReLoRA cumulative tensors require finite FP32 values')
    if any(float(cumulative[name+'.alpha'])!=rank*(merges+1) for name in names):
        raise ValueError('MOSS ReLoRA cumulative alpha mismatch')
    structural,initialization=prepare_restore(trainer,payloads,metadata,cumulative)
    history=[{} for _ in range(merges)]
    for name,layer in layers.items():
        for key,value in (('base',layer.original_module.weight),('down',layer.lora_down.weight),('up',layer.lora_up.weight)):
            saved=values[name+'.'+key]
            if saved.dtype!=torch.float32 or saved.shape!=value.shape or not torch.isfinite(saved).all():
                raise ValueError('MOSS ReLoRA resume companion tensor shape/dtype/value mismatch')
        down=cumulative[name+'.lora_down.weight'];up=cumulative[name+'.lora_up.weight']
        if down.shape!=(rank*(merges+1),layer.lora_down.weight.shape[1]) or up.shape!=(layer.lora_up.weight.shape[0],rank*(merges+1)):
            raise ValueError('MOSS ReLoRA cumulative rank mismatch')
        for cycle in range(merges):
            history[cycle][name]=(down[cycle*rank:(cycle+1)*rank].clone(),up[:,cycle*rank:(cycle+1)*rank].clone())
    with torch.no_grad():
        for name,layer in layers.items():
            for key,value in (('base',layer.original_module.weight),('down',layer.lora_down.weight),('up',layer.lora_up.weight)):
                value.copy_(values[name+'.'+key])
    with torch.no_grad():
        for target,saved in [*structural,*frozen]:target.copy_(saved)
    if payloads:
        from core.rewiring.provenance import restore_record
        restore_record(trainer.transformer,initialization)
    trainer._moss_relora_history=history
    trainer._moss_relora_restored_merges=merges
    return int(metadata.get('step','0'))


def artifact_is_packed(path):
    import json
    from .model import _package_files
    from core.models.common.convrot_export import read_safetensors_header
    _,_,entry=_package_files(__import__('pathlib').Path(path))
    if entry.name.endswith('.index.json'):
        keys=json.loads(entry.read_text(encoding='utf-8-sig'))['weight_map']
    else:keys=read_safetensors_header(str(entry))[0]
    return any(key.endswith(('.weight_scale','.comfy_quant')) for key in keys)


def require_floating_artifact(path):
    if artifact_is_packed(path):raise ValueError('MOSS ReLoRA requires an exported floating base; ConvRot codes cannot receive dense merges')


def collect_merge(trainer):
    history={}
    from .relora_structural import split_layers
    layers,_=split_layers(trainer.lora_layers)
    for name,layer in layers.items():
        if layer.original_module.weight.dtype!=torch.float32:
            raise ValueError('MOSS cumulative ReLoRA requires FP32 base weights')
        history[name]=(layer.lora_down.weight.detach().float().cpu().clone(),
            layer.lora_up.weight.detach().float().cpu().clone()*layer.scale)
    return history


def commit_merge(trainer,values,merged_count):
    if merged_count!=len(values):
        trainer._moss_relora_failed=True
        raise RuntimeError('Incomplete MOSS ReLoRA merge; refusing further checkpoint export')
    trainer._moss_relora_history.append(values)


def export_cumulative(adapter,layers):
    if getattr(adapter.trainer,'_moss_relora_failed',False):raise ValueError('Cannot export an incomplete ReLoRA merge')
    history=adapter.trainer._moss_relora_history
    from .relora_structural import split_layers
    from .lora_frozen_text import export as frozen_export
    frozen=frozen_export(adapter,layers)
    layers,payloads=split_layers(layers)
    output={**frozen,**{name+'.'+key:value for name,layer in payloads.items() for key,value in layer.export_tensors().items()}}
    for name,layer in layers.items():
        down=[cycle[name][0] for cycle in history]+[layer.lora_down.weight.detach().float().cpu()]
        up=[cycle[name][1] for cycle in history]+[layer.lora_up.weight.detach().float().cpu()*layer.scale]
        rank=sum(value.shape[0] for value in down)
        output[name+'.lora_down.weight']=torch.cat(down,0).contiguous()
        output[name+'.lora_up.weight']=torch.cat(up,1).contiguous()
        output[name+'.alpha']=torch.tensor(float(rank))
    return output


def frozen_caption_recipe(trainer):
    if (not hasattr(trainer,'relora_merge_every') or trainer.train_unet
            or not (trainer.config.get('train_adapter') is True
                or getattr(getattr(trainer,'adapter',None),'carries_native_structure',False))):return None
    spec=getattr(trainer.transformer,'_residual_unet_spec',None)
    # Pure parent continuation already binds its original equipped base.
    if spec is None or spec.get('parent_grid') and spec['method']!='hybrid_unet_ssdit':return None
    from .text_adapters import ownership
    conditioner=getattr(trainer,'_moss_external_conditioner_cache_recipe',None) or getattr(trainer,'_moss_frozen_text_recipe',None)
    return dict(format='frozen-caption-relora-v1',base_sha256=trainer._moss_relora_base_digest,
        topology=spec,scope=ownership(trainer),conditioner=conditioner)


def residual_body_recipe(trainer):
    if not hasattr(trainer,'relora_merge_every') or not trainer.train_unet:return None
    spec=getattr(trainer.transformer,'_residual_unet_spec',None)
    if (spec is None or spec['method']!='residual_delta_unet'
            or spec.get('parent_grid') or spec.get('preserve_output')):return None
    from .text_adapters import ownership
    conditioner=getattr(trainer,'_moss_external_conditioner_cache_recipe',None) or getattr(trainer,'_moss_frozen_text_recipe',None)
    return dict(format='residual-body-relora-v1',base_sha256=trainer._moss_relora_base_digest,
        topology=spec,scope=ownership(trainer),conditioner=conditioner)
