"""Structural gate ownership and reversible inference installation for MOSS LoRA."""
import json
import torch
from torch import nn
from core.adapters.full_module import FullModulePayload
from core.rewiring.spec import read_checkpoint_metadata
from .residual_unet import configure_training_topology, restore_topology, validate_topology_identity

NAME='moss_unet_gates'
RETIRED='moss_unet_retired_regions'


def gate_view(model):
    module=getattr(model,'rewiring_preservation',None)
    return None if module is None else nn.ParameterDict({key:value.gate for key,value in module.regions.items()})


def retired(model):
    module=getattr(model,'rewiring_preservation',None)
    return [] if module is None else [key for key,value in module.regions.items() if bool(value.coarse_only)]


def validate_retired(metadata,spec):
    value=json.loads(metadata.get(RETIRED,'[]'))
    names={region['id'] for region in (spec or {}).get('regions',[])}
    if not isinstance(value,list) or any(not isinstance(key,str) or key not in names for key in value) or len(value)!=len(set(value)):
        raise ValueError('Invalid MOSS retired U-Net region metadata')
    if value and not (spec or {}).get('preserve_output'):raise ValueError('Retirement requires preservation gates')
    return value


def register_gates(adapter,layers):
    from .detail_adapters import register
    register(adapter,layers)
    model=adapter.trainer.transformer;view=gate_view(model)
    if view is not None:
        from core.training.adapters.base_adapter import LORA_COMPONENT_UNET
        view.requires_grad_(bool(adapter.trainer.train_unet))
        if not adapter.owns_hybrid_payload:return
        adapter.register_lora_layer(layers,NAME,FullModulePayload(view),LORA_COMPONENT_UNET)


def prepare_resume(trainer,path,*,initializing=False):
    from safetensors import safe_open
    from .external_vision import PREFIX as EXTERNAL_PREFIX,read_record
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        metadata=handle.metadata() or {}
        non_external=tuple(key for key in handle.keys() if not key.startswith(EXTERNAL_PREFIX))
    from .frozen_refiner import validate_metadata as validate_refiner
    validate_refiner(metadata,trainer.transformer,required=not initializing)
    if initializing:
        from .adapter_initialization import effective_metadata
        metadata=effective_metadata(metadata)
    from .native_io_adapters import validate_metadata
    if metadata.get('moss_dit_lora')!='false':validate_metadata(metadata,trainer.transformer)
    from .partition_global import prepare_resume as prepare_global_resume
    prepare_global_resume(trainer,path)
    from .lora_frozen_text import prepare as prepare_text
    if prepare_text(trainer,metadata,initializing=initializing):
        from .text_adapters import bind_frozen_identity,ownership
        scope=json.loads(metadata.get('moss_text_scope','{}'))
        current=ownership(trainer)
        if initializing:
            for key in ('train_image_encoder','train_text_encoder'):
                if key in scope:scope[key]=current.get(key,False)
        if scope!=current:
            raise ValueError('MOSS continuation requires the same DiT/caption/Qwen adapter ownership')
        if metadata.get('moss_text_base_sha256')!=bind_frozen_identity(trainer):
            raise ValueError('MOSS Qwen continuation requires the same frozen base and tokenizer')
        if metadata.get('moss_dit_lora')=='false':
            if int(metadata.get('moss_relora_merges','0'))>0:
                from .relora import resume_path
                if not hasattr(trainer,'relora_merge_every') or not resume_path(path).is_file():
                    raise ValueError('MOSS continuation after a merge requires ReLoRA and its exact merged-base resume companion')
            if trainer.train_unet or trainer.config.get('train_adapter') is True:
                raise ValueError('MOSS continuation requires the same DiT adapter ownership')
            return
    if int(metadata.get('moss_relora_merges','0'))>0:
        from .relora import resume_path
        if not hasattr(trainer,'relora_merge_every') or not resume_path(path).is_file():
            raise ValueError('MOSS continuation after a merge requires ReLoRA and its exact merged-base resume companion')
    if metadata.get('moss_dit_lora')=='false' and not non_external and read_record(metadata) is not None:
        text_only(metadata,non_external)
        if trainer.train_unet or trainer.config.get('train_adapter') is True:
            raise ValueError('MOSS VE-only continuation requires the same DiT adapter ownership')
        return
    spec=read_checkpoint_metadata(metadata)
    if (spec or {}).get('parent_grid'):
        from .relora import parent_source_digest
        original=getattr(trainer,'_moss_parent_lora_base_digest',None) or parent_source_digest(trainer.transformer)
        trainer._moss_parent_lora_base_digest=original
        if metadata.get('moss_parent_lora_base_sha256')!=original:
            raise ValueError('MOSS parent LoRA continuation requires the same equipped frozen base')
    validate_retired(metadata,spec)
    from api.param_defaults import TRAINING_DEFAULTS
    if hasattr(trainer,'relora_merge_every') and spec is not None and trainer.config.get('dit_rewiring_mode',TRAINING_DEFAULTS['dit_rewiring_mode'])=='inherit':
        from .training_options import artifact_topology
        if artifact_topology(trainer.model_path) is None:
            if trainer.config.get('dit_rewiring_spec') not in (None,spec):
                raise ValueError('MOSS resume requires the checkpoint topology without edits')
            trainer.config.update(dit_rewiring_mode='configure',dit_rewiring_spec=spec)
    configure_training_topology(trainer.transformer,trainer.config,resuming=True,resume_spec=spec)
    module=getattr(trainer.transformer,'rewiring_preservation',None)
    if module is not None:
        for key,value in module.regions.items():value.coarse_only.fill_(key in validate_retired(metadata,spec))


class TopologyTransaction:
    def __init__(self,model,files):
        from core.rewiring.adapters import resolve_adapter_topology
        self.model=model
        self.base=getattr(model,'_residual_unet_spec',None)
        self.original=getattr(model,'rewiring_preservation',None)
        self.required=resolve_adapter_topology(model,files,validate_topology_identity,preservation_payload=True)
        if self.required is not None and self.required.get('multiscale_regions') and self.base != self.required:
            raise ValueError('MOSS compact-state adapters require their equipped frozen base topology')
        if self.base is None and self.required is not None and any(not file.apply_to_unet for file in files):
            raise ValueError('MOSS native structural adapters require U-Net application')
        from core.rewiring.adapters import HybridPayloadTransaction
        self.hybrid=HybridPayloadTransaction(model,files,self.required,restore_topology)
        from .detail_adapters import Transaction as DetailTransaction
        self.detail=DetailTransaction(model,files,self.required)
        self.prepared=None
        owners=[]
        for file in files:
            values={key.removeprefix(NAME+'.'):value for key,value in file.tensors.items() if key.startswith(NAME+'.')}
            keys=validate_retired(file.metadata,self.required)
            if values:
                if not (self.required or {}).get('preserve_output'):raise ValueError('MOSS gates require output-preserving U-Net')
                if not file.apply_to_unet or file.strength!=1 or file.step_range is not None and tuple(file.step_range)!=(0,1000) or file.unet_layer_weights:
                    raise ValueError('MOSS structural gates require strength one and no step/block modulation')
                owners.append((file,values,keys))
        if len(owners)>1:raise ValueError('Only one MOSS U-Net gate payload owner can be selected')
        if owners:
            from core.rewiring.preservation import OutputPreservation
            file,values,keys=owners[0]
            self.prepared=OutputPreservation(self.required)
            view=nn.ParameterDict({key:value.gate for key,value in self.prepared.regions.items()})
            FullModulePayload(view).load_tensors(values)
            for key,value in self.prepared.regions.items():value.coarse_only.fill_(key in keys)
            reference=next(model.parameters())
            self.prepared.to(device=reference.device).requires_grad_(False).eval()
            file.tensors={key:value for key,value in file.tensors.items() if not key.startswith(NAME+'.')}
        elif self.required is not None and self.required.get('preserve_output') and self.original is None:
            raise ValueError('MOSS U-Net adapter is missing its preservation gates')
        self.installed=False

    def install(self):
        self.installed=True
        try:
            self.hybrid.install()
            self.detail.install()
            if self.prepared is not None:self.model.rewiring_preservation=self.prepared
            restore_topology(self.model,self.required)
        except BaseException:
            self.restore();raise

    def restore(self):
        if not self.installed:return
        if self.original is not None:self.model.rewiring_preservation=self.original
        elif hasattr(self.model,'rewiring_preservation'):del self.model.rewiring_preservation
        self.detail.restore()
        restore_topology(self.model,self.base)
        self.hybrid.restore()
        self.installed=False


def load_session(session,configs,model,component,extra_components=()):
    files=session.parse(configs)
    from .external_artifact import prepare_file
    for file in files:prepare_file(file)
    from .frozen_refiner import validate_metadata as validate_refiner
    for file in files:validate_refiner(file.metadata,model)
    from .control_text import KEY,split
    for file in files:
        if KEY in file.metadata:
            _,file.tensors=split(file.tensors,file.metadata)
            from .control_global import strip_text_metadata
            file.metadata=strip_text_metadata(file.metadata)
    from .lora import declared_paths
    if not any(item.name=='text_encoder' and item.module is not None and item.enabled for item in extra_components):
        if any(file.apply_to_text_encoder and any(path.startswith('text_encoder.') for path in declared_paths(file.tensors)) for file in files):
            raise ValueError('MOSS TE adapter requires a loaded text encoder component')
    from .native_io_adapters import validate_metadata
    for file in files:
        if file.apply_to_unet and not text_only(file.metadata,file.tensors):
            validate_metadata(file.metadata,model)
            from core.block_ops.ports import validate_binding
            validate_binding(file.metadata,model)
    from .convrot_training import validate_generation,install_generation
    validate_generation(files,model)
    from .fp8_base import prepare_generation,install_generation as install_fp8
    prepared_fp8=prepare_generation(files,model)
    structural=[file for file in files if not text_only(file.metadata,file.tensors)]
    transaction=TopologyTransaction(model,structural)
    from .partition_global import GenerationTransaction
    global_transaction=GenerationTransaction(session,files,model,transaction.required)
    components=[component,*extra_components]
    from .decomposed_materialization import GenerationBases
    floating=GenerationBases(session,files,model,components)
    if hasattr(floating,'record'):session.unload(components)
    floating.install()
    try:session.load(files,components)
    except BaseException:
        floating.restore();raise
    for owner in components:
        session.own_cleanup(owner,lambda name=owner.name:floating.restore(name))
    restore_execution=None;restore_convrot=None;restore_fp8=None;restore_visual=None
    try:
        transaction.install()
        from .relora_materialization import install_execution
        restore_execution=install_execution(session,files,components)
        restore_convrot=install_generation(session,files,model)
        restore_fp8=install_fp8(session,files,model,prepared_fp8)
        global_transaction.install()
        from .vision_adapters import install_generation as install_visual
        restore_visual=install_visual(session,files,components)
    except BaseException:
        if restore_visual is not None:restore_visual()
        global_transaction.restore()
        if restore_fp8 is not None:restore_fp8()
        if restore_convrot is not None:restore_convrot()
        if restore_execution is not None:restore_execution()
        transaction.restore()
        session.unload(components);raise
    session.own_cleanup(component,transaction.restore)
    session.own_cleanup(component,restore_execution)
    session.own_cleanup(component,restore_convrot)
    session.own_cleanup(component,restore_fp8)
    session.own_cleanup(component,global_transaction.restore)
    session.own_cleanup(component,restore_visual)
    return files


def text_only(metadata,keys):
    if metadata.get('moss_dit_lora')!='false':return False
    from .external_vision import PREFIX as EXTERNAL_PREFIX,read_record
    if read_record(metadata) is not None:keys=tuple(key for key in keys if not key.startswith(EXTERNAL_PREFIX))
    if not keys and metadata.get('moss_lora_layout') in ('paths-v1','paths-v2') and read_checkpoint_metadata(metadata) is None and not json.loads(metadata.get(RETIRED,'[]')):
        if read_record(metadata) is not None:return True
    if (metadata.get('moss_lora_layout')!='paths-v2' or not keys
            or read_checkpoint_metadata(metadata) is not None
            or json.loads(metadata.get(RETIRED,'[]'))
            or any(not key.startswith('lora_unet_text_encoder__') for key in keys)):
        raise ValueError('MOSS TE-only adapter cannot carry DiT targets or topology payloads')
    return True
