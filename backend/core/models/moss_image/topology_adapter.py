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
    model=adapter.trainer.transformer;view=gate_view(model)
    if view is not None:
        from core.training.adapters.base_adapter import LORA_COMPONENT_UNET
        view.requires_grad_(bool(adapter.trainer.train_unet))
        adapter.register_lora_layer(layers,NAME,FullModulePayload(view),LORA_COMPONENT_UNET)


def prepare_resume(trainer,path):
    from safetensors import safe_open
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
    if int(metadata.get('moss_relora_merges','0'))>0:
        from .relora import resume_path
        if not hasattr(trainer,'relora_merge_every') or not resume_path(path).is_file():
            raise ValueError('MOSS continuation after a merge requires ReLoRA and its exact merged-base resume companion')
    spec=read_checkpoint_metadata(metadata)
    if (spec or {}).get('parent_grid'):
        from .relora import base_digest
        original=base_digest(trainer.transformer)
        trainer._moss_parent_lora_base_digest=original
        if metadata.get('moss_parent_lora_base_sha256')!=original:
            raise ValueError('MOSS parent LoRA continuation requires the same equipped frozen base')
    validate_retired(metadata,spec)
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
        from core.rewiring.adapters import HybridPayloadTransaction
        self.hybrid=HybridPayloadTransaction(model,files,self.required,restore_topology)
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
            if self.prepared is not None:self.model.rewiring_preservation=self.prepared
            restore_topology(self.model,self.required)
        except BaseException:
            self.restore();raise

    def restore(self):
        if not self.installed:return
        if self.original is not None:self.model.rewiring_preservation=self.original
        elif hasattr(self.model,'rewiring_preservation'):del self.model.rewiring_preservation
        restore_topology(self.model,self.base)
        self.hybrid.restore()
        self.installed=False


def load_session(session,configs,model,component):
    files=session.parse(configs)
    transaction=TopologyTransaction(model,files)
    session.load(files,[component])
    try:transaction.install()
    except BaseException:
        session.unload([component]);raise
    session.own_cleanup(component,transaction.restore)
