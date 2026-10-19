"""Transactional full spatial input folding before legacy MOSS clean fitting."""
from contextlib import contextmanager
from copy import deepcopy
import torch

FORMAT='moss-clean-legacy-input-v1'


def read(value):
    from .model import validate_config
    from .residual_unet import validate_topology_identity
    from core.rewiring.spec import rebase_spec
    fields={'format','input_width','output_channels','input_operator','source_config','target_config','source_topology','target_topology','global_projection_bias'}
    if (not isinstance(value,dict) or set(value) not in (fields,fields|{'parent_input'}) or value['format']!=FORMAT
            or value['input_operator']!='full-spatial-estimated-noise-fold'
            or type(value['global_projection_bias']) is not bool
            or any(type(value[k]) is not int or value[k]<1 for k in ('input_width','output_channels'))):
        raise ValueError('Invalid MOSS legacy clean input receipt')
    source=validate_config(value['source_config']);target=validate_config(value['target_config'])
    if (source['latent_channels']!=value['input_width']*4 or target['latent_channels']!=value['output_channels']*4
            or dict(source,latent_channels=target['latent_channels'])!=target):
        raise ValueError('Legacy clean input receipt changes the hidden model')
    a,b=value['source_topology'],value['target_topology']
    if (a is None)!=(b is None):raise ValueError('Legacy clean input receipt drops its topology')
    if a is not None:
        a=validate_topology_identity(a,source);b=validate_topology_identity(b,target)
        if b!=rebase_spec(a,target):raise ValueError('Legacy clean input receipt changes hidden operators')
    if bool((a or {}).get('parent_grid'))!=('parent_input' in value) or 'parent_input' in value and value['parent_input']!='spatial_v1':
        raise ValueError('Legacy clean receipt disagrees with its full spatial Parent input')
    return deepcopy(value)


@contextmanager
def target_input(model,*,native_record=None):
    from .clean_io_conversion import validate_source
    from .target_channel_io import MossTargetChannelIO,fuse
    from .native_io_structure import snapshot,restore
    from .residual_unet import native_config
    pair=validate_source(model,allow_legacy=True,native_record=native_record)
    if isinstance(pair,dict):
        from core.models.components import native_codec_io
        previous=native_codec_io.declaration(model)
        missing=object();identity=model.__dict__.get('_moss_codec_artifact_identity',missing)
        weight=model.final_linear_video.weight.detach().clone()
        declaration=dict(native_codec_io.identity_declaration(pair),channel_io='target_channels_v1')
        with torch.random.fork_rng(devices=[]):replacement=MossTargetChannelIO(declaration,model.config.dim,2)
        replacement.to(model.final_linear_video.weight)
        replacement.calibrated.fill_(True);replacement._ready=True
        for parameter in replacement.parameters():parameter.requires_grad_(model.final_linear_video.weight.requires_grad)
        replacement.eval()
        model.__dict__.pop(native_codec_io.ATTR,None)
        model.vae_latent_bridge=replacement
        try:yield None
        except BaseException:
            del model.vae_latent_bridge
            model.final_linear_video.weight.data.copy_(weight)
            if previous is not None:setattr(model,native_codec_io.ATTR,previous)
            if identity is missing:model.__dict__.pop('_moss_codec_artifact_identity',None)
            else:model._moss_codec_artifact_identity=identity
            raise
        return
    if isinstance(pair,MossTargetChannelIO):
        yield None
        return
    structure=snapshot(model);config=model._internal_dict
    originals={name:model._modules.get(name) for name in ('video_embedder','final_linear_video','vae_latent_bridge','moss_partition_global_adapter')}
    weights={name:{key:value.detach().clone() for key,value in originals[name].state_dict().items()}
             for name in ('video_embedder','final_linear_video')}
    missing=object();identity=model.__dict__.get('_moss_codec_artifact_identity',missing)
    source_config=native_config(model);source_topology=deepcopy(getattr(model,'_residual_unet_spec',None))
    try:
        with torch.random.fork_rng(devices=[]):fuse(model,pair)
        model.vae_latent_bridge.train(pair.training)
        for name in ('video_embedder','final_linear_video'):
            layer,old=getattr(model,name),originals[name]
            layer.train(old.training)
            for key,parameter in layer.named_parameters():parameter.requires_grad_(dict(old.named_parameters())[key].requires_grad)
        previous=originals['moss_partition_global_adapter'];current=getattr(model,'moss_partition_global_adapter',None)
        if previous is not None:
            current.summary_queries=previous.summary_queries;current.out=previous.out;current.training=previous.training
            for name in ('key','value','query'):
                old,new=getattr(previous,name),getattr(current,name)
                new.training=old.training
                for key,parameter in new.named_parameters():parameter.requires_grad_(dict(old.named_parameters())[key].requires_grad)
        model.__dict__.pop('_moss_codec_artifact_identity',None)
        record=dict(format=FORMAT,input_width=source_config['latent_channels']//4,output_channels=pair.declaration['new_channels'],
            input_operator='full-spatial-estimated-noise-fold',source_config=source_config,target_config=native_config(model),
            source_topology=source_topology,target_topology=deepcopy(getattr(model,'_residual_unet_spec',None)),
            global_projection_bias=previous is not None and previous.projection_bias)
        if source_topology and source_topology.get('parent_grid'):record['parent_input']='spatial_v1'
        receipt=read(record)
        yield receipt
    except BaseException:
        for name,module in originals.items():
            if module is None:model._modules.pop(name,None)
            else:setattr(model,name,module)
        for name,state in weights.items():getattr(model,name).load_state_dict(state,strict=True)
        model._internal_dict=config;restore(model,structure)
        if identity is missing:model.__dict__.pop('_moss_codec_artifact_identity',None)
        else:model._moss_codec_artifact_identity=identity
        raise
