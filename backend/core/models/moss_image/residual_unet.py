"""MOSS joint-stream transport over the shared residual U-Net runtime."""
import math
import torch
from core.rewiring.spec import build_preset_spec, validate_model_identity
from core.rewiring.training import NO_RESUME_SPEC


def native_config(config):
    from .model import validate_config, CONFIG_FIELDS
    source=dict(config.config) if hasattr(config,'config') else dict(config)
    return validate_config({key:source[key] for key in CONFIG_FIELDS})


def validate_topology_identity(spec,config):
    config=native_config(config)
    spec=validate_model_identity(spec,'moss_image',[dict(name='main',block_count=config['num_layers'])],config)
    if spec['method']!='residual_delta_unet':
        raise ValueError('MOSS currently supports residual-delta U-Net; learned hybrid modules are pending')
    if spec.get('parent_grid'):
        from core.models.components.parent_grid import ParentGrid
        if config['latent_channels']%4 or ParentGrid.read(spec['parent_grid']).dimensions!=2:
            raise ValueError('MOSS parent IO requires outer-packed 2x2 image latents')
    return spec


def spatial_alignment(model):
    factors={};height=width=1
    for region in (getattr(model,'_residual_unet_spec',None) or {}).get('regions',[]):
        ph,pw=factors.get(region['parent'],(1,1));h,w=region['down_factor']
        factors[region['id']]=(ph*h,pw*w)
        height,width=math.lcm(height,ph*h),math.lcm(width,pw*w)
    parent=(getattr(model,'_residual_unet_spec',None) or {}).get('parent_grid')
    if parent:
        from core.models.components.parent_grid import ParentGrid
        up,down=ParentGrid.read(parent).ratio
        height,width=(value*down//math.gcd(up,value*down) for value in (height,width))
    return height,width


def restore_topology(model,spec):
    from core.rewiring.preservation import install
    if spec is not None:spec=validate_topology_identity(spec,model)
    install(model,spec)
    if spec is None:model.__dict__.pop('_residual_unet_spec',None)
    else:model._residual_unet_spec=spec


def model_topology_metadata(model):
    from core.rewiring.spec import checkpoint_metadata
    spec=getattr(model,'_residual_unet_spec',None)
    return {} if spec is None else checkpoint_metadata(validate_topology_identity(spec,model))


def default_topology(config):
    from api.param_defaults import DIT_REWIRING_PRESETS
    from core.rewiring.spec import OPERATORS
    config=native_config(config);preset=DIT_REWIRING_PRESETS['moss_image']
    if config['num_layers']!=preset['block_count']:return None
    return build_preset_spec('moss_image',[dict(name='main',block_count=config['num_layers'])],
        [dict(region,**OPERATORS) for region in preset['regions']],config)


def configure_training_topology(model,config,*,resuming=False,pending_adapter_resume=False,
                                resume_spec=NO_RESUME_SPEC,install=True):
    from core.rewiring.training import resolve_training_topology
    return resolve_training_topology(model,config,'moss_image',validate_topology_identity,
        restore_topology,default_topology,resuming=resuming,pending_adapter_resume=pending_adapter_resume,
        resume_spec=resume_spec,install=install)


def run_joint(model,hidden,rope,modulation,height,width,skip_layers,*,control=None,control_features=None,control_strength=1.):
    from core.rewiring.runtime import run_rewired_stream
    spec=validate_topology_identity(model._residual_unet_spec,model)
    count=height*width;prefix=hidden.shape[1]-count
    text_rope=rope[:,count:]
    transported=torch.cat((hidden[:,count:],hidden[:,:count]),1)
    controlled=control_features is not None and bool(control_strength)
    context=(rope,height,width) if controlled else rope
    def coarse_context(context,value,h,w,_prefix):
        generated=model.rope(h,w,prefix,value.device).to(value.dtype)
        current=torch.cat((generated[:,:h*w],text_rope),1)
        return (current,h,w) if controlled else current
    def execute(index,value,current_rope,prefix=prefix):
        if index in skip_layers:return value
        native=torch.cat((value[:,prefix:],value[:,:prefix]),1)
        if controlled:
            current_rope,h,w=current_rope
            native=control.apply_block(native,control_features,index,h,w,control_strength)
        layer=model.layers[index]
        if model.training and model.gradient_checkpointing and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            result=checkpoint(layer,native,current_rope,modulation,use_reentrant=False)
        else:result=layer(native,current_rope,modulation)
        images=value.shape[1]-prefix
        return torch.cat((result[:,images:],result[:,:images]),1)
    result=run_rewired_stream(transported,spec,'main',height,width,prefix,context,execute,coarse_context,
        preservation=getattr(model,'rewiring_preservation',None),owner=model,context_image_first=True)
    return torch.cat((result[:,prefix:],result[:,:prefix]),1)


def parameter_counts(config,spec=None):
    from .model import MOSSImageTransformer
    with torch.device('meta'):model=MOSSImageTransformer(**native_config(config))
    counts=[sum(parameter.numel() for parameter in block.parameters()) for block in model.layers]
    native=sum(parameter.numel() for parameter in model.parameters())
    if spec is not None:restore_topology(model,spec)
    total=sum(parameter.numel() for parameter in model.parameters())
    return dict(scope='native_dit_with_topology' if total!=native else 'native_dit',source='meta_module_census',total=total,shared=total-sum(counts),added=total-native,
        blocks=[dict(stream='main',index=index,count=value) for index,value in enumerate(counts)])
