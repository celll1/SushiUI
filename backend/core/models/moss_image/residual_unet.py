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
    if spec['method']=='hybrid_unet_ssdit' and spec['stream_widths']!={'main':config['dim']}:
        raise ValueError('MOSS hybrid stream width differs from native blocks')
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
    from .spatial_operators import alignment
    ah,aw=alignment(model)
    return math.lcm(height,ah),math.lcm(width,aw)


def restore_topology(model,spec):
    from core.rewiring.preservation import install
    if spec is not None:spec=validate_topology_identity(spec,model)
    install(model,spec)
    if spec is None:
        model.__dict__.pop('_residual_unet_spec',None)
        model.__dict__.pop('_hybrid_initialization',None)
        if hasattr(model,'rewiring_modules'):del model.rewiring_modules
    else:
        if spec['method']=='hybrid_unet_ssdit':
            from core.rewiring.hybrid_modules import HybridModules
            existing=getattr(model,'rewiring_modules',None)
            if existing is None:
                reference=next(model.parameters())
                with torch.device(reference.device):model.add_module('rewiring_modules',HybridModules(spec).to(dtype=reference.dtype))
            elif existing.declaration['module_layout_sha256']!=spec['module_layout_sha256']:
                raise ValueError('Changing MOSS hybrid modules requires an explicit fresh model')
            else:existing.declaration=spec
        elif hasattr(model,'rewiring_modules'):
            del model.rewiring_modules
            model.__dict__.pop('_hybrid_initialization',None)
        model._residual_unet_spec=spec


def model_topology_metadata(model):
    from core.rewiring.spec import checkpoint_metadata
    spec=getattr(model,'_residual_unet_spec',None)
    from core.rewiring.provenance import model_metadata
    metadata={} if spec is None else checkpoint_metadata(validate_topology_identity(spec,model))
    return dict(metadata,**model_metadata(model))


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


def run_joint(model,hidden,rope,modulation,height,width,skip_layers,*,control=None,control_features=None,control_strength=1.,attention_context=None,repa_sample=0,partition=None,detail_condition=None):
    from core.rewiring.runtime import run_rewired_stream
    spec=validate_topology_identity(model._residual_unet_spec,model)
    height_full,width_full=height,width
    count=height*width;prefix=hidden.shape[1]-count
    text_rope=rope[:,count:]
    transported=torch.cat((hidden[:,count:],hidden[:,:count]),1)
    controlled=control_features is not None and bool(control_strength)
    from .training_depth import unet_state,unet_kept,control_backward_input
    depth_state=unet_state(model,height,width,hidden.device)
    if controlled:transported=control_backward_input(transported,depth_state)
    if depth_state is not None and (skip_layers or attention_context is not None):
        raise ValueError('MOSS U-Net training depth cannot share guidance attention overrides')
    def coarse_context(context,value,h,w,_prefix):
        from .partition import coarse_coordinates
        coordinates=coarse_coordinates(partition,height,width,h,w)
        kwargs={} if coordinates is None else dict(partition=coordinates)
        generated=(model.rope(h,w,prefix,value.device,**kwargs).to(value.dtype) if attention_context is None
            else attention_context.rope(model,h,w,value.device,value.dtype))
        current=torch.cat((generated[:,:h*w],text_rope),1)
        return current
    # Encoder replay outlives the refiner conditioning/checkpoint-limit contexts.
    phase_blocks={i for region in spec['regions'] if region['id'] in spec.get('phase_regions',()) for i in range(region['start_block'],region['end_block'])}
    checkpointed=tuple(model._should_checkpoint_block(i) for i in range(len(model.layers)))
    def execute(index,value,current_rope,prefix=prefix,height=height,width=width):
        if index in skip_layers or depth_state is not None and depth_state['drop'] is not None and depth_state['drop'][index]:return value
        native=torch.cat((value[:,prefix:],value[:,:prefix]),1)
        uncontrolled=native
        spans=None if depth_state is None else depth_state['folded']
        folded=spans is not None and (index<spans[0] or index>=len(model.layers)-spans[1])
        if controlled:
            if folded:
                with torch.no_grad():conditioned=control.apply_block(native,control_features,index,height,width,control_strength)
                native=conditioned+(uncontrolled-uncontrolled.detach())
            else:native=control.apply_block(native,control_features,index,height,width,control_strength)
        phase=index in phase_blocks
        native_prefix=prefix
        if phase and prefix:
            images=height*width
            native=torch.cat((native[:,:images],native[:,images:].repeat_interleave(4,1)),1)
            current_rope=torch.cat((current_rope[:,:images],current_rope[:,images:].repeat_interleave(4,1)),1)
            native_prefix=4*prefix
        full=native;kept=unet_kept(depth_state,index,height,width)
        if kept is not None:
            indices=torch.cat((kept,torch.arange(height*width,native.shape[1],device=native.device)))
            native=native.index_select(1,indices);current_rope=current_rope.index_select(1,indices)
        layer=model.layers[index]
        from .spatial_operators import origin_for
        origin=origin_for(partition,height_full,width_full,height,width)
        layer_kwargs=dict(operator_grid=(height,width,native_prefix,origin),operator_caption_copies=4 if phase else 1)
        if attention_context is not None:layer_kwargs['attention_context']=attention_context.at_prefix(native_prefix)
        if folded:
            with torch.no_grad():teacher=layer(native,current_rope,modulation,**layer_kwargs)
            result=teacher+(native-native.detach())
        elif checkpointed[index]:
            from .checkpointing import checkpoint
            from .block_offload import checkpoint_context
            result=checkpoint(model,layer,native,current_rope,modulation,use_reentrant=False,**checkpoint_context(model),**layer_kwargs)
        else:result=layer(native,current_rope,modulation,**layer_kwargs)
        if kept is not None:result=full.index_copy(1,indices,result)
        if phase and prefix:
            images=height*width
            result=torch.cat((result[:,:images],result[:,images:].unflatten(1,(prefix,4)).mean(2)),1)
        if depth_state is not None and depth_state['rate'] and index in depth_state['eligible']:
            result=uncontrolled+(result-uncontrolled)/(1-depth_state['rate'])
        from .repa import record as record_repa
        if not folded and (depth_state is None or not depth_state['ratio'] or not depth_state['start']<=index<depth_state['end']):
            record_repa(model,repa_sample,index,result,height,width)
        images=value.shape[1]-prefix
        return torch.cat((result[:,images:],result[:,:images]),1)
    common=dict(preservation=getattr(model,'rewiring_preservation',None),owner=model,context_image_first=True,context_sequence_axis=1,detail_condition=detail_condition)
    if spec['method']=='hybrid_unet_ssdit':
        modules=getattr(model,'rewiring_modules',None)
        if modules is None or modules.declaration!=spec:raise ValueError('MOSS hybrid modules disagree with the topology')
        conductor=getattr(model,'_layer_offload_conductor',None)
        result=modules.forward_stream(transported,'main',height,width,prefix,rope,execute,coarse_context,
            checkpoint_modules=model.gradient_checkpointing,allow_encoder_replay=conductor is None or getattr(conductor,'_closed',False) or getattr(conductor,'conventional_backward',False),**common)
    else:result=run_rewired_stream(transported,spec,'main',height,width,prefix,rope,execute,coarse_context,checkpoint_detail=model.gradient_checkpointing,**common)
    return torch.cat((result[:,prefix:],result[:,:prefix]),1)


def parameter_counts(config,spec=None,operators=()):
    from .model import MOSSImageTransformer
    with torch.device('meta'):model=MOSSImageTransformer(**native_config(config))
    native=sum(parameter.numel() for parameter in model.parameters())
    if operators:
        from core.block_ops.ports import install
        install(model,'moss_image',operators)
    counts=[sum(parameter.numel() for parameter in block.parameters()) for block in model.layers]
    if spec is not None:restore_topology(model,spec)
    total=sum(parameter.numel() for parameter in model.parameters())
    parts={key:sum(parameter.numel() for parameter in getattr(model,name,torch.nn.Module()).parameters())
        for key,name in (('hybrid','rewiring_modules'),('detail_skip','rewiring_detail_gates'),('preservation','rewiring_preservation'))}
    if operators:parts['block_operators']=sum(p.numel() for layer in model.layers if hasattr(layer,'spatial_operator') for p in layer.spatial_operator.parameters())
    if hasattr(model,'rewiring_multiscale'):parts['multiscale']=sum(p.numel() for p in model.rewiring_multiscale.parameters())
    if hasattr(model,'rewiring_phase_lift'):parts['phase_lift']=sum(p.numel() for p in model.rewiring_phase_lift.parameters())
    return dict(scope='native_dit_with_topology' if total!=native else 'native_dit',source='meta_module_census',total=total,shared=total-sum(counts),added=total-native,topology_parameters=parts,
        blocks=[dict(stream='main',index=index,count=value) for index,value in enumerate(counts)])
