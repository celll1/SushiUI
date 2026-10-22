"""Iris patch-grid rewiring with native text-prefix and PiT ownership."""
from dataclasses import asdict
from types import MethodType
import torch
import torch.nn.functional as F
from core.rewiring.spec import validate_model_identity,checkpoint_metadata
from core.rewiring.runtime import run_rewired_stream
from .checkpointing import run_region
from .vendor.models.dit import IrisOutput


def native_config(config):
    return asdict(config) if not isinstance(config,dict) else dict(config)


def streams(config):
    cfg=native_config(config)
    result=[{'name':'main','block_count':cfg['depth']}]
    pixel=cfg['pixel']
    if pixel is not None and pixel.get('enabled',True) and pixel['depth']:
        result.append({'name':'pixel','block_count':pixel['depth']})
    return result


def stream_widths(config):
    cfg=native_config(config)
    result={'main':cfg['hidden_size']}
    pixel=cfg['pixel']
    if pixel is not None and pixel.get('enabled',True) and pixel['depth']:
        result['pixel']=cfg['patch_size']**2*pixel['hidden_size']
    return result


def validate_topology_identity(spec,config):
    cfg=native_config(config)
    spec=validate_model_identity(spec,'iris_3b',streams(cfg),cfg)
    if spec['method']=='hybrid_unet_ssdit' and spec['stream_widths']!=stream_widths(cfg):
        raise ValueError('Hybrid Iris stream widths differ from native patch ownership')
    return spec


def restore_topology(model,spec):
    if spec is None:
        model.__dict__.pop('_residual_unet_spec',None)
        model.__dict__.pop('_hybrid_initialization',None)
        if hasattr(model,'rewiring_modules'):del model.rewiring_modules
        if getattr(model.forward,'__func__',None) is rewired_forward:model.__dict__.pop('forward',None)
        return
    spec=validate_topology_identity(spec,model.cfg)
    model.config=native_config(model.cfg)
    if spec['method']=='hybrid_unet_ssdit':
        from core.rewiring.hybrid_modules import HybridModules
        existing=getattr(model,'rewiring_modules',None)
        if existing is None:
            reference=next(model.parameters())
            model.add_module('rewiring_modules',HybridModules(spec).to(device=reference.device,dtype=reference.dtype))
        elif existing.declaration['module_layout_sha256']!=spec['module_layout_sha256']:
            raise ValueError('Changing Iris hybrid modules requires a fresh model')
        else:existing.declaration=spec
    elif hasattr(model,'rewiring_modules'):
        del model.rewiring_modules
        model.__dict__.pop('_hybrid_initialization',None)
    model._residual_unet_spec=spec
    model.forward=MethodType(rewired_forward,model)


def model_topology_metadata(model):
    spec=getattr(model,'_residual_unet_spec',None)
    from core.rewiring.provenance import model_metadata
    metadata = {} if spec is None else checkpoint_metadata(validate_topology_identity(spec,model.cfg))
    return dict(metadata, **model_metadata(model))


def _uncached_stream(model,hidden,stream,grid,prefix,context,execute,coarse):
    spec=model._residual_unet_spec
    if spec['method']=='hybrid_unet_ssdit':
        modules=model.rewiring_modules
        if modules.declaration!=spec:raise ValueError('Iris hybrid modules disagree with topology')
        from .checkpointing import training_replay_enabled
        checkpoint=training_replay_enabled(model) and model.activation_checkpointing!='none'
        offload=getattr(model,'_iris_checkpoint_offload',None)
        return modules.forward_stream(hidden,stream,*grid,prefix,context,execute,coarse,
            checkpoint_modules=checkpoint,checkpoint_offload=checkpoint and offload is not None,
            checkpoint_offload_pin_memory=offload=='pinned')
    return run_rewired_stream(hidden,spec,stream,*grid,prefix,context,execute,coarse)


def _stream(model,hidden,stream,grid,prefix,context,execute,coarse):
    frame=getattr(model,"_iris_fbcache_frame",None) if stream=="main" else None
    run=lambda callback:_uncached_stream(model,hidden,stream,grid,prefix,context,callback,coarse)
    return run(execute) if frame is None else frame.rewired(hidden,prefix,execute,run)


def _capture(value,grid,target):
    if grid==target:return value
    image=value.transpose(1,2).reshape(value.shape[0],value.shape[2],*grid)
    return F.interpolate(image.float(),size=target,mode='bilinear',align_corners=False).to(value.dtype).flatten(2).transpose(1,2)


def rewired_forward(model,x,t,y,capture=(),y_mask=None,partition_input=None,control_context=None,block_capture=None):
    # Native pre/post-processing follows vendor/models/dit.py at the pinned revision.
    if getattr(model, '_residual_unet_spec', None) is None:
        return type(model).forward(model, x, t, y, capture=capture, y_mask=y_mask,partition_input=partition_input,control_context=control_context,block_capture=block_capture)
    validate_topology_identity(model._residual_unet_spec,model.cfg)
    cfg=model.cfg;p=cfg.patch_size
    batch,_,height,width=x.shape
    if height%p or width%p:raise ValueError('Iris pixels must align to patch stride')
    grid=(height//p,width//p);patches=grid[0]*grid[1]
    from .partition import region_rope,validate_input
    if partition_input is not None:validate_input(partition_input,grid)
    from .control_network import prepare_context,controlled_block
    control_context=prepare_context(model,x,control_context,partition_input,time=t,text=y,mask=y_mask)
    s=model.s_embedder(F.unfold(x,kernel_size=p,stride=p).transpose(1,2))
    from .partition_global import inject
    s=inject(model,x,s,partition_input)
    t_emb=model.t_embedder(t);cond=F.silu(t_emb)
    y=y[:,:cfg.text_len]
    if model._adapter_needs_mask:
        if y_mask is None:raise ValueError('Iris masked text adapter requires y_mask')
        y=model.y_embedder(y,y_mask[:,:cfg.text_len])
    else:y=model.y_embedder(y)
    if model.y_pos_embedding is not None:y=y+model.y_pos_embedding[:,:y.shape[1]].to(y.dtype)
    prefix=y.shape[1];rope_txt=model._fetch_rope_txt(prefix,x.device)
    from .checkpointing import main_policy,training_replay_enabled
    policy=model.activation_checkpointing if training_replay_enabled(model) else 'none'
    every=model.ac_selective_every;features={}
    def coarse_main(context,value,h,w,text_count):
        return region_rope(model,(h,w),value.device,"main",partition_input),(h,w)
    def execute_main(index,value,context):
        rope,current_grid=context
        image,text=run_region(model,controlled_block(model.blocks[index],control_context,stream="blocks",index=index,grid=current_grid),(value[:,prefix:],value[:,:prefix],cond,rope,rope_txt),main_policy(model,policy,index),index,every)
        if block_capture is not None:block_capture(f"blocks.{index}",image)
        if index+1 in capture:features[index+1]=_capture(image,current_grid,grid)
        return torch.cat((text,image),dim=1)
    tokens=_stream(model,torch.cat((y,s),dim=1),'main',grid,prefix,
        (region_rope(model,grid,x.device,"main",partition_input),grid),execute_main,coarse_main)
    s=F.silu(t_emb+tokens[:,prefix:])
    if model.pixel_blocks is None:
        folded=model.final_layer(s).transpose(1,2)
    else:
        pixels=model.pixel_embedder(x).reshape(batch,patches,-1)
        def coarse_pixel(context,value,h,w,text_count):
            current_cond,_,old_grid=context
            values=current_cond.transpose(1,2).reshape(batch,-1,*old_grid)
            current_cond=F.avg_pool2d(values,(old_grid[0]//h,old_grid[1]//w)).flatten(2).transpose(1,2)
            return current_cond,region_rope(model,(h,w),value.device,"pixel",partition_input),(h,w)
        def execute_pixel(index,value,context):
            current_cond,rope,current_grid=context
            count=current_grid[0]*current_grid[1]
            shaped=value.reshape(batch*count,p*p,cfg.pixel.hidden_size)
            output=run_region(model,controlled_block(model.pixel_blocks[index],control_context,stream="pixel_blocks",index=index,grid=current_grid),(shaped,current_cond.reshape(batch*count,-1),rope,current_grid),policy,index,every)
            if block_capture is not None:block_capture(f"pixel_blocks.{index}",output)
            return output.reshape(batch,count,-1)
        pixels=_stream(model,pixels,'pixel',grid,0,(s,region_rope(model,grid,x.device,"pixel",partition_input),grid),execute_pixel,coarse_pixel)
        out=model.final_layer(pixels.reshape(batch*patches,p*p,cfg.pixel.hidden_size))
        folded=out.reshape(batch,patches,p*p,-1).permute(0,3,2,1).reshape(batch,-1,patches)
    return IrisOutput(x=F.fold(folded,output_size=(height,width),kernel_size=p,stride=p),features=features)


def default_topology(config):
    from copy import deepcopy
    from api.param_defaults import DIT_REWIRING_PRESETS
    from core.rewiring.spec import build_spec,OPERATORS
    cfg=native_config(config);preset=deepcopy(DIT_REWIRING_PRESETS['iris_3b'])
    if cfg['depth']!=preset['block_count'] or cfg['pixel'] is None or not cfg['pixel'].get('enabled',True) or cfg['pixel']['depth']!=preset['pixel_block_count']:
        return None
    return validate_topology_identity(build_spec('iris_3b',streams(cfg),
        [dict(region,**OPERATORS) for region in preset['regions']],cfg),cfg)


def configure_training_topology(model,config,**kwargs):
    from core.rewiring.training import resolve_training_topology
    model.config=native_config(model.cfg)
    return resolve_training_topology(model,config,'iris_3b',validate_topology_identity,
        restore_topology,default_topology,**kwargs)


def generation_dimension_multiples(model):
    import math
    height=width=model.cfg.patch_size
    spec=getattr(model,'_residual_unet_spec',None)
    if spec is not None:
        spec=validate_topology_identity(spec,model.cfg)
        factors={}
        for region in spec['regions']:
            ph,pw=factors[region['parent']] if region['parent'] else (1,1)
            fh,fw=region['down_factor'];factors[region['id']]=(ph*fh,pw*fw)
            height=math.lcm(height,model.cfg.patch_size*ph*fh)
            width=math.lcm(width,model.cfg.patch_size*pw*fw)
    return dict(width=width,height=height)


def generation_model_info(model):
    from core.rewiring.parameters import parameter_counts
    return dict(generation_dimension_multiples=generation_dimension_multiples(model),
        generation_style_block_max=len(model.blocks)-1,
        generation_block_swap_max=len(model.blocks)+len(model.pixel_blocks or [])-1,
        dit_rewiring_spec=getattr(model,'_residual_unet_spec',None),
        dit_rewiring_token_stride=model.cfg.patch_size,
        dit_rewiring_parameter_counts=parameter_counts('iris_3b',native_config(model.cfg)))
