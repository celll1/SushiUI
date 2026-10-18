"""Physical-codec crop-mask data and weighted flow objectives for MOSS Control."""
from io import BytesIO
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from api.param_defaults import TRAINING_DEFAULTS as D
from core.models.components.vae_registry import _unpack_2x2

KEYS=tuple(key for key in D if key.startswith('outpaint_'))
POLICY='raw_codec_area_coverage_known_v1'


def options(owner):
    if isinstance(owner,dict):return {key:owner.get(key,D[key]) for key in KEYS}
    return {key:getattr(owner,key,getattr(owner,'config',{}).get(key,D[key])) for key in KEYS}


def validate(config):
    values=options(config)
    for key,value in values.items():
        if key in ('outpaint_mask_channel','outpaint_loss_normalize'):
            if type(value) is not bool:raise ValueError(f'MOSS {key} must be boolean')
        elif key=='outpaint_seam_ring_width':
            if type(value) is not int or value not in (1,2):raise ValueError('MOSS seam ring width must be 1 or 2')
        elif isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f'MOSS {key} must be finite and nonnegative')
    if not 0<values['outpaint_crop_min_area']<=values['outpaint_crop_max_area']<=1:
        raise ValueError('MOSS outpaint crop area must satisfy 0 < min <= max <= 1')
    if any(values[key]>1 for key in ('outpaint_edge_anchor_prob','outpaint_corner_anchor_prob')):
        raise ValueError('MOSS outpaint anchor probabilities must be in [0,1]')
    if values['outpaint_known_loss_weight']>=.5:
        raise ValueError('MOSS known-region loss weight must be below 0.5')
    if values['outpaint_edge_feather_min_px']>values['outpaint_edge_feather_max_px']:
        raise ValueError('MOSS outpaint feather range must be ordered')


def weight_map(gate,raw_size,values):
    coverage=F.interpolate(torch.as_tensor(1-gate,dtype=torch.float32)[None,None],size=raw_size,mode='area')
    known=coverage>.5
    weight=values['outpaint_known_loss_weight']+(1-values['outpaint_known_loss_weight'])*(1-coverage)
    ring=(F.max_pool2d(known.float(),3,1,1)>.5)&~known
    weight=weight+values['outpaint_seam_loss_boost']*ring
    if values['outpaint_seam_ring_width']==2:
        second=(F.max_pool2d(known.float(),5,1,2)>.5)&~known&~ring
        weight=weight+.5*values['outpaint_seam_loss_boost']*second
    return torch.cat((weight,known.float()),1)


def build_condition(trainer,image,width,height,epoch,identity,details=None):
    from core.training.crop_planner import OutpaintControlPlanner
    from core.training.image_preprocessing import flatten_to_rgb
    from core.utils.crop_mask_condition import build_crop_mask_condition
    from .vae_alignment import latent_geometry
    values=options(trainer)
    planner=OutpaintControlPlanner(seed=int(trainer.run_seed),min_area=values['outpaint_crop_min_area'],
        max_area=values['outpaint_crop_max_area'],edge_anchor_prob=values['outpaint_edge_anchor_prob'],
        corner_anchor_prob=values['outpaint_corner_anchor_prob'],edge_feather_min_px=values['outpaint_edge_feather_min_px'],
        edge_feather_max_px=values['outpaint_edge_feather_max_px'])
    pixels=np.array(flatten_to_rgb(image).resize((width,height),Image.Resampling.LANCZOS))
    rect=planner.rect_for(epoch,identity,width,height)
    feather=planner.feather_for(epoch,identity)
    condition,gate=build_crop_mask_condition(pixels,rect,(width,height),edge_feather_px=feather)
    if details is not None:details.update(source=str(identity),epoch=epoch,seed=int(trainer.run_seed),rect=list(rect),feather_px=feather,mask_policy=POLICY)
    if not values['outpaint_mask_channel']:condition=condition[:,:,:3]
    stride=latent_geometry(trainer.transformer)[1]//2
    if height%stride or width%stride:raise ValueError('MOSS outpaint canvas must align to its raw codec grid')
    return torch.from_numpy(condition).permute(2,0,1)[None],weight_map(gate,(height//stride,width//stride),values)


def training_condition(trainer,item,width,height,epoch):
    data=item.get('_danbooru_image_bytes')
    source=BytesIO(data) if data is not None else item['image_path']
    with Image.open(source) as image:
        from .control_crop import aligned_image
        result=build_condition(trainer,aligned_image(image,item,width,height),width,height,epoch,item.get('_moss_online_identity',str(item['image_path'])))
        if data is not None and getattr(trainer,'_moss_outpaint_preview_source',None) is None:
            trainer._moss_outpaint_preview_source=(image.convert('RGB').resize((width,height),Image.Resampling.LANCZOS),str(item['image_path']))
    if data is not None:item['_danbooru_image_bytes']=None
    return result


def recipe(trainer):
    return json.dumps(dict(format='moss-outpaint-condition-v1',mask_policy=POLICY,options=options(trainer)),sort_keys=True)


def reduce_error(trainer,prediction,target,maps):
    error=_unpack_2x2(prediction.float()-target.float())
    if maps.shape!=(error.shape[0],2,*error.shape[-2:]):raise ValueError('MOSS outpaint maps must match the raw codec grid')
    maps=maps.to(error)
    if not torch.isfinite(maps).all() or torch.any(maps[:,0]<0) or not torch.all((maps[:,1]==0)|(maps[:,1]==1)):
        raise ValueError('MOSS outpaint loss maps require finite weights and a binary known-cell mask')
    weights,known=maps[:,:1],maps[:,1:]>0.5
    squared=error.square()*weights
    if trainer.outpaint_loss_normalize:squared=squared/weights.mean((1,2,3),keepdim=True).clamp_min(1e-8)
    result=squared.mean((1,2,3))
    strength=trainer.outpaint_seam_grad_lambda
    if strength:
        x=(known[:,:,:,1:]!=known[:,:,:,:-1]).float();y=(known[:,:,1:,:]!=known[:,:,:-1,:]).float()
        numerator=((error[:,:,:,1:]-error[:,:,:,:-1]).square()*x).sum((1,2,3))
        numerator+=((error[:,:,1:,:]-error[:,:,:-1,:]).square()*y).sum((1,2,3))
        result=result+strength*numerator/((x.sum((1,2,3))+y.sum((1,2,3)))*error.shape[1]+1e-8)
    return result


@torch.no_grad()
def metrics(trainer,prediction,target,recovered,clean,sigma,maps):
    native=_unpack_2x2((prediction-target).float()).square()
    reconstructed=_unpack_2x2((recovered-clean).float()).square()
    known=maps[:,1:2].to(native)>0.5;generate=~known
    ring=(F.max_pool2d(known.float(),3,1,1)>.5)&generate
    def mean(value,mask):
        count=mask.sum((1,2,3))*value.shape[1]
        return torch.where(count>0,(value*mask).sum((1,2,3))/count.clamp_min(1),torch.full_like(count,float('nan'),dtype=value.dtype))
    gen=mean(native,generate)
    trainer._last_gen_region_loss=torch.nan_to_num(gen).mean().detach()
    count=ring.sum();trainer._last_seam_ring_loss=((native*ring).sum()/(count*native.shape[1]+1e-8),count)
    trainer._last_loss_vs_t=dict(t=(sigma*1000).detach(),snr=((1-sigma)/sigma.clamp_min(1e-8)).square().detach(),
        eps_known=mean(native,known),eps_gen=gen,eps_seam=mean(native,ring),
        x0_known=mean(reconstructed,known),x0_gen=mean(reconstructed,generate))


def preview_condition(trainer,ctx,width,height):
    details=dict(conditioning_mode='outpaint',input_channels=trainer.controlnet.input_channels)
    if ctx.condition_image_path:
        with Image.open(ctx.condition_image_path) as image:
            if image.mode=='RGBA':
                from .control_generation import condition_pixels
                details.update(source=str(ctx.condition_image_path),mask_source='explicit_known_alpha')
                return condition_pixels(image,trainer.controlnet,height=height,width=width),details
            pixels,_=build_condition(trainer,image,width,height,getattr(trainer,'_current_epoch',0),str(ctx.condition_image_path),details)
            return pixels,details
    retained=getattr(trainer,'_moss_outpaint_preview_source',None)
    if retained is not None:
        image,identity=retained
        pixels,_=build_condition(trainer,image,width,height,getattr(trainer,'_current_epoch',0),identity,details)
        return pixels,details
    for dataset in getattr(trainer,'_training_datasets',None) or []:
        for item in (dataset.get('items',[]) if isinstance(dataset,dict) else dataset.items):
            data=item.get('_danbooru_image_bytes')
            if data is None and not Path(item['image_path']).is_file():continue
            with Image.open(BytesIO(data) if data is not None else item['image_path']) as image:
                pixels,_=build_condition(trainer,image,width,height,getattr(trainer,'_current_epoch',0),str(item['image_path']),details)
                return pixels,details
    raise ValueError('MOSS outpaint preview requires a source image or training dataset')


def canvas_condition(model,params,canvas,rect):
    import hashlib
    from api.param_defaults import OUTPAINT_DEFAULTS as defaults
    from core.extensions.controlnet_manager import controlnet_manager
    from core.utils.crop_mask_condition import build_crop_mask_condition
    from core.utils.outpaint_corner_gate import build_corner_gate
    from safetensors import safe_open
    from .control import MossImageControl
    def value(key):return params.get(key,defaults[key])
    mode=value('outpaint_controlnet_mode')
    if mode not in ('crop_mask','edge_extrapolate'):raise ValueError('Unknown MOSS automatic outpaint Control mode')
    path=controlnet_manager._resolve_controlnet_path(value('outpaint_controlnet_model'))
    if path is None:raise ValueError('MOSS outpaint Control artifact was not found')
    with safe_open(str(path),framework='pt') as file:metadata=file.metadata() or {}
    from .vae_alignment import codec_contract
    options=MossImageControl.header_options(metadata,model.config,
        topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model))
    expected_mode='outpaint' if mode=='crop_mask' else 'preprocessor'
    if options['conditioning_mode']!=expected_mode:
        raise ValueError('MOSS crop_mask requires a native outpaint artifact; edge_extrapolate requires a native RGB preprocessor artifact')
    channels=options['input_channels']
    start,end=(value('outpaint_controlnet_guidance_'+key) for key in ('start','end'))
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for v in (start,end)) or start>end:
        raise ValueError('MOSS outpaint Control guidance range must be ordered in [0,1]')
    strength=value('outpaint_controlnet_scale')
    if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength) or strength<0:
        raise ValueError('MOSS outpaint Control scale must be finite and nonnegative')
    receipt=dict(mode=mode,input_channels=channels,rect=list(rect),status='condition_ready')
    if mode=='crop_mask':
        feather=value('outpaint_controlnet_edge_feather_px');radius=value('outpaint_controlnet_corner_radius_px')
        gate_radius=value('outpaint_controlnet_corner_gate_radius_px');gate_min=value('outpaint_controlnet_corner_gate_min')
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in (feather,radius,gate_radius,gate_min)) or gate_min>1:
            raise ValueError('MOSS outpaint Control feather/radius must be nonnegative and corner gate minimum in [0,1]')
        pixels,_=build_crop_mask_condition(np.asarray(canvas.convert('RGB')),rect,canvas.size,edge_feather_px=feather,corner_radius_px=radius)
        pixels=pixels[...,:channels]
        gate=build_corner_gate(rect,canvas.size,gate_radius,gate_min)
        receipt.update(edge_feather_px=feather,corner_radius_px=radius,corner_gate_radius_px=gate_radius,corner_gate_min=gate_min)
    else:
        detector=value('outpaint_controlnet_detector');depth=value('outpaint_controlnet_depth');taper=value('outpaint_controlnet_taper')
        if detector not in ('canny','lineart','lineart_anime'):raise ValueError('Unknown MOSS outpaint edge detector')
        if type(depth) is not int or depth<0:raise ValueError('MOSS outpaint Control depth must be a nonnegative integer')
        if isinstance(taper,bool) or not isinstance(taper,(int,float)) or not math.isfinite(taper) or taper<0:
            raise ValueError('MOSS outpaint Control taper must be finite and nonnegative')
        from core.inference.outpaint_control import build_outpaint_control_image
        receipt.update(depth_px=depth,taper_power=taper)
        built=build_outpaint_control_image(canvas.crop(rect),rect,canvas.size,detector=detector,depth_px=depth,taper_power=taper,receipt=receipt)
        if built is None:
            receipt['status']='skipped_no_crossings'
            return None,receipt
        image,gate=built
        pixels=np.asarray(image,dtype=np.float32)/255
    receipt.update(condition_sha256=hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest(),
        gate_sha256=hashlib.sha256(np.ascontiguousarray(gate).tobytes()).hexdigest(),gate_nonzero_pixels=int(np.count_nonzero(gate)))
    record=dict(model_path=str(path),image=pixels,strength=strength,start_step=round(start*1000),end_step=round(end*1000),
        spatial_gate=None if np.all(gate==1) else gate,required_conditioning_mode='outpaint' if mode=='crop_mask' else 'preprocessor')
    return record,receipt


def pin_relaxation(params,size,rect):
    import hashlib
    from api.param_defaults import OUTPAINT_DEFAULTS as defaults
    from core.utils.outpaint_corner_gate import build_corner_gate
    radius=params.get('outpaint_pin_corner_relax_radius_px',defaults['outpaint_pin_corner_relax_radius_px'])
    minimum=params.get('outpaint_pin_corner_relax_min',defaults['outpaint_pin_corner_relax_min'])
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in (radius,minimum)) or minimum>1:
        raise ValueError('MOSS outpaint pin radius must be nonnegative and minimum in [0,1]')
    active=radius>0 and minimum<1
    field=build_corner_gate(rect,size,radius,minimum) if active else None
    receipt=dict(enabled=active,radius_px=radius,minimum=minimum,grid='raw_codec_packed_2x2')
    if field is not None:receipt['sha256']=hashlib.sha256(field.tobytes()).hexdigest()
    return field,receipt


def relax_pin_mask(mask,source,field,size):
    if field is None:return mask
    values=torch.as_tensor(field,dtype=torch.float32)
    if values.shape!=(size[1],size[0]) or not torch.isfinite(values).all() or torch.any((values<0)|(values>1)):
        raise ValueError('MOSS outpaint pin field must match its canvas and lie in [0,1]')
    if source.shape[1]%4 or mask.shape!=(source.shape[0],1,*source.shape[-2:]):
        raise ValueError('MOSS outpaint pin relaxation requires packed source and a shared generate mask')
    from core.models.components.vae_registry import _pack_2x2
    coverage=F.interpolate(values[None,None],size=(2*source.shape[-2],2*source.shape[-1]),mode='area')
    packed=_pack_2x2(coverage).repeat(source.shape[0],source.shape[1]//4,1,1).to(mask)
    return 1-(1-mask)*packed
