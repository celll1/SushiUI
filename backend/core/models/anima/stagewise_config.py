"""Saved, parameter-free stagewise architecture contract."""
import json
import math

from api.param_defaults import TRAINING_DEFAULTS
from core.rewiring.stagewise import stage_bounds

KEY = 'sushi.anima.partition_stagewise'
ATTRIBUTE = '_anima_stagewise'
POSITION_ENCODINGS = ('fixed_normalized_fourier_v1','fixed_normalized_fourier_v2')


def frequency_ceiling(encoding,axis_length):
    if encoding=='fixed_normalized_fourier_v1':
        return 256.
    if encoding!='fixed_normalized_fourier_v2' or axis_length<1:
        raise ValueError('Invalid stagewise position lattice')
    return min(16.,(axis_length-1)/2)


def validate_request(config,*,method=None):
    mode=config.get('anima_partition_execution',TRAINING_DEFAULTS['anima_partition_execution'])
    scale=config.get('anima_stagewise_position_scale',TRAINING_DEFAULTS['anima_stagewise_position_scale'])
    if mode not in ('local','stagewise','global_kv'):
        raise ValueError('Unknown Anima partition execution mode')
    if isinstance(scale,bool) or not isinstance(scale,(float,int)) or not math.isfinite(scale) or scale<0:
        raise ValueError('Stagewise position coefficient must be finite and nonnegative')
    if mode!='stagewise':
        if scale:raise ValueError('Fixed stagewise positions require stagewise execution')
        return
    from .partition_training import config_value
    if (method is not None and method!='full_finetune' or not config_value(config,'training_enabled')
            or not config.get('train_unet',TRAINING_DEFAULTS['train_unet'])):
        raise ValueError('Stagewise Anima requires Full partition training and train_unet')
    if config_value(config,'halo_tokens'):
        raise ValueError('Stagewise Anima currently requires zero fine-stage halo')
    if config.get('torch_compile',TRAINING_DEFAULTS['torch_compile']) not in (None,False,'off'):
        raise ValueError('Stagewise graph assembly requires native model execution; pointwise fusion remains supported')
    if config.get('anima_partition_position_enabled',TRAINING_DEFAULTS['anima_partition_position_enabled']):
        raise ValueError('Stagewise Anima uses fixed positions; disable creation of the legacy learned position branch')


def validate(value):
    if isinstance(value,str):
        value=json.loads(value)
    if (not isinstance(value,dict) or set(value)!={'schema_version','algorithm','position_scale','position_encoding','entry_graph'}
            or type(value['schema_version']) is not int or value['schema_version']!=1
            or value['algorithm']!='stagewise_v1' or value['entry_graph']!='retain'
            or value['position_encoding'] not in POSITION_ENCODINGS
            or isinstance(value['position_scale'],bool) or not isinstance(value['position_scale'],(int,float))
            or not math.isfinite(value['position_scale']) or value['position_scale']<0):
        raise ValueError('Invalid Anima stagewise architecture declaration')
    return dict(value)


def install(model,value):
    if value is None:
        return
    value=validate(value)
    stage_bounds(getattr(model,'_residual_unet_spec',None))
    if any(getattr(model,key,None) is not None for key in ('vae_latent_bridge','token_lift_io','latent_detail_refiner')):
        raise ValueError('Stagewise Anima currently requires native codec IO without a local refiner')
    setattr(model,ATTRIBUTE,value)


def configure_training(model,config):
    mode=config.get('anima_partition_execution',TRAINING_DEFAULTS['anima_partition_execution'])
    scale=config.get('anima_stagewise_position_scale',TRAINING_DEFAULTS['anima_stagewise_position_scale'])
    if mode not in ('local','stagewise','global_kv'):
        raise ValueError('Unknown Anima partition execution mode')
    existing=getattr(model,ATTRIBUTE,None)
    if mode!='stagewise':
        if scale:
            raise ValueError('Fixed stagewise positions require stagewise execution')
        return existing
    declaration=dict(schema_version=1,algorithm='stagewise_v1',position_scale=scale,
        position_encoding='fixed_normalized_fourier_v2',entry_graph='retain')
    if existing is not None and validate(existing)!=validate(declaration):
        raise ValueError('Stagewise checkpoint position encoding or coefficient differs from the requested architecture')
    install(model,declaration)
    return declaration


def metadata(model):
    if getattr(model, 'anima_global_kv', None) is not None:
        return {}
    value=getattr(model,ATTRIBUTE,None)
    return {} if value is None else {KEY:json.dumps(validate(value),sort_keys=True,separators=(',',':'))}


def add_position(model,hidden,box=None,full_shape=None):
    value=getattr(model,ATTRIBUTE,None)
    if value is None or value['position_scale']==0:
        return hidden
    import torch
    h,w,d=hidden.shape[2:]
    if d%4:
        raise ValueError('Fixed stagewise position width must be divisible by four')
    full_h,full_w=(h,w) if full_shape is None else full_shape
    top,left=(0,0) if box is None else (box.top,box.left)
    def axis(start,count,total):
        ceiling=frequency_ceiling(value['position_encoding'],total)
        frequency=(torch.exp(torch.linspace(math.log(min(1.,ceiling)),math.log(ceiling),d//4,device=hidden.device))
                   if ceiling else torch.zeros(d//4,device=hidden.device))
        coordinate=(torch.arange(start,start+count,device=hidden.device,dtype=torch.float32)+.5)/total*2-1
        angles=coordinate[:,None]*frequency[None,:]*math.pi
        return (value['position_scale']*torch.cat((angles.sin(),angles.cos()),dim=-1)).to(hidden.dtype)
    y,x=axis(top,h,full_h),axis(left,w,full_w)
    return torch.cat((hidden[...,:d//2]+y[None,None,:,None,:],
                      hidden[...,d//2:]+x[None,None,None,:,:]),dim=-1)
