"""Ordered post-step guides on the active codec's normalized packed flow grid."""
from dataclasses import dataclass
import hashlib
import math
import numpy as np
from PIL import Image
import torch
from api.param_defaults import REFERENCE_GUIDE_DEFAULTS as D


@dataclass(frozen=True)
class GuideConfig:
    image:Image.Image
    strength:float
    start:int
    end:int
    index:int

    def __post_init__(self):
        if not isinstance(self.image,Image.Image):raise ValueError('MOSS Reference Guide requires a decoded image')
        if (type(self.strength) not in (int,float) or not math.isfinite(self.strength) or not 0<=self.strength<=2
                or any(type(v) is not int for v in (self.start,self.end,self.index))
                or not 0<=self.start<=self.end<=1000 or self.index<0):
            raise ValueError('MOSS Reference Guide requires strength in [0,2] and inclusive integer steps in [0,1000]')


def _flag(entry,key,fallback=False):
    value=entry.get(key,fallback)
    if type(value) is not bool:raise ValueError('MOSS conditioning flags must be booleans')
    return value


def partition_entries(configs,records,*,allow_styles=False):
    configs=[] if configs is None else configs;records=[] if records is None else records
    if not isinstance(configs,(list,tuple)) or not isinstance(records,(list,tuple)):
        raise ValueError('MOSS conditioning requires ordered entry lists')
    if any(not isinstance(entry,dict) for entry in (*configs,*records)):
        raise ValueError('MOSS conditioning entries must be objects')
    if any(_flag(entry,'is_style_transfer') for entry in records):
        raise ValueError('MOSS Style Transfer requires separately decoded style entries')
    if any(_flag(entry,'is_style_transfer') for entry in configs):
        if not allow_styles:raise ValueError('MOSS Style Transfer requires separate style resolution')
        if any(_flag(entry,'is_reference_guide') and _flag(entry,'is_style_transfer') for entry in configs):
            raise ValueError('MOSS entries cannot be both Reference Guide and Style Transfer')
        configs=[entry for entry in configs if not _flag(entry,'is_style_transfer')]
    if configs and len(configs)!=len(records):
        raise ValueError('Every MOSS Control or Reference Guide entry requires a decoded condition image')
    controls=[];control_configs=[];guides=[]
    for position,record in enumerate(records):
        requested=configs[position] if configs else None
        guide=_flag(record,'is_reference_guide',_flag(requested,'is_reference_guide') if requested is not None else False)
        if requested is not None and 'is_reference_guide' in requested and _flag(requested,'is_reference_guide')!=guide:
            raise ValueError('MOSS conditioning entry type changed while resolving its image')
        if not guide:
            controls.append(record)
            if requested is not None:control_configs.append(requested)
            continue
        values=record if requested is None else requested
        if any(entry.get('layer_weights') or entry.get('prompt') or _flag(entry,'is_lllite') or _flag(entry,'enable_preprocessor') for entry in (values,record)):
            raise ValueError('MOSS Reference Guide does not accept Control block weights, prompts, LLLite or preprocessing')
        guides.append(GuideConfig(record.get('image'),values.get('strength',D['strength']),
            values.get('start_step',D['start_step']),values.get('end_step',D['end_step']),len(guides)))
    return controls,control_configs,guides


def describe(config):
    rgb=config.image.convert('RGB')
    identity=hashlib.sha256(f'RGB:{rgb.width}:{rgb.height}:'.encode()+rgb.tobytes()).hexdigest()
    return dict(index=config.index,strength=config.strength,start_step=config.start,end_step=config.end,
        image_sha256=identity,image_size=list(rgb.size),prepared=False)


@dataclass(frozen=True)
class PreparedGuide:
    clean:torch.Tensor
    noise:torch.Tensor
    config:GuideConfig
    seeds:tuple


def noise_seed(seed,index,*,domain='moss-reference-guide-v1'):
    value=int.from_bytes(hashlib.sha256(f'{domain}:{seed}:{index}'.encode()).digest()[:8],'big')%(2**63)
    return value if value!=seed else (value+1)%(2**63)


@torch.no_grad()
def prepare(vae,configs,*,width,height,batch,seed,channels,stride,device,cancel,noise_domain='moss-reference-guide-v1'):
    from .conditioning import encode_images
    prepared=[];metadata=[]
    for config in configs:
        cancel();record=describe(config);metadata.append(record)
        if config.strength==0:continue
        rgb=config.image.convert('RGB').resize((width,height),Image.Resampling.LANCZOS)
        pixels=torch.from_numpy(np.asarray(rgb,dtype=np.float32).copy()/127.5-1).permute(2,0,1)[None].to(device)
        clean=encode_images(vae,pixels,sample=False).float()
        if tuple(clean.shape)!=(1,channels,height//stride,width//stride) or not torch.isfinite(clean).all():
            raise ValueError('MOSS Reference Guide codec does not match the packed target geometry')
        seeds=tuple(noise_seed(seed+i,config.index,domain=noise_domain) for i in range(batch))
        noise=torch.cat([torch.randn(clean.shape,generator=torch.Generator('cpu').manual_seed(value),dtype=torch.float32) for value in seeds]).to(device)
        record.update(prepared=True,latent_shape=[batch,*clean.shape[1:]],noise_seeds=list(seeds),
            clean_sha256=hashlib.sha256(clean.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),fit='rgb_lanczos_stretch',posterior='mode')
        prepared.append(PreparedGuide(clean.repeat(batch,1,1,1),noise,config,seeds));cancel()
    return tuple(prepared),metadata


def validate_prepared(guides,shape,device):
    for guide in guides:
        if (not isinstance(guide,PreparedGuide) or tuple(guide.clean.shape)!=shape or tuple(guide.noise.shape)!=shape
                or any(value.device!=device or not value.is_floating_point() or not torch.isfinite(value).all() for value in (guide.clean,guide.noise))):
            raise ValueError('MOSS Reference Guide tensors must match the floating packed trajectory')


def blend(latents,clean,guides,*,index,total,sigma):
    progress=1000*index/max(total-1,1);applied=[]
    for guide in guides:
        config=guide.config
        if not config.strength or not config.start<=progress<=config.end:continue
        reference=(1-sigma)*guide.clean+sigma*guide.noise
        latents=(1-config.strength)*latents+config.strength*reference
        clean=(1-config.strength)*clean+config.strength*guide.clean
        applied.append(config.index)
    return latents,clean,applied
