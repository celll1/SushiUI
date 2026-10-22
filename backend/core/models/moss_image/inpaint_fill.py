"""Masked starting states, separate from immutable source pins and solver noise."""
import math
import torch
from torch.nn import functional as F
from api.param_defaults import GENERATION_DEFAULTS as D

MODES=('original','blur','noise','erase')
NOISE_DOMAIN='moss-inpaint-fill-v1'


def normalize(values):
    mode=values.get('inpaint_fill_mode',D['inpaint_fill_mode'])
    strength=values.get('inpaint_fill_strength',D['inpaint_fill_strength'])
    blur=values.get('inpaint_blur_strength',D['inpaint_blur_strength'])
    if not isinstance(mode,str) or mode not in MODES:raise ValueError(f'MOSS inpaint_fill_mode must be one of {MODES}')
    if type(strength) not in (int,float) or not math.isfinite(strength) or not 0<=strength<=1:
        raise ValueError('MOSS inpaint_fill_strength must be finite in [0,1]')
    if type(blur) not in (int,float) or not math.isfinite(blur) or blur<0:
        raise ValueError('MOSS inpaint_blur_strength must be finite and nonnegative')
    return dict(mode=mode,strength=strength,blur_strength=blur)


def describe(options,masked):
    return dict(options,applied=False,extra_encodes=0,noise_seeds=[],blur=None,
        space='active_normalized_packed',reason='not_masked' if not masked else 'passthrough')


def blur_pixels(pixels,strength,cancel):
    height,width=pixels.shape[-2:]
    base=max(3,(width//10)|1);cap=max(3,2*max(height,width)-1)
    kernel=cap if strength>=cap/base else max(3,int(base*strength)|1)
    sigma=kernel/3.;radius=kernel//2
    x=torch.arange(-radius,radius+1,device=pixels.device,dtype=torch.float32)
    weights=torch.exp(-x.square()/(2*sigma*sigma));weights/=weights.sum()
    # Zero padding matches the shared recipe; trim taps that can only hit padding.
    rw,rh=min(radius,width-1),min(radius,height-1)
    horizontal=weights[radius-rw:radius+rw+1].view(1,1,1,-1).repeat(3,1,1,1)
    vertical=weights[radius-rh:radius+rh+1].view(1,1,-1,1).repeat(3,1,1,1)
    passes=5 if strength>=5/3 else max(1,int(3*strength))
    result=pixels.float()
    for _ in range(passes):
        cancel();result=F.conv2d(result,horizontal,padding=(0,rw),groups=3)
        result=F.conv2d(result,vertical,padding=(rh,0),groups=3)
    return result,dict(recipe='target_rgb_gaussian_context_cap_v1',kernel_size=kernel,
        kernel_capped=strength>=(cap+1)/base,sigma=sigma,passes=passes,padding='zero')


def prepare(vae,pixels,source,mask,options,*,sigma,seed,cancel):
    record=describe(options,True);record.update(start_sigma=float(sigma),source_weight=1-float(sigma))
    mode,strength=options['mode'],options['strength']
    reason=('original' if mode=='original' else 'zero_strength' if strength==0 else
            'zero_blur' if mode=='blur' and options['blur_strength']==0 else
            'pure_noise_start' if sigma==1 else 'empty_mask' if not torch.any(mask) else None)
    if reason is not None:record['reason']=reason;return None,record
    cancel()
    if mode=='blur':
        from .conditioning import encode_images
        blurred,recipe=blur_pixels(pixels,options['blur_strength'],cancel)
        with torch.no_grad():filled=encode_images(vae,blurred,sample=False).repeat(source.shape[0],1,1,1)
        record.update(extra_encodes=1,blur=recipe)
    elif mode=='noise':
        from .reference_guide import noise_seed
        from diffusers.utils.torch_utils import randn_tensor
        seeds=[noise_seed(seed+index,0,domain=NOISE_DOMAIN) for index in range(source.shape[0])]
        filled=randn_tensor(tuple(source.shape),generator=[torch.Generator('cpu').manual_seed(value) for value in seeds],device=source.device,dtype=torch.float32)
        record.update(noise_seeds=seeds,noise_domain=NOISE_DOMAIN)
    else:filled=torch.zeros_like(source)
    weight=mask.float()*strength
    initial=source.float()*(1-weight)+filled.float()*weight
    if not torch.isfinite(initial).all():raise ValueError('MOSS inpaint fill produced nonfinite starting latents')
    cancel();record.update(applied=True,reason='applied')
    return initial,record
