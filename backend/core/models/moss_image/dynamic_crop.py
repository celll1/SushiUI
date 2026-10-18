"""Exact encode-time random crop geometry for MOSS Control."""
from copy import deepcopy
from core.training.sample_occurrence import source_identity
from api.param_defaults import TRAINING_DEFAULTS as D

FORMAT='moss-random-pixel-fit-v1'
CONTROL_FORMAT='moss-control-pixel-fit-v1'


def fitted(trainer):
    config=getattr(trainer,'config',{})
    return bool(getattr(trainer,'is_moss_image',False) and getattr(trainer,'use_condition_images',False)
        and not config.get('crop_augment_enable',D['crop_augment_enable'])
        and config.get('bucket_strategy',D['bucket_strategy']) in ('crop','random_crop'))


def static_fit(trainer,item):
    if fitted(trainer) and trainer.config.get('bucket_strategy',D['bucket_strategy'])=='crop':
        item['_moss_regular_geometry']=dict(policy='ordinary-center-crop-v1',strategy='crop',
            source_size=list(trainer._get_original_size_for_item(item)))


def control_recipe(trainer):
    if not fitted(trainer):return None
    return dict(format=CONTROL_FORMAT,strategy=trainer.config.get('bucket_strategy',D['bucket_strategy']))


def standalone_snapshot(trainer):
    return dict(format=CONTROL_FORMAT,dynamic_pixel_fit=snapshot(trainer)) if active(trainer) else None


def standalone_queue(trainer,value):
    if active(trainer):
        if not isinstance(value,dict) or value.get('format')!=CONTROL_FORMAT:raise ValueError('MOSS Control pixel runtime proof is missing')
        queue(trainer,value.get('dynamic_pixel_fit'))
    elif value is not None:raise ValueError('MOSS Control pixel runtime differs from the configured transform')


def active(trainer):
    config=getattr(trainer,'config',{})
    return bool(getattr(trainer,'is_moss_image',False) and getattr(trainer,'use_condition_images',False)
        and not config.get('crop_augment_enable',D['crop_augment_enable'])
        and config.get('bucket_strategy',D['bucket_strategy'])=='random_crop')


def validate(value):
    if not isinstance(value,dict) or value.get('policy')!=FORMAT:raise ValueError('MOSS dynamic crop geometry is missing or incompatible')
    for key,length in (('source_size',2),('resized_size',2),('box',4)):
        row=value.get(key)
        if not isinstance(row,(list,tuple)) or len(row)!=length or any(type(n) is not int for n in row):
            raise ValueError('MOSS dynamic crop dimensions must be integers')
    ow,oh=value['source_size'];nw,nh=value['resized_size'];x,y,w,h=value['box']
    if min(ow,oh,nw,nh,w,h)<=0 or min(x,y)<0 or x+w>nw or y+h>nh:
        raise ValueError('MOSS dynamic crop must lie inside its resized canvas')
    scale=max(w/ow,h/oh) if ow<w or oh<h else 1
    if [nw,nh]!=[int(ow*scale),int(oh*scale)]:raise ValueError('MOSS dynamic crop resize differs from the target transform')
    return value


def remember(trainer,item):
    if not active(trainer):return
    value=validate(trainer._moss_last_pixel_fit)
    if not hasattr(trainer,'_moss_latent_pixel_fits'):trainer._moss_latent_pixel_fits={}
    trainer._moss_latent_pixel_fits[source_identity(item)]=deepcopy(value)


def select(trainer,item,width,height,buffer):
    static_fit(trainer,item)
    if not active(trainer):return
    key=source_identity(item)
    value=(getattr(trainer,'_moss_latent_pixel_fits',{}).get(key) if buffer is not None and key in buffer
        else getattr(trainer,'_moss_last_pixel_fit',None))
    value=validate(value)
    if list(value['box'][2:])!=[width,height]:raise ValueError('MOSS dynamic crop target differs from buffered geometry')
    if list(value['source_size'])!=list(trainer._get_original_size_for_item(item)):
        raise ValueError('MOSS dynamic crop source differs from buffered geometry')
    item['_moss_regular_geometry']=deepcopy(value)


def snapshot(trainer):
    if not active(trainer):return None
    buffer=getattr(trainer,'_runtime_latent_swap_buffer',None)
    values=getattr(trainer,'_moss_latent_pixel_fits',{})
    return dict(format=FORMAT,buffer=None if buffer is None else {key:deepcopy(validate(values.get(key))) for key in buffer})


def queue(trainer,value):
    if not active(trainer):
        if value is not None:raise ValueError('MOSS dynamic crop cannot resume with its pixel transform disabled')
        return
    if not isinstance(value,dict) or value.get('format')!=FORMAT or 'buffer' not in value:raise ValueError('MOSS dynamic crop runtime proof is missing')
    values=value.get('buffer')
    if values is not None:
        if not isinstance(values,dict) or any(not isinstance(key,str) for key in values):raise ValueError('Invalid MOSS dynamic crop buffer')
        for row in values.values():validate(row)
    trainer._moss_pending_pixel_fits=deepcopy(value)


def restore(trainer,buffer):
    if not active(trainer):return
    pending=getattr(trainer,'_moss_pending_pixel_fits',None)
    if pending is None:return
    values=pending['buffer']
    if (buffer is None)!=(values is None) or (buffer is not None and buffer.keys()!=values.keys()):
        raise ValueError('MOSS dynamic crop geometry does not match the saved latent buffer')
    trainer._moss_latent_pixel_fits=deepcopy(values or {})
    trainer._moss_pending_pixel_fits=None
