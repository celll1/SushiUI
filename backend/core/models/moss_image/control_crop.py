"""Align Control pixels with recorded epoch or ordinary crop geometry."""
from core.training.image_preprocessing import flatten_to_rgb
from PIL import Image

POLICY='original-pixel-crop-v1'


def crop_recipe(item):
    spec=item.get('_crop_spec')
    if spec is None:
        record=item.get('_moss_regular_geometry')
        from .dynamic_crop import FORMAT,validate
        if isinstance(record,dict) and record.get('policy')==FORMAT:return validate(record)
        if record is not None and (not isinstance(record,dict) or record.get('policy')!='ordinary-center-crop-v1' or record.get('strategy')!='crop' or len(record.get('source_size',[]))!=2 or any(type(n) is not int or n<=0 for n in record['source_size'])):
            raise ValueError('MOSS ordinary Control geometry is invalid')
        return record
    height,width=spec.time_ids[:2]
    x,y,w,h=spec.crop_box
    if min(width,height,w,h)<=0 or min(x,y)<0 or x+w>width or y+h>height:
        raise ValueError('MOSS Control crop must lie inside the original source image')
    return dict(policy=POLICY,source_size=[width,height],box=[x,y,w,h])


def aligned_image(image,item,width,height):
    image=flatten_to_rgb(image)
    record=crop_recipe(item)
    if record is None:return image.resize((width,height),Image.Resampling.LANCZOS)
    ow,oh=record['source_size']
    if record['policy']=='moss-random-pixel-fit-v1':
        nw,nh=record['resized_size'];x,y,w,h=record['box']
        if [w,h]!=[width,height]:raise ValueError('MOSS dynamic Control target dimensions differ')
        return image.resize((nw,nh),Image.Resampling.LANCZOS).crop((x,y,x+w,y+h))
    if record['policy']=='ordinary-center-crop-v1':
        scale=max(width/ow,height/oh);nw,nh=int(ow*scale),int(oh*scale)
        left,top=(nw-width)//2,(nh-height)//2
        return image.resize((nw,nh),Image.Resampling.LANCZOS).crop((left,top,left+width,top+height))
    x,y,w,h=record['box']
    if image.size==(ow,oh):
        return image.crop((x,y,x+w,y+h)).resize((width,height),Image.Resampling.LANCZOS)
    # Paired maps may have a different resolution over the same source canvas.
    iw,ih=image.size
    box=(x*iw/ow,y*ih/oh,(x+w)*iw/ow,(y+h)*ih/oh)
    return image.resize((width,height),Image.Resampling.LANCZOS,box=box)


REPA_FORMAT='moss-control-resized-canvas-v1'


def recorded_repa(trainer,mode,strategy):
    from .dynamic_crop import active
    return active(trainer) and mode=='swap_onthefly' and strategy=='random_crop'


def repa_view(trainer,item,width,height,captured=None):
    from .dynamic_crop import active,validate
    from core.training.image_preprocessing import crop_window_in_original
    if active(trainer):
        record=validate(item.get('_moss_regular_geometry'))
        ow,oh=record['source_size'];nw,nh=record['resized_size'];x,y,w,h=record['box']
        if [w,h]!=[width,height]:raise ValueError('MOSS REPA crop differs from the latent target')
        trainer._last_source_region=crop_window_in_original(ow,oh,nw,nh,x,y,w,h)
    if captured is not None:
        if captured.size!=(width,height):raise ValueError('MOSS REPA captured canvas differs from the latent target')
        return captured
    from io import BytesIO
    data=item.get('_danbooru_image_bytes')
    with Image.open(BytesIO(data) if data is not None else item['image_path']) as image:
        return aligned_image(image,item,width,height)
