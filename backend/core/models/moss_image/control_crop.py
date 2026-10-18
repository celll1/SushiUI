"""Align Control pixels with the target's original-image epoch crop."""
from core.training.image_preprocessing import flatten_to_rgb
from PIL import Image

POLICY='original-pixel-crop-v1'


def crop_recipe(item):
    spec=item.get('_crop_spec')
    if spec is None:return None
    height,width=spec.time_ids[:2]
    x,y,w,h=spec.crop_box
    if min(width,height,w,h)<=0 or min(x,y)<0 or x+w>width or y+h>height:
        raise ValueError('MOSS Control crop must lie inside the original source image')
    return dict(policy=POLICY,source_size=[width,height],box=[x,y,w,h])


def aligned_image(image,item,width,height):
    image=flatten_to_rgb(image)
    record=crop_recipe(item)
    if record is None:return image.resize((width,height),Image.Resampling.LANCZOS)
    ow,oh=record['source_size'];x,y,w,h=record['box']
    if image.size==(ow,oh):
        return image.crop((x,y,x+w,y+h)).resize((width,height),Image.Resampling.LANCZOS)
    # Paired maps may have a different resolution over the same source canvas.
    iw,ih=image.size
    box=(x*iw/ow,y*ih/oh,(x+w)*iw/ow,(y+h)*ih/oh)
    return image.resize((width,height),Image.Resampling.LANCZOS,box=box)
