"""Epoch crop planning and shape grouping for newly collected Iris sources."""
from io import BytesIO
from PIL import Image


def plan_batches(batch,planner,epoch,excluded):
    groups={}
    for original,dataset in batch:
        with Image.open(BytesIO(original["_danbooru_image_bytes"])) as image:width,height=image.size
        spec=planner.spec_for(epoch,original["image_path"],width,height)
        shape=(spec.bucket_w,spec.bucket_h)
        if shape in excluded:continue
        item=dict(original,width=spec.bucket_w,height=spec.bucket_h,_crop_spec=spec)
        groups.setdefault(shape,[]).append((item,dataset))
    return list(groups.values())
