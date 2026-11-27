"""Owned ordinary-geometry online rows for native reference training."""
from io import BytesIO
import random
from PIL import Image
from core.training.sample_occurrence import stable_seed
from . import online_crop as online

FORMAT='moss-online-reference-resolution-v1'


def regular(policy):return policy is not None and policy.get('geometry',{}).get('format')==FORMAT


def geometry(trainer,row,epoch,manager):
    value=dict(image_path=str(online._path(trainer,row['sha256'],row['post_id'])),width=row['size'][0],height=row['size'][1])
    grid=(trainer._rc_warmup_res if trainer._rc_active and trainer._rc_current_phase=='warmup' else trainer._rc_normal_res)
    if manager is None:
        trainer._fit_items_to_base_area([value],grid)
        return [value['width'],value['height']],dict(grid=list(grid),alignment=trainer._arch_pixel_align(),bucketed=False)
    bucket=manager.select_bucket(*row['size'],rng=random.Random(stable_seed(FORMAT,trainer.run_seed,epoch,row['identity'])))
    return [bucket.width,bucket.height],dict(grid=list(manager.base_resolutions),alignment=manager.divisibility,
        bucketed=True,strategy=manager.strategy,multi_resolution_mode=manager.multi_resolution_mode)


def record(trainer,ready,epoch,manager):
    with Image.open(BytesIO(ready.image_bytes)) as image:image.load();size=list(image.size)
    sha=online._object(trainer,ready.image_bytes);identity=f'danbooru://{ready.post_id}/{sha}'
    from .online_caption import process
    row=dict(kind='online',post_id=ready.post_id,sha256=sha,identity=identity,size=size,
        caption=process(trainer,ready.tag_data,epoch,identity),tag_data=ready.tag_data)
    shape,frame=geometry(trainer,row,epoch,manager)
    return dict(row,geometry=shape,frame=frame)


def item(trainer,row,epoch,manager):
    path=online._path(trainer,row['sha256'],row['post_id'])
    with Image.open(path) as image:
        if list(image.size)!=row['size']:raise ValueError('MOSS online reference source dimensions changed')
    if row['identity']!=f"danbooru://{row['post_id']}/{row['sha256']}":raise ValueError('MOSS online reference identity differs')
    shape,frame=geometry(trainer,row,epoch,manager)
    if shape!=row['geometry'] or frame!=row['frame']:raise ValueError('MOSS online reference geometry differs')
    from .reference_training import bind_online
    return bind_online(trainer,dict(image_path=str(path),caption=row['caption'],width=shape[0],height=shape[1],
        bucket_width=shape[0],bucket_height=shape[1],_sample_identity=row['identity'],_moss_online_identity=row['identity'],_moss_online=True,_danbooru=True))


def progress(value,previous):
    prior=previous.get('reference_progress',{}).get('base_prefix',0) if previous.get('epoch',-1)<value['epoch'] else 0
    value['reference_progress']=dict(format=FORMAT,prior_base=prior,base_prefix=prior+value['base_batches'])


def validate_progress(value,reference,*,step=None,mnt=None):
    proof=value.get('reference_progress')
    if (not isinstance(proof,dict) or set(proof)!={'format','prior_base','base_prefix'} or proof['format']!=FORMAT
            or type(proof['prior_base']) is not int or proof['prior_base']<0 or type(proof['base_prefix']) is not int
            or proof['base_prefix']!=proof['prior_base']+value['base_batches'] or reference.get('reference_progress')!=proof):
        raise ValueError('MOSS online reference batch-count proof differs')
    if value['epoch']==0 and proof['prior_base']:
        raise ValueError('MOSS first online reference epoch has a nonempty prefix')
    if step is not None:
        lower=(proof['prior_base']+value['prior_injected_batches'])*mnt
        upper=(proof['base_prefix']+reference['prefix_injected_batches'])*mnt
        if not lower<=step<=upper:raise ValueError('MOSS online reference checkpoint step differs from its epoch counts')


def planned_total(reference,epoch,epochs,mnt):
    return (reference['reference_progress']['base_prefix']+(epochs-epoch-1)*reference['base_batches']
        +reference['prefix_injected_batches'])*mnt
