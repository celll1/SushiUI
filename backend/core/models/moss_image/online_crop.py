"""Durable epoch plans for crop and ordinary-geometry online MOSS batches."""
from collections import defaultdict
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import tempfile
from PIL import Image
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.crop_planner import CropSpec

FORMAT='moss-online-crop-v1'
COLLECTOR_RNG='moss-online-private-query-rng-v1'


def collector_recipe(config):
    if not config.get('danbooru_aug_enable',D['danbooru_aug_enable']):return None
    from .online_caption import recipe
    value=dict(format=COLLECTOR_RNG,seed='run-seed-and-domain',scope='query-selection',future_queries='fresh-after-resume')
    caption=recipe(config)
    if caption is not None:value['caption_processing']=caption
    return value


def collector_rng(seed):
    import random
    return random.Random(f'{COLLECTOR_RNG}:{seed}')


def policy(config):
    if not config.get('danbooru_aug_enable',D['danbooru_aug_enable']):return None
    from .online_concept import contract
    concept=contract(config)
    references=config.get('use_reference_images',D['use_reference_images'])
    if not config.get('crop_augment_enable',D['crop_augment_enable']) and concept is None and not references:return None
    for key in ('danbooru_aug_enable','crop_augment_enable'):
        if type(config.get(key,D[key])) is not bool:raise ValueError('MOSS '+key+' must be boolean')
    interval=config.get('danbooru_aug_injection_interval',D['danbooru_aug_injection_interval'])
    ratio=config.get('danbooru_aug_injection_ratio',D['danbooru_aug_injection_ratio'])
    if type(interval) is not int or interval<1:raise ValueError('MOSS online injection interval must be a positive integer')
    if isinstance(ratio,bool) or not isinstance(ratio,(int,float)) or not math.isfinite(ratio) or ratio<=0:
        raise ValueError('MOSS online injection ratio must be finite and positive')
    values={key:config.get(key,value) for key,value in D.items() if key.startswith(('danbooru_aug_','danbooru_quality_tag_','danbooru_speed_'))}
    json.dumps(values,allow_nan=False)
    value=dict(format=FORMAT,options=values,source='owned-compressed-objects',future_epochs='collect-unrecorded',crop_identity='post-and-content',collector_rng=COLLECTOR_RNG)
    from .online_caption import recipe as caption_recipe
    caption=caption_recipe(config)
    if caption is not None:value['caption_processing']=caption
    from .curriculum_crop import settings
    curriculum=settings(config)
    if curriculum is not None:value['resolution_curriculum']=dict(format='moss-online-crop-curriculum-v1',options=curriculum)
    if concept is not None:value['concept']=concept
    if references:value['native_references']='moss-native-online-unpaired-v1'
    if not config.get('crop_augment_enable',D['crop_augment_enable']):
        value['geometry']=dict(format='moss-online-concept-resolution-v1',transform=config.get('bucket_strategy',D['bucket_strategy']))
    if references and concept is None and not config.get('crop_augment_enable',D['crop_augment_enable']):
        value['geometry']['format']='moss-online-reference-resolution-v1'
    if value.get('geometry') and value['geometry']['transform']=='random_crop':
        value['geometry']['dynamic_pixel_fit']='moss-random-pixel-fit-v1'
    return value


def identity(item):return item.get('_moss_online_identity',item['image_path'])


def encoded(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
def digest(value):return hashlib.sha256(value).hexdigest()


def root(trainer):
    output=Path(trainer.output_dir).resolve();folder=output/'.moss-online'
    if not folder.resolve().is_relative_to(output):raise ValueError('MOSS online journal escapes the training output directory')
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def atomic(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,suffix='.tmp') as stream:
        temporary=Path(stream.name);stream.write(data)
    try:temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)


def _base_records(batches):
    result=[]
    for batch in batches:
        rows=[]
        for item,dataset in batch:
            row={key:item.get(key) for key in ('image_path','caption','width','height','bucket_width','bucket_height','reference_images')}
            row['dataset']=str(dataset.unique_id)
            row['crop']=asdict(item['_crop_spec']) if item.get('_crop_spec') is not None else None
            rows.append(row)
        result.append(rows)
    return result


def _objects(trainer):
    from core.training.danbooru_image_augment import cache_root
    configured=cache_root(trainer.config)
    if configured:
        # Per run: prune() deletes objects this run no longer references.
        folder=Path(configured)/'moss-online'/Path(trainer.output_dir).resolve().name
        folder.mkdir(parents=True,exist_ok=True)
        return folder
    folder=root(trainer)/'objects'
    if not folder.resolve().is_relative_to(root(trainer)):raise ValueError('MOSS online media directory escapes its journal')
    folder.mkdir(exist_ok=True)
    return folder


def _object(trainer,data):
    folder=_objects(trainer)
    sha=digest(data);path=folder/(sha+'.image')
    if path.is_symlink():raise ValueError('MOSS online media must be an owned regular file')
    if path.exists():
        if digest(path.read_bytes())!=sha:raise ValueError('MOSS online media content differs from its identity')
    else:atomic(path,data)
    return sha


def _path(trainer,sha,post_id=None):
    """Owned object for ``sha``; a missing or corrupted file is re-downloaded by post id when known."""
    if not isinstance(sha,str) or re.fullmatch('[0-9a-f]{64}',sha) is None:raise ValueError('Invalid MOSS online media identity')
    path=_objects(trainer)/(sha+'.image')
    if path.is_symlink():raise ValueError('MOSS online media must be an owned regular file')
    if path.is_file() and digest(path.read_bytes())==sha:return path
    if post_id is not None:
        from core.training.danbooru_image_augment import fetch_post_bytes
        data=fetch_post_bytes(int(post_id),api_interval=float(trainer.config.get('danbooru_aug_api_interval',D['danbooru_aug_api_interval'])),
            dl_speed_kbps=int(trainer.config.get('danbooru_aug_dl_speed_kbps',D['danbooru_aug_dl_speed_kbps'])))
        if data is not None and digest(data)==sha:
            atomic(path,data)
            return path
    raise ValueError('MOSS online media is missing or corrupted')


def _record(trainer,ready,epoch):
    data=ready.image_bytes
    with Image.open(BytesIO(data)) as image:image.load();ow,oh=image.size
    sha=_object(trainer,data);name=f'danbooru://{ready.post_id}/{sha}'
    spec=trainer.crop_planner.spec_for(epoch,name,ow,oh)
    from .online_caption import process
    caption=process(trainer,ready.tag_data,epoch,name)
    return dict(kind='online',post_id=ready.post_id,sha256=sha,identity=name,caption=caption,
        tag_data=ready.tag_data,crop=asdict(spec))


def _item(trainer,row,epoch):
    raw=dict(row['crop']);raw['crop_box']=tuple(raw['crop_box']);raw['time_ids']=tuple(raw['time_ids'])
    spec=CropSpec(**raw)
    path=_path(trainer,row['sha256'],row['post_id'])
    with Image.open(path) as image:
        if image.size!=(spec.time_ids[1],spec.time_ids[0]):raise ValueError('MOSS online source dimensions differ from its crop')
    if row['identity']!=f"danbooru://{row['post_id']}/{row['sha256']}":raise ValueError('MOSS online image identity differs')
    expected=trainer.crop_planner.spec_for(epoch,row['identity'],spec.time_ids[1],spec.time_ids[0])
    if spec!=expected:raise ValueError('MOSS online crop differs from the active deterministic plan')
    if spec.bucket_w%trainer._arch_pixel_align() or spec.bucket_h%trainer._arch_pixel_align():
        raise ValueError('MOSS online crop violates the active codec/U-Net alignment')
    from .reference_training import bind_online
    return bind_online(trainer,dict(image_path=str(path),caption=row['caption'],width=spec.bucket_w,height=spec.bucket_h,
        bucket_width=spec.bucket_w,bucket_height=spec.bucket_h,_crop_spec=spec,_moss_online_identity=row['identity'],
        _moss_online=True,_danbooru=True))


def _read(trainer,ref,epoch):
    name=ref.get('file')
    if not isinstance(name,str) or re.fullmatch(r'epoch-\d{6,}-[0-9a-f]{64}\.json',name) is None:
        raise ValueError('Invalid MOSS online epoch reference')
    path=root(trainer)/name
    if path.is_symlink() or not path.is_file():raise ValueError('MOSS online epoch journal is missing')
    data=path.read_bytes()
    if digest(data)!=ref.get('sha256'):raise ValueError('MOSS online epoch journal hash differs')
    value=json.loads(data)
    if value.get('format')!=FORMAT or value.get('epoch')!=epoch:raise ValueError('MOSS online epoch journal format/epoch differs')
    return value


def recorded_epoch(trainer,epoch):
    folder=root(trainer)
    resume=getattr(trainer,'_moss_online_resume_ref',None)
    current=getattr(trainer,'_moss_online_ref',None)
    if current is not None and current.get('epoch')==epoch:resume=current
    ref=resume if resume is not None and resume.get('epoch')==epoch else None
    existing=list(folder.glob(f'epoch-{epoch:06d}-*.json'))
    if ref is None and existing:
        if not getattr(trainer,'_loaded_checkpoint_path',None) or len(existing)!=1:
            raise ValueError('MOSS online epoch already exists or is ambiguous')
        ref=dict(file=existing[0].name,sha256=existing[0].stem.rsplit('-',1)[-1],epoch=epoch)
    return ref,_read(trainer,ref,epoch) if ref is not None else None


def prepare_epoch(trainer,batches,datasets,epoch,*,manager=None):
    active=policy(trainer.config)
    if active is None:return batches
    from .online_reference import regular,record as regular_record,item as regular_item,progress
    ordinary=regular(active)
    base=_base_records(batches);base_sha=digest(encoded(base))
    folder=root(trainer)
    ref,value=recorded_epoch(trainer,epoch)
    if ref is not None:
        if value.get('policy')!=active or value.get('base_sha256')!=base_sha:
            raise ValueError('MOSS online base batches or injection policy changed')
    else:
        trainer._danbooru_collector.reset_download_cycle()
        schedule=[];injected=0
        for index,batch in enumerate(base):
            trainer._check_stop_requested()
            schedule.append([dict(kind='base',dataset=row['dataset'],image_path=row['image_path']) for row in batch])
            if (index+1)%trainer._danbooru_inj_interval:continue
            ready=trainer._danbooru_collector.drain_batch(trainer._danbooru_inj_batch_size)
            groups=defaultdict(list)
            for item in ready or []:
                trainer._check_stop_requested()
                row=regular_record(trainer,item,epoch,manager) if ordinary else _record(trainer,item,epoch)
                geometry=tuple(row['geometry']) if ordinary else (row['crop']['bucket_w'],row['crop']['bucket_h'])
                if geometry not in trainer._unfittable_buckets:groups[geometry].append(row)
            schedule.extend(groups.values());injected+=len(groups)
        previous=getattr(trainer,'_moss_online_ref',None) or getattr(trainer,'_moss_online_resume_ref',None) or {}
        prior=previous.get('prefix_injected_batches',0) if previous.get('epoch',-1)<epoch else 0
        value=dict(format=FORMAT,epoch=epoch,policy=active,base_sha256=base_sha,base_batches=len(base),prior_injected_batches=prior,
            injected_batches=injected,batches=schedule)
        if ordinary:progress(value,previous)
        state=getattr(trainer.crop_planner,'online_state',None)
        if callable(state):value['curriculum']=state(epoch,len(base))
        data=encoded(value);sha=digest(data);name=f'epoch-{epoch:06d}-{sha}.json';atomic(folder/name,data)
        ref=dict(file=name,sha256=sha,epoch=epoch)
    lookup={(str(dataset.unique_id),item['image_path']):(item,dataset) for batch in batches for item,dataset in batch}
    result=[]
    for batch in value['batches']:
        members=[]
        for row in batch:
            if row['kind']=='base':
                pair=lookup.get((row['dataset'],row['image_path']))
                if pair is None:raise ValueError('MOSS online journal base item is missing')
            elif row['kind']=='online':pair=((regular_item(trainer,row,epoch,manager) if ordinary else _item(trainer,row,epoch)),datasets[0])
            else:raise ValueError('Invalid MOSS online journal row kind')
            members.append(pair)
        if not members or len({(i.get('bucket_width',i.get('width')),i.get('bucket_height',i.get('height'))) for i,_ in members})!=1:
            raise ValueError('MOSS online batches must contain one physical crop geometry')
        result.append(members)
    trainer._moss_online_ref=dict(ref,base_batches=value['base_batches'],total_batches=len(result),injected_batches=value['injected_batches'],prefix_injected_batches=value['prior_injected_batches']+value['injected_batches'])
    if ordinary:trainer._moss_online_ref['reference_progress']=value['reference_progress']
    finish=getattr(trainer.crop_planner,'finish_online_epoch',None)
    if callable(finish):
        finish(trainer,value);trainer._moss_online_ref['curriculum']=value['curriculum']
    prune(trainer,epoch)
    return result


def control_pixel_fit(config):
    strategy=config.get('bucket_strategy',D['bucket_strategy'])
    if strategy=='resize':return True
    return strategy in ('crop','random_crop') and not config.get('crop_augment_enable',D['crop_augment_enable'])


def validate(config,method):
    active=policy(config)
    if active is None:return
    if not config.get('crop_augment_enable',D['crop_augment_enable']) and config.get('latent_encoding_mode',D['latent_encoding_mode']) not in ('swap_onthefly','onthefly_gpu'):
        raise ValueError('MOSS online journals require on-the-fly latents')
    if method=='controlnet' and config.get('conditioning_mode',D['conditioning_mode'])!='outpaint' and not config.get('condition_preprocessors',D['condition_preprocessors']):
        raise ValueError('MOSS online Control crops require condition_preprocessors or outpaint conditioning')


def snapshot(trainer,step):
    if policy(trainer.config) is None:return None
    ref=getattr(trainer,'_moss_online_ref',None)
    if step and ref is None:raise ValueError('MOSS online checkpoint requires its recorded epoch plan')
    from .dynamic_crop import snapshot as pixel_snapshot
    pixels=pixel_snapshot(trainer)
    return dict(**(dict(dynamic_pixel_fit=pixels) if pixels is not None else {}),format=FORMAT,step=step,epoch_plan=ref)


def queue(trainer,value):
    if policy(trainer.config) is None:
        if value is not None:raise ValueError('MOSS online runtime cannot resume with online crops disabled')
        return
    if not isinstance(value,dict) or value.get('format')!=FORMAT or type(value.get('step')) is not int:
        raise ValueError('MOSS online runtime journal proof is missing or incompatible')
    ref=value.get('epoch_plan')
    if ref is None:
        if value['step']!=0:raise ValueError('MOSS online runtime requires an epoch journal')
    else:
        if not isinstance(ref,dict) or type(ref.get('epoch')) is not int:raise ValueError('Invalid MOSS online epoch runtime reference')
        data=_read(trainer,ref,ref['epoch'])
        if data.get('policy')!=policy(trainer.config):raise ValueError('MOSS online runtime policy differs')
        if ref.get('curriculum')!=data.get('curriculum'):raise ValueError('MOSS online runtime curriculum reference differs')
        if policy(trainer.config).get('concept') is not None:
            from .online_concept import validate_state
            validate_state(data,ref)
        planner=trainer.crop_planner or getattr(trainer,'_moss_concept_resolution',None)
        validate=getattr(planner,'validate_online_journal',None)
        if callable(validate):validate(data)
        from .online_reference import regular,validate_progress
        if regular(policy(trainer.config)):validate_progress(data,ref,step=value['step'],mnt=trainer._grad_mnt_online)
        expected=data['prior_injected_batches']+data['injected_batches']
        if ref.get('prefix_injected_batches')!=expected:raise ValueError('MOSS online runtime batch count differs')
    from .dynamic_crop import queue as pixel_queue
    pixel_queue(trainer,value.get('dynamic_pixel_fit'))
    trainer._moss_online_resume_ref=ref
    trainer._moss_online_resume_step=value['step']


def validate_training_state(trainer,state):
    if policy(trainer.config) is None:return
    ref=getattr(trainer,'_moss_online_resume_ref',None)
    if not isinstance(state,dict) or ref is None or state.get('moss_online_plan')!=ref or state.get('global_step')!=getattr(trainer,'_moss_online_resume_step',None):
        raise ValueError('MOSS online training state does not match its optimizer journal proof')
    if ref.get('concept') is not None and state.get('concept_batch_plan')!=ref['concept'].get('state'):
        raise ValueError('MOSS online concept training state differs from its recorded plan')


def prune(trainer,current_epoch):
    folder=root(trainer);keep={trainer._moss_online_ref['file']}
    for state in Path(trainer.output_dir).glob('*_state.json'):
        try:
            value=json.loads(state.read_text(encoding='utf-8'))
            if not isinstance(value,dict):return
            ref=value.get('moss_online_plan')
        except (OSError,ValueError):return
        if ref is not None:
            if not isinstance(ref,dict) or not isinstance(ref.get('file'),str):return
            name=ref['file'];epoch=ref.get('epoch');sha=ref.get('sha256')
            if type(epoch) is not int or not isinstance(sha,str) or re.fullmatch('[0-9a-f]{64}',sha) is None:return
            if name!=f'epoch-{epoch:06d}-{sha}.json' or (folder/name).is_symlink() or not (folder/name).is_file():return
            keep.add(name)
    plans=[]
    for path in folder.glob('epoch-*.json'):
        if path.is_symlink():return
        try:
            data=path.read_bytes();value=json.loads(data)
            if value.get('format')!=FORMAT or type(value.get('epoch')) is not int:return
            if path.name!=f"epoch-{value['epoch']:06d}-{digest(data)}.json":return
            batches=value.get('batches')
            if not isinstance(batches,list):return
            for batch in batches:
                if not isinstance(batch,list) or not batch:return
                for row in batch:
                    if not isinstance(row,dict) or row.get('kind') not in ('base','online'):return
                    if row['kind']=='online' and (not isinstance(row.get('sha256'),str) or re.fullmatch('[0-9a-f]{64}',row['sha256']) is None):return
        except (OSError,ValueError,AttributeError):return
        plans.append((path,value))
    referenced=set()
    for path,value in plans:
        if value['epoch']<current_epoch and path.name not in keep:path.unlink()
        else:
            for batch in value['batches']:
                for row in batch:
                    if row['kind']=='online':referenced.add(row['sha256'])
    for path in _objects(trainer).glob('*.image'):
        if path.is_symlink() or re.fullmatch('[0-9a-f]{64}',path.stem) is None:continue
        if path.stem not in referenced and digest(path.read_bytes())==path.stem:path.unlink()
