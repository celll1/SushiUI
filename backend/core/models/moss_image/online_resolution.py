"""Recorded online concept pools on ordinary bucket/area-fit geometry."""
import hashlib
import json
import math
from io import BytesIO
from PIL import Image
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.bucketing import BucketManager
from core.training.concept_batch_order import build_concept_batch_plan
from .concept_crop import planning_seed
from .concept_resolution import ConceptResolutionPlan
from .curriculum_crop import settings,KEYS
from .online_curriculum import OnlineCurriculumPlanner

FORMAT='moss-online-concept-resolution-v1'


class ResolutionGrid:
    """Geometry metadata for the observed epoch timeline."""
    def __init__(self,resolutions,alignment):
        self.base_resolutions=list(resolutions);self.divisibility=alignment

    def fingerprint(self,dataset_fingerprint=None,num_epochs=0):
        return hashlib.sha256(json.dumps([FORMAT,self.base_resolutions,self.divisibility,dataset_fingerprint,num_epochs]).encode()).hexdigest()


class OnlineConceptResolution(ConceptResolutionPlan):
    def __init__(self,trainer,datasets,epochs,batch_size,mnt,concept,manager,progress=None,*,pixel_strategy=None):
        self.trainer=trainer;self.concept=concept;self.epochs=epochs;self.batch_size=batch_size
        self.seed=planning_seed(trainer);trainer._concept_order_seed=self.seed
        self.options=settings(trainer.config) or {key:D[key] for key in KEYS}
        self.pixel_strategy=pixel_strategy if pixel_strategy is not None else trainer.config.get('bucket_strategy',D['bucket_strategy'])
        self.normal=list(trainer._rc_normal_res);alignment=math.lcm(64,trainer._arch_pixel_align())
        self.warm=sorted({max(alignment,round(r*self.options[KEYS[2]]/alignment)*alignment) for r in self.normal})
        self.managers={}
        if manager is not None:
            for phase,grid in (('normal',self.normal),('warmup',self.warm)):
                self.managers[phase]=BucketManager(base_resolutions=grid,divisibility=manager.divisibility,
                    strategy=manager.strategy,multi_resolution_mode=manager.multi_resolution_mode,
                    separate_by_reference=manager.separate_by_reference)
        pairs=[(item,dataset) for dataset in datasets for item in dataset.items]
        for item,_ in pairs:trainer._seed_orig_size_from_db(item)
        use_warm=bool(self.options[KEYS[0]] and self.options[KEYS[1]] and self.warm!=self.normal)
        counts={};done=0;total=epochs*(2 if use_warm else 1)
        for phase in ('normal','warmup') if use_warm else ('normal',):
            values=[]
            for epoch in range(epochs):
                trainer._check_stop_requested()
                values.append(len(build_concept_batch_plan(self.prepared(pairs,epoch,phase),batch_size,concept,epoch,self.seed).batches))
                done+=1
                if progress:progress(phase='resolution_precompute',step=done,total=total)
            counts[phase]=values
        self.switch=0;accumulated=0
        if use_warm:
            for count in counts['warmup']:
                accumulated+=count*mnt;self.switch+=1
                if accumulated>=self.options[KEYS[1]]:break
        self.planned=counts.get('warmup',[])[:self.switch]+counts['normal'][self.switch:]
        effective=dict(self.options)
        if not use_warm:effective[KEYS[1]]=0
        self.timeline=OnlineCurriculumPlanner(ResolutionGrid(self.normal,trainer._arch_pixel_align()),
            ResolutionGrid(self.warm,trainer._arch_pixel_align()),effective,counts['normal'],counts.get('warmup',counts['normal']),mnt,self.planned)
        geometry=dict(bucketing=manager is not None,alignment=trainer._arch_pixel_align())
        if manager is not None:
            geometry.update(strategy=manager.strategy,mode=manager.multi_resolution_mode,separate_by_reference=manager.separate_by_reference)
        transform=self.pixel_strategy
        self.contract=dict(format=FORMAT,options=self.options,normal_resolutions=self.normal,warmup_resolutions=self.warm,
            geometry=geometry,pixel_transform=transform,seed=self.seed,concept_hash=concept.fingerprint(),batch_size=batch_size,
            epochs=epochs,mnt=mnt,timeline=self.timeline.contract,selection='canonical-source-per-item-epoch-v1')
        trainer._rc_active=use_warm;trainer._rc_switch_epoch=self.switch;trainer._rc_warmup_res=self.warm

    def geometry_recipe(self,item):
        return dict(policy='ordinary-center-crop-v1',strategy='crop',source_size=list(self.trainer._get_original_size_for_item(item)))

    def prepared(self,pairs,epoch,phase=None,*,include_unfit=False):
        result=super().prepared(pairs,epoch,phase,include_unfit=include_unfit)
        if self.pixel_strategy=='crop':
            for item,_ in result:item['_moss_regular_geometry']=self.geometry_recipe(item)
        return result

    def apply(self,pairs,epoch,manager):
        super().apply(pairs,epoch,manager)
        if self.pixel_strategy=='crop':
            for item,_ in pairs:item['_moss_regular_geometry']=self.geometry_recipe(item)

    def phase(self,epoch):
        return self.timeline._phases.get(epoch,'warmup' if epoch<self.switch else 'normal')

    def counts(self,seed):
        if seed!=self.seed:raise ValueError('MOSS online concept geometry seed changed')
        return list(self.timeline._batches_per_epoch)

    def begin_online_epoch(self,trainer,epoch):
        self.timeline.begin_online_epoch(trainer,epoch);self.switch=self.timeline.switch_epoch

    def online_state(self,epoch,base_count):return self.timeline.online_state(epoch,base_count)

    def validate_online_journal(self,value):return self.timeline.validate_online_journal(value)

    def finish_online_epoch(self,trainer,value):
        self.timeline.finish_online_epoch(trainer,value);self.planned=list(self.timeline._batches_per_epoch)


def record(trainer,ready,epoch,dataset):
    from . import online_crop as online
    from core.training.caption_processor import process_caption_with_tag_data
    with Image.open(BytesIO(ready.image_bytes)) as image:image.load();size=list(image.size)
    sha=online._object(trainer,ready.image_bytes);identity=f'danbooru://{ready.post_id}/{sha}'
    caption=process_caption_with_tag_data(ready.tag_data,epoch,identity,trainer._danbooru_caption_config or {})
    row=dict(kind='online',post_id=ready.post_id,sha256=sha,identity=identity,caption=caption,tag_data=ready.tag_data,size=size)
    item=_source(trainer,row)
    prepared=trainer._moss_concept_resolution.prepared([(item,dataset)],epoch,include_unfit=True)[0][0]
    return dict(row,geometry=[prepared['width'],prepared['height']])


def _source(trainer,row):
    from .online_crop import _path
    path=_path(trainer,row['sha256'])
    with Image.open(path) as image:
        if list(image.size)!=row['size']:raise ValueError('MOSS online source dimensions changed')
    if row['identity']!=f"danbooru://{row['post_id']}/{row['sha256']}":raise ValueError('MOSS online source identity differs')
    return dict(image_path=str(path),width=row['size'][0],height=row['size'][1],caption=row['caption'],
        _sample_identity=row['identity'],_moss_online_identity=row['identity'],_moss_online=True,_danbooru=True)


def item(trainer,row,epoch,dataset):
    prepared=trainer._moss_concept_resolution.prepared([(_source(trainer,row),dataset)],epoch,include_unfit=True)[0][0]
    if [prepared['width'],prepared['height']]!=row['geometry']:raise ValueError('MOSS recorded online geometry differs')
    return prepared
