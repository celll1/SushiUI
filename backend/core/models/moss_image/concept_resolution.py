"""Exact noncrop concept curriculum geometry and occurrence accounting."""
import hashlib
import json
import math
import random
from core.training.bucketing import BucketManager,BucketResolution
from core.training.concept_batch_order import build_concept_batch_plan
from core.training.sample_occurrence import stable_seed,source_identity
from .concept_crop import planning_seed
from .curriculum_crop import settings,KEYS
from api.param_defaults import TRAINING_DEFAULTS as D


class ConceptResolutionPlan:
    def __init__(self,trainer,datasets,epochs,batch_size,mnt,concept,manager,progress=None,*,pixel_strategy=None):
        self.trainer=trainer;self.concept=concept;self.epochs=epochs;self.batch_size=batch_size
        self.seed=planning_seed(trainer);trainer._concept_order_seed=self.seed
        self.options=settings(trainer.config);self.normal=list(trainer._rc_normal_res)
        alignment=math.lcm(64,trainer._arch_pixel_align())
        self.warm=sorted({max(alignment,round(r*self.options[KEYS[2]]/alignment)*alignment) for r in self.normal})
        self.managers={}
        if manager is not None:
            for phase,grid in (('normal',self.normal),('warmup',self.warm)):
                self.managers[phase]=BucketManager(base_resolutions=grid,divisibility=manager.divisibility,
                    strategy=manager.strategy,multi_resolution_mode=manager.multi_resolution_mode,
                    separate_by_reference=manager.separate_by_reference)
        pairs=[(item,dataset) for dataset in datasets for item in dataset.items]
        for item,_ in pairs:trainer._seed_orig_size_from_db(item)
        requested=self.options[KEYS[1]];use_warm=bool(requested and self.warm!=self.normal)
        counts={};done=0;total=epochs*(2 if use_warm else 1)
        for phase in ('normal','warmup') if use_warm else ('normal',):
            values=[]
            for epoch in range(epochs):
                trainer._check_stop_requested()
                prepared=self.prepared(pairs,epoch,phase)
                values.append(len(build_concept_batch_plan(prepared,batch_size,concept,epoch,self.seed).batches))
                done+=1
                if progress:progress(phase='resolution_precompute',step=done,total=total)
            counts[phase]=values
        self.switch=0;accumulated=0
        if use_warm:
            for count in counts['warmup']:
                accumulated+=count*mnt;self.switch+=1
                if accumulated>=requested:break
        self.planned=counts.get('warmup',[])[:self.switch]+counts['normal'][self.switch:]
        policy=dict(bucketing=manager is not None,alignment=trainer._arch_pixel_align())
        if manager is not None:
            policy.update(strategy=manager.strategy,mode=manager.multi_resolution_mode,separate_by_reference=manager.separate_by_reference)
        online=pixel_strategy if pixel_strategy is not None else manager.strategy if manager is not None else trainer.config.get('bucket_strategy',D['bucket_strategy'])
        from .disk_latents import policy as disk_policy
        disk=disk_policy(trainer,mode=trainer.config.get('latent_encoding_mode',D['latent_encoding_mode']))
        self.contract=dict(pixel_transform=dict(online=online,disk=disk or 'center-crop-v1'),format='moss-concept-resolution-v1',options=self.options,normal_resolutions=self.normal,
            warmup_resolutions=self.warm,switch_epoch=self.switch,concept_hash=concept.fingerprint(),seed=self.seed,
            batch_size=batch_size,mnt=mnt,epochs=epochs,geometry=policy,
            selection='original-size-per-item-epoch-v1',switch_policy='complete-cumulative-warmup-epochs',
            counts_sha256=hashlib.sha256(json.dumps(self.planned).encode()).hexdigest())
        trainer._rc_active=self.switch>0;trainer._rc_switch_epoch=self.switch;trainer._rc_warmup_res=self.warm

    def phase(self,epoch):return 'warmup' if epoch<self.switch else 'normal'

    def prepared(self,pairs,epoch,phase=None,*,include_unfit=False):
        phase=phase or self.phase(epoch);manager=self.managers.get(phase);result=[]
        for position,(item,dataset) in enumerate(pairs):
            if position%2048==0:self.trainer._check_stop_requested()
            copy=dict(item)
            copy.pop('bucket_width',None);copy.pop('bucket_height',None)
            ow,oh=self.trainer._get_original_size_for_item(item)
            copy.update(width=ow,height=oh)
            if manager is not None:
                rng=random.Random(stable_seed(self.seed,epoch,str(dataset.unique_id),source_identity(item),'moss-resolution-v1'))
                bucket=manager.select_bucket(ow,oh,rng=rng);copy.update(width=bucket.width,height=bucket.height)
            result.append((copy,dataset))
        if manager is None:
            self.trainer._fit_items_to_base_area([item for item,_ in result],self.warm if phase=='warmup' else self.normal)
        for item,_ in result:item.update(bucket_width=item['width'],bucket_height=item['height'])
        return result if include_unfit else [(item,ds) for item,ds in result
            if (item['width'],item['height']) not in self.trainer._unfittable_buckets]

    def counts(self,seed):
        if seed!=self.seed:raise ValueError('MOSS concept resolution seed changed after planning')
        return list(self.planned)

    def apply(self,pairs,epoch,manager):
        prepared=self.prepared(pairs,epoch,include_unfit=True)
        source={(str(dataset.unique_id),item['image_path']):item for item,dataset in pairs}
        if manager is not None:
            self.trainer._rc_apply_bucketing_grid(manager,self.warm if self.phase(epoch)=='warmup' else self.normal)
            manager.buckets={}
        for item,dataset in prepared:
            original=source[str(dataset.unique_id),item['image_path']]
            original.update(width=item['width'],height=item['height'],bucket_width=item['width'],bucket_height=item['height'])
            if manager is not None and (item['width'],item['height']) not in self.trainer._unfittable_buckets:
                ow,oh=self.trainer._get_original_size_for_item(original)
                refs=item.get('reference_images',[])
                manager.assign_image_to_bucket(image_path=item['image_path'],width=ow,height=oh,caption=item.get('caption',''),
                    dataset_unique_id=dataset.unique_id,has_reference=bool(refs),reference_images=refs or None,
                    forced_bucket=BucketResolution(item['width'],item['height']))
        self.trainer._rc_current_phase=self.phase(epoch)


def prepare(trainer,datasets,epochs,batch_size,mnt,concept,manager,progress=None,*,pixel_strategy=None):
    if trainer.config.get('danbooru_aug_enable',D['danbooru_aug_enable']):
        from .online_resolution import OnlineConceptResolution
        return OnlineConceptResolution(trainer,datasets,epochs,batch_size,mnt,concept,manager,progress,pixel_strategy=pixel_strategy)
    if settings(trainer.config) is None:return None
    return ConceptResolutionPlan(trainer,datasets,epochs,batch_size,mnt,concept,manager,progress,pixel_strategy=pixel_strategy)
