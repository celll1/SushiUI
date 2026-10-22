"""MOSS crop grids switch after complete warmup epochs."""
import hashlib
import json
import math
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.crop_planner import CropPlanner

KEYS=('res_curriculum_enable','res_curriculum_warmup_steps','res_curriculum_warmup_scale')


def settings(config):
    enabled=config.get(KEYS[0],D[KEYS[0]])
    if type(enabled) is not bool:raise ValueError('MOSS res_curriculum_enable must be boolean')
    if not enabled:return None
    value={key:config.get(key,D[key]) for key in KEYS}
    steps=value[KEYS[1]];scale=value[KEYS[2]]
    if type(steps) is not int or steps<0:raise ValueError('MOSS curriculum warmup steps must be a nonnegative integer')
    if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not math.isfinite(scale) or not 0<scale<1:
        raise ValueError('MOSS curriculum warmup scale must be finite in (0,1)')
    return value


class CurriculumCropPlanner(CropPlanner):
    def __init__(self,normal,warmup,switch_epoch):
        self.__dict__.update(normal.__dict__)
        self.normal=normal;self.warmup=warmup;self.switch_epoch=switch_epoch

    def spec_for(self,epoch,image_path,ow,oh):
        planner=self.warmup if epoch<self.switch_epoch else self.normal
        return planner.spec_for(epoch,image_path,ow,oh)

    def fingerprint(self,dataset_fingerprint=None,num_epochs=0):
        value=[self.normal.fingerprint(dataset_fingerprint,num_epochs),self.warmup.fingerprint(dataset_fingerprint,num_epochs),self.switch_epoch]
        return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def prepare(trainer,datasets,epochs,batch_size,mnt,priority,progress_callback=None,*,concept=None):
    config=settings(trainer.config)
    trainer._moss_crop_curriculum=None
    if config is None:return None
    from .priority_crop import counts
    policy=priority
    if concept is not None:
        if priority is not None:raise ValueError('MOSS concept curriculum cannot combine priority ordering')
        from .concept_crop import counts,planning_seed
        trainer._concept_order_seed=planning_seed(trainer)
        policy=concept
    normal=trainer.crop_planner
    alignment=math.lcm(64,normal.divisibility)
    warm_res=sorted({max(alignment,round(res*config[KEYS[2]]/alignment)*alignment) for res in normal.base_resolutions})
    warmup=CropPlanner(dict(trainer.config,crop_plan_seed=normal.seed),warm_res,normal.multi_resolution_mode,normal.divisibility)
    requested=config[KEYS[1]];switch=0
    use_warm=bool(requested and warm_res!=normal.base_resolutions)
    total_epochs=epochs*(2 if use_warm else 1)
    def progress(offset):
        if progress_callback is None:return None
        return lambda **event:progress_callback(**dict(event,step=event['step']+offset,total=total_epochs))
    normal_counts=counts(trainer,datasets,epochs,policy,batch_size,progress(0),planner=normal)
    planned=normal_counts
    warm_counts=normal_counts
    if use_warm:
        warm_counts=counts(trainer,datasets,epochs,policy,batch_size,progress(epochs),planner=warmup)
        total=0
        for count in warm_counts:
            total+=count*mnt;switch+=1
            if total>=requested:break
        planned=warm_counts[:switch]+normal_counts[switch:]
    if trainer.config.get('danbooru_aug_enable',D['danbooru_aug_enable']):
        from .online_curriculum import OnlineCurriculumPlanner
        planner=OnlineCurriculumPlanner(normal,warmup,config,normal_counts,warm_counts,mnt,planned)
        trainer.crop_planner=planner
        trainer._rc_active=use_warm;trainer._rc_switch_epoch=switch;trainer._rc_warmup_res=warm_res
        trainer._rc_normal_res=list(normal.base_resolutions)
        trainer._moss_crop_curriculum=planner.contract
        if concept is not None:planner.contract['concept']=dict(format='moss-concept-crop-v1',config_hash=concept.fingerprint(),seed=trainer._concept_order_seed)
        return planned
    planner=CurriculumCropPlanner(normal,warmup,switch)
    planner._batches_per_epoch=planned
    trainer.crop_planner=planner
    trainer._rc_active=switch>0
    trainer._rc_switch_epoch=switch
    trainer._rc_warmup_res=warm_res
    trainer._moss_crop_curriculum=dict(format='moss-crop-curriculum-v1',options=config,
        normal_resolutions=list(normal.base_resolutions),warmup_resolutions=warm_res,switch_epoch=switch,
        pixel_alignment=normal.divisibility,switch_policy='complete-cumulative-warmup-epochs')
    if concept is not None:
        trainer._moss_crop_curriculum['concept']=dict(format='moss-concept-crop-v1',
            config_hash=concept.fingerprint(),seed=trainer._concept_order_seed)
    return planned
