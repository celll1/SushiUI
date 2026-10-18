"""MOSS epoch crops use the shared pixel planner and bind its active policy."""
import math
from api.param_defaults import TRAINING_DEFAULTS as D

FIELDS=('crop_augment_enable','crop_full_image_prob','crop_max_bucket_prob','crop_min_area_ratio',
    'crop_min_short_side_px','crop_aspect_mode','crop_position_mode','crop_smaller_bucket_mode',
    'crop_smaller_scale_range','full_crop_position_mode','crop_microcond_mode','crop_plan_seed')


def settings(config,method=None):
    enabled=config.get('crop_augment_enable',D['crop_augment_enable'])
    if type(enabled) is not bool:raise ValueError('MOSS crop_augment_enable must be boolean')
    if not enabled:return None
    if config.get('enable_bucketing',D['enable_bucketing']) is not True:raise ValueError('MOSS crop augmentation requires enable_bucketing=true')
    if config.get('danbooru_aug_enable',D['danbooru_aug_enable']):
        raise ValueError('MOSS crop augmentation requires fixed image datasets without online injection')
    from .curriculum_crop import settings as curriculum_settings
    curriculum_settings(config)
    from .priority_crop import parse
    parse(config.get('priority_training'))
    options={key:config.get(key,D[key]) for key in FIELDS}
    for key in ('crop_full_image_prob','crop_max_bucket_prob','crop_min_area_ratio'):
        value=options[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1 or key=='crop_min_area_ratio' and value==0:
            raise ValueError(f'MOSS {key} must be finite in '+('(0,1]' if key=='crop_min_area_ratio' else '[0,1]'))
    for key,minimum in (('crop_min_short_side_px',1),('crop_plan_seed',0)):
        if type(options[key]) is not int or options[key]<minimum:raise ValueError(f'MOSS {key} must be an integer >= {minimum}')
    for key,choices in (('crop_aspect_mode',('source','free')),('crop_position_mode',('random','corner')),
            ('crop_smaller_bucket_mode',('base_res','scale_range')),('full_crop_position_mode',('center','fixed_corner','random')),
            ('crop_microcond_mode',('kohya',))):
        if options[key] not in choices:raise ValueError(f'MOSS {key} must be one of {choices}')
    interval=options['crop_smaller_scale_range']
    if interval is None:interval=D['crop_smaller_scale_range']
    if not isinstance(interval,(list,tuple)) or len(interval)!=2 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in interval) or not 0<interval[0]<=interval[1]<=1:
        raise ValueError('MOSS crop_smaller_scale_range must be an ordered pair in (0,1]')
    options['crop_smaller_scale_range']=list(interval)
    return options


def recipe(trainer):
    from .partition_offload import trainer_method
    options=settings(trainer.config,trainer_method(trainer))
    if options is None:return None
    planner=getattr(trainer,'crop_planner',None)
    resolutions=getattr(planner,'base_resolutions',None) or trainer.config.get('base_resolutions') or D['base_resolutions']
    mode=getattr(planner,'multi_resolution_mode',None) or trainer.config.get('multi_resolution_mode',D['multi_resolution_mode'])
    control=dict(control_geometry='original-pixel-crop-v1') if trainer_method(trainer)=='controlnet' else {}
    curriculum=getattr(trainer,'_moss_crop_curriculum',None)
    if curriculum is not None:control['curriculum']=curriculum
    priority=getattr(trainer,'_moss_crop_priority',None)
    if priority is not None:control['priority']=priority
    return dict(format='moss-epoch-crop-v1',options=options,pixel_alignment=trainer._arch_pixel_align(),
        base_resolutions=list(resolutions),multi_resolution_mode=mode,
        latent_encoding='onthefly',microconditioning='unused',**control)
