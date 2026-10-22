"""Validate online collection inputs and surface failed MOSS startup."""
import math
from api.param_defaults import TRAINING_DEFAULTS as D

KEYS=('danbooru_aug_queries','danbooru_aug_weight_static','danbooru_aug_deficiency_enable',
    'danbooru_aug_deficiency_min_count','danbooru_aug_deficiency_top_k','danbooru_aug_deficiency_manual',
    'danbooru_aug_weight_deficiency','danbooru_aug_min_score','danbooru_aug_api_interval',
    'danbooru_aug_dl_speed_kbps','danbooru_speed_check_enable','danbooru_speed_degraded_kbps',
    'danbooru_speed_min_slow_streak','danbooru_speed_min_slow_seconds','danbooru_speed_cooldown_seconds',
    'danbooru_aug_buffer_size')


def validate(config):
    if not config.get('danbooru_aug_enable',D['danbooru_aug_enable']):return
    for key in ('danbooru_aug_queries','danbooru_aug_deficiency_manual'):
        if not isinstance(config.get(key,D[key]),str):raise ValueError('MOSS '+key+' must be a string')
    for key in ('danbooru_aug_deficiency_enable','danbooru_speed_check_enable'):
        if type(config.get(key,D[key])) is not bool:raise ValueError('MOSS '+key+' must be boolean')
    for key in ('danbooru_aug_weight_static','danbooru_aug_weight_deficiency','danbooru_aug_api_interval','danbooru_aug_injection_ratio'):
        value=config.get(key,D[key])
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 or key=='danbooru_aug_injection_ratio' and value==0:
            raise ValueError('MOSS '+key+' must be finite and '+('positive' if key=='danbooru_aug_injection_ratio' else 'nonnegative'))
    for key,minimum in (('danbooru_aug_deficiency_min_count',0),('danbooru_aug_deficiency_top_k',0),
            ('danbooru_aug_dl_speed_kbps',0),('danbooru_speed_degraded_kbps',1),('danbooru_speed_min_slow_streak',1),
            ('danbooru_speed_min_slow_seconds',0),('danbooru_speed_cooldown_seconds',0),('danbooru_aug_injection_interval',1),
            ('danbooru_aug_min_score',None),('danbooru_aug_buffer_size',0)):
        value=config.get(key,D[key])
        if key=='danbooru_aug_buffer_size' and value is None:continue
        if type(value) is not int or minimum is not None and value<minimum:
            raise ValueError('MOSS '+key+' must be an integer'+(' >= '+str(minimum) if minimum is not None else ''))
    if not config.get('crop_augment_enable',D['crop_augment_enable']) and config.get('latent_encoding_mode',D['latent_encoding_mode']) not in ('swap_onthefly','onthefly_gpu'):
        raise ValueError('MOSS online collection requires on-the-fly latents')


def setup_failed(trainer,error):
    collector=getattr(trainer,'_danbooru_collector',None)
    if collector is not None:
        try:
            collector.stop()
            thread=getattr(collector,'_thread',None)
            if thread is not None and thread.is_alive():raise RuntimeError('collector thread remains alive')
        except Exception as cleanup_error:
            raise ValueError('MOSS online collector setup and cleanup failed') from cleanup_error
    trainer._danbooru_collector=None
    raise ValueError('MOSS online collector setup failed') from error
