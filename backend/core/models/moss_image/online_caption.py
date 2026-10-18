"""Online tag-prefix protection and isolated whole-caption draws."""
import math
import random
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.sample_occurrence import stable_seed

FORMAT='moss-online-caption-v1'


def validate(config):
    enabled=config.get('danbooru_aug_enable',D['danbooru_aug_enable'])
    if type(enabled) is not bool:raise ValueError('MOSS danbooru_aug_enable must be boolean')
    if not enabled:return
    for key in ('danbooru_aug_tag_dropout_rate','danbooru_aug_caption_dropout_rate'):
        value=config.get(key,D[key])
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
            raise ValueError('MOSS '+key+' must be finite in [0,1]')
    for key in ('danbooru_aug_keep_tokens','danbooru_aug_tag_dropout_keep_first_n','danbooru_aug_shuffle_keep_first_n',
            'danbooru_aug_max_caption_tags','danbooru_aug_max_posts_per_query'):
        value=config.get(key,D[key]);minimum=1 if key=='danbooru_aug_max_posts_per_query' else 0
        if type(value) is not int or value<minimum:raise ValueError('MOSS '+key+' has an invalid integer range')
    for key in ('danbooru_aug_shuffle_tags','danbooru_aug_include_rating_tag','danbooru_quality_tag_enable','danbooru_quality_tag_attach_negative'):
        if type(config.get(key,D[key])) is not bool:raise ValueError('MOSS '+key+' must be boolean')


def recipe(config):
    if not config.get('danbooru_aug_enable',D['danbooru_aug_enable']):return None
    dropout=config.get('danbooru_aug_caption_dropout_rate',D['danbooru_aug_caption_dropout_rate'])>0
    prefix=config.get('danbooru_aug_tag_dropout_rate',D['danbooru_aug_tag_dropout_rate'])>0 and config.get(
        'danbooru_aug_keep_tokens',D['danbooru_aug_keep_tokens'])>config.get('danbooru_aug_tag_dropout_keep_first_n',D['danbooru_aug_tag_dropout_keep_first_n'])
    return dict(format=FORMAT,whole_caption_rng='source-epoch-run' if dropout else 'inactive',protected_tag_prefix=bool(prefix),options={key:config.get(key,D[key]) for key in ('danbooru_aug_caption_dropout_rate','danbooru_aug_tag_dropout_rate','danbooru_aug_tag_dropout_keep_first_n','danbooru_aug_keep_tokens','danbooru_aug_shuffle_tags','danbooru_aug_shuffle_keep_first_n')}) if dropout or prefix else None


def process(trainer,tags,epoch,identity):
    from core.training.caption_processor import process_caption_with_tag_data
    options=trainer._danbooru_caption_config or {}
    if not options.get('caption_dropout_rate'):return process_caption_with_tag_data(tags,epoch,identity,options)
    seed=getattr(trainer,'run_seed',getattr(trainer,'config',{}).get('seed',D['seed']))
    rng=random.Random(stable_seed(FORMAT,seed,epoch,identity))
    return process_caption_with_tag_data(tags,epoch,identity,options,caption_dropout_rng=rng)
