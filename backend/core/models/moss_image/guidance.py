"""Validated MOSS flow guidance using the shared CFG curves and quantile clamp."""
import math
import torch
from api.param_defaults import GENERATION_DEFAULTS,TRAINING_DEFAULTS

KEYS=('cfg_schedule_type','cfg_schedule_min','cfg_schedule_max','cfg_schedule_power',
      'cfg_rescale_snr_alpha','dynamic_threshold_percentile','dynamic_threshold_mimic_scale')
SCHEDULES=('constant','linear','quadratic','cosine','exponential','snr_based')


def normalize_guidance(values=None,*,training=False):
    values=values or {}
    defaults=TRAINING_DEFAULTS if training else GENERATION_DEFAULTS
    prefix='sample_' if training else ''
    options={key:values.get(prefix+key,defaults[prefix+key]) for key in KEYS}
    if options['cfg_schedule_type'] not in SCHEDULES:raise ValueError('Invalid MOSS CFG schedule type')
    for key in KEYS[1:]:
        value=options[key]
        if key=='cfg_schedule_max' and value is None:continue
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f'MOSS {key} must be finite and nonnegative')
    if options['cfg_schedule_power']==0:raise ValueError('MOSS cfg_schedule_power must be positive')
    if options['dynamic_threshold_percentile']>100:raise ValueError('MOSS threshold percentile must be in [0,100]')
    return options


def needs_negative(cfg,options):
    kind=options['cfg_schedule_type']
    if kind=='constant' or kind=='snr_based' and options['cfg_rescale_snr_alpha']==0:return cfg!=1
    end=cfg if options['cfg_schedule_max'] is None else options['cfg_schedule_max']
    return options['cfg_schedule_min']!=1 or end!=1


def scales_at(cfg,sigma,options,batch,conditional=None,null=None):
    adaptive=options['cfg_schedule_type']=='snr_based' and options['cfg_rescale_snr_alpha']>0
    ratios=None
    if adaptive and null is not None:
        # Per-image FP64 reductions prevent batch coupling and FP32 norm overflow.
        base=null.double().flatten(1)
        delta=conditional.double().flatten(1)-base
        norms=base.norm(dim=1).tolist();diffs=delta.norm(dim=1).tolist()
        ratios=[(diff/norm)**2 if norm>1e-8 else None for norm,diff in zip(norms,diffs)]
    if options['cfg_schedule_type']=='constant':return [float(cfg)]*batch,ratios
    from core.inference.custom_sampling import calculate_dynamic_cfg
    values=[calculate_dynamic_cfg(sigma=float(sigma),sigma_max=1.,cfg_base=cfg,
        cfg_schedule_type=options['cfg_schedule_type'],cfg_schedule_min=options['cfg_schedule_min'],
        cfg_schedule_max=options['cfg_schedule_max'],cfg_schedule_power=options['cfg_schedule_power'],
        snr=None if ratios is None else ratios[index],cfg_rescale_snr_alpha=options['cfg_rescale_snr_alpha'])
        for index in range(batch)]
    if any(not math.isfinite(value) or value<0 for value in values):raise ValueError('MOSS CFG curve produced an invalid scale')
    return values,ratios


def clip_prediction(prediction,options):
    if options['dynamic_threshold_percentile']==0:return prediction
    from core.inference.custom_sampling import dynamic_thresholding
    return dynamic_thresholding(prediction,percentile=options['dynamic_threshold_percentile'],
        clamp_value=options['dynamic_threshold_mimic_scale'])


def style_marginals(prediction,base,skipped,prefixes,skip_prefixes,groups,scales,slg_scale):
    weights=base.new_tensor(scales).reshape(-1,1,1,1)
    exact_one=base.new_tensor([value==1 for value in scales],dtype=torch.bool).reshape(-1,1,1,1)
    previous,previous_skip=base,skipped
    for position,(current,(_,gain)) in enumerate(zip(prefixes,groups)):
        current_skip=None if skip_prefixes is None else skip_prefixes[position]
        delta=current-previous
        if skipped is not None:delta=torch.where(exact_one,current_skip-previous_skip,delta)
        prediction=prediction+(weights if gain is None else gain)*delta
        if skipped is not None:
            extra=(current-current_skip)-(previous-previous_skip)
            prediction=prediction+slg_scale*(1. if gain is None else gain)*extra
        previous,previous_skip=current,current_skip
    return prediction
