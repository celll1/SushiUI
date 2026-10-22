"""Masked CFG with independent caption contexts and unchanged-side reuse."""
import math
import torch
from api.param_defaults import GENERATION_DEFAULTS as D


def settings(values):
    keys=('region_prompt','region_negative_prompt','region_prompt_strength','region_prompt_method','region_mask_feather')
    result={key:values.get(key,D[key]) for key in keys}
    if any(not isinstance(result[key],str) for key in keys[:2]):raise ValueError('MOSS regional prompts must be strings')
    strength,feather=result['region_prompt_strength'],result['region_mask_feather']
    if type(strength) not in (int,float) or not math.isfinite(strength) or not 0<=strength<=2:
        raise ValueError('MOSS region_prompt_strength must be finite in [0,2]')
    if type(feather) not in (int,float) or not math.isfinite(feather) or feather<0:
        raise ValueError('MOSS region_mask_feather must be finite and nonnegative')
    if result['region_prompt_method'] not in ('cfg','attention'):raise ValueError('MOSS region_prompt_method must be cfg or attention')
    return result


def requested(options):
    return options['region_prompt_strength']>0 and bool(options['region_prompt'].strip() or options['region_negative_prompt'].strip())


def describe(options,masked):
    return dict(requested=requested(options),masked=masked,applied=False,
        requested_method=options['region_prompt_method'],effective_method=options['region_prompt_method'],
        strength=options['region_prompt_strength'],feather=options['region_mask_feather'],
        has_positive=bool(options['region_prompt'].strip()),has_negative=bool(options['region_negative_prompt'].strip()),
        evaluations=0,contexts=[],stages=[],reason='passthrough' if masked else 'no_mask')


def append(main,main_mask,extra,extra_mask):
    if main.ndim!=3 or extra.ndim!=3 or main.shape[0]!=extra.shape[0] or main.shape[2]!=extra.shape[2] or main.device!=extra.device or main.dtype!=extra.dtype:
        raise ValueError('MOSS regional caption features must match main batch, width, dtype and device')
    masks=[]
    for value,mask in [(main,main_mask),(extra,extra_mask)]:
        if mask is None:mask=torch.ones(value.shape[:2],dtype=torch.bool,device=value.device)
        if mask.shape!=value.shape[:2] or mask.dtype!=torch.bool or mask.device!=value.device:
            raise ValueError('MOSS regional caption masks must match caption features')
        if not torch.isfinite(value).all():raise ValueError('MOSS regional caption features must be finite')
        masks.append(mask)
    return torch.cat((main,extra),1),torch.cat(masks,1)


def compose(conditional,null,skipped,scales,slg_scale,*,styled=None,styled_skipped=None,groups=()):
    one=conditional.new_tensor([value==1 for value in scales],dtype=torch.bool).reshape(-1,1,1,1)
    if null is None or all(value==1 for value in scales):prediction=conditional
    elif len(set(scales))==1:prediction=null+scales[0]*(conditional-null)
    else:prediction=torch.where(one,conditional,null+conditional.new_tensor(scales).reshape(-1,1,1,1)*(conditional-null))
    if skipped is not None:
        if all(value==1 for value in scales):prediction=skipped
        elif any(value==1 for value in scales):prediction=torch.where(one,skipped,prediction)
        prediction=prediction+slg_scale*(conditional-skipped)
    if styled is not None:
        from .guidance import style_marginals
        prediction=style_marginals(prediction,conditional,skipped,styled,styled_skipped,groups,scales,slg_scale)
    return prediction


class RegionalPrompt:
    def __init__(self,options,mask,record):
        from core.inference.custom_sampling import _build_region_mask_feather
        if mask.ndim!=4 or mask.shape[1]!=1 or not torch.isfinite(mask).all() or torch.any((mask<0)|(mask>1)):
            raise ValueError('MOSS regional mask must be finite [B,1,H,W] in [0,1]')
        sigma=min(options['region_mask_feather'],max(mask.shape[-2:]))
        self.empty=not bool(torch.any(mask))
        self.mask=mask.float() if self.empty else _build_region_mask_feather(mask.float(),sigma)
        self.options=options;self.record=record;self.rows={};self._signature=None;self._contexts=None
        record.update(effective_feather=sigma,feather_capped=sigma!=options['region_mask_feather'],
            mask_shape=list(mask.shape),reason='prepared',mask_basis='prepared_repaint_before_pin_relaxation')

    def bind(self,rows):self.rows=rows

    def contexts(self,positive,positive_mask,negative,negative_mask):
        extra=self.rows.get('region_positive');extra_mask=self.rows.get('region_positive_mask')
        null_extra=self.rows.get('region_negative');null_mask=self.rows.get('region_negative_mask')
        signature=tuple(id(value) for value in (positive,positive_mask,negative,negative_mask,extra,extra_mask,null_extra,null_mask))
        if self.empty:return None,None
        if signature!=self._signature:
            self._context_sources=(positive,positive_mask,negative,negative_mask,extra,extra_mask,null_extra,null_mask)
            p=None if extra is None else append(positive,positive_mask,extra,extra_mask)
            n=None if null_extra is None or negative is None else append(negative,negative_mask,null_extra,null_mask)
            self._contexts=(p,n);self._signature=signature
            self.record['contexts'].append(dict(positive_tokens=None if p is None else p[1].sum(1).tolist(),
                negative_tokens=None if n is None else n[1].sum(1).tolist()))
        return self._contexts

    def blend(self,main,regional,*,index,stage,sigma,scales,evaluations):
        self.record.update(applied=True,reason='applied')
        self.record['evaluations']+=evaluations
        self.record['stages'].append(dict(index=index,stage=stage,sigma=float(sigma),scales=list(scales),evaluations=evaluations))
        return main+self.options['region_prompt_strength']*self.mask*(regional-main)
