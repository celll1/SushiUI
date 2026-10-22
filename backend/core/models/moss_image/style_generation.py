"""Active-codec style preparation and exact positive-branch stage execution."""
from dataclasses import dataclass,asdict,replace
import math
import re
from PIL import Image
import torch
from core.inference.reference_style import style_config_from_dict
from .reference_guide import GuideConfig,prepare,validate_prepared
from .style_transfer import Frame,scope
from api.param_defaults import STYLE_TRANSFER_UI_DEFAULTS


def normalize(entries,model,requested=None):
    if not isinstance(entries,(list,tuple)) or any(not isinstance(entry,dict) for entry in entries):
        raise ValueError('MOSS styles require an ordered decoded entry list')
    raw=[entry for entry in requested or [] if entry.get('is_style_transfer')]
    if raw and len(raw)!=len(entries):raise ValueError('Every MOSS Style Transfer requires a decoded reference image')
    normalized=[]
    for index,entry in enumerate(entries):
        entry=dict(entry)
        for key,public in (('rope_offset','style_rope_offset'),('late_release','style_late_release'),('style_guidance_scale','style_guidance_scale')):
            if entry.get(key) is None:entry[key]=STYLE_TRANSFER_UI_DEFAULTS[public]
        if not isinstance(entry.get('image'),Image.Image):raise ValueError('MOSS style requires a decoded reference image')
        source=raw[index] if raw else {}
        if any(source.get(key) for key in ('layer_weights','prompt','is_lllite','enable_preprocessor','is_reference_guide')):
            raise ValueError('MOSS Style Transfer does not accept Control/Guide flags, prompts or preprocessing')
        for key in ('ref_k_strength','adain_strength','value_adain_strength','ref_value_mix','high_scale_start','high_scale_end','low_scale_start','low_scale_end','beta','late_release','style_guidance_scale'):
            value=entry.get(key)
            if value is not None and (type(value) not in (int,float) or not math.isfinite(value) or value<0):
                raise ValueError('MOSS style numeric options must be finite nonnegative numbers')
        for key in ('start_step','end_step','rope_offset'):
            value=entry.get(key)
            if value is not None and type(value) is not int:raise ValueError('MOSS style step/offset options must be integers')
        bounds=entry.get('block_range')
        if isinstance(bounds,str) and not bounds.strip():entry={**entry,'block_range':None};bounds=None
        if bounds is not None and not (isinstance(bounds,str) and re.fullmatch(r'\d+-\d+',bounds.strip()) or isinstance(bounds,(list,tuple)) and len(bounds)==2 and all(type(v) is int for v in bounds)):
            raise ValueError('MOSS style block range must select an inclusive integer pair')
        cfg=style_config_from_dict(entry)
        if cfg.transfer_type not in ('style','character') or cfg.value_mode not in ('target_adain','ref_raw'):
            raise ValueError('MOSS style transfer/value mode is unsupported')
        if any(getattr(cfg,name)>1 for name in ('adain_strength','value_adain_strength','ref_value_mix')):
            raise ValueError('MOSS style blend values must lie within [0,1]')
        if not 0<=cfg.start_step<=cfg.end_step<=1000:raise ValueError('MOSS style steps must be ordered within [0,1000]')
        if not -(2**31)<=cfg.rope_offset<2**31:raise ValueError('MOSS style RoPE offset must be signed int32')
        if cfg.late_release>1:raise ValueError('MOSS style late release must be within [0,1]')
        if cfg.inject_all_cfg_branches or source.get('inject_all_cfg_branches'):raise ValueError('MOSS style injection applies only to positive CFG/SLG branches')
        cfg.resolve_default_block_range(len(model.layers))
        if not 0<=cfg.block_range[0]<=cfg.block_range[1]<len(model.layers):raise ValueError('MOSS style block range exceeds native depth')
        width=model.config.dim//model.config.num_heads
        cfg.axes_dims=(width//4,)*4;cfg.rope_layout='global_rotate_half';cfg._freq_cache.clear()
        normalized.append((entry['image'],cfg))
    return normalized


@dataclass(frozen=True)
class PreparedStyle:
    reference:object
    config:object
    index:int


def describe(entries):
    from .reference_guide import describe as identity
    result=[]
    for index,(image,cfg) in enumerate(entries):
        row=identity(GuideConfig(image,0.,cfg.start_step,cfg.end_step,index));row.pop('strength')
        row['config']={key:value for key,value in asdict(cfg).items() if not key.startswith('_')};result.append(row)
    return result


@torch.no_grad()
def prepare_styles(vae,entries,**kwargs):
    configs=[GuideConfig(image,float(bool(cfg.ref_k_strength or cfg.adain_strength)),cfg.start_step,cfg.end_step,index) for index,(image,cfg) in enumerate(entries)]
    references,records=prepare(vae,configs,noise_domain='moss-style-transfer-v1',**kwargs)
    metadata=describe(entries)
    for row,record in zip(metadata,records):
        row.update({key:value for key,value in record.items() if key not in ('strength','start_step','end_step')})
        row['noise_domain']='moss-style-transfer-v1'
    return tuple(PreparedStyle(reference,entries[reference.config.index][1],reference.config.index) for reference in references),metadata


def release_factor(config,index,total):
    progress=index/max(total-1,1);start=config.late_release
    if not start:return 1.
    if progress>=1:return 0.
    return 1. if progress<=start else (1-progress)/(1-start)


class StyleExecutor:
    def __init__(self,model,styles,shape,device,combine_mode,cancel):
        from api.param_defaults import STYLE_TRANSFER_UI_DEFAULTS
        if combine_mode is None:combine_mode=STYLE_TRANSFER_UI_DEFAULTS['style_combine_mode']
        if combine_mode not in ('stack','common_concept'):raise ValueError('MOSS style combine mode must be stack or common_concept')
        validate_prepared([style.reference for style in styles],shape,device)
        self.model,self.styles,self.combine_mode,self.cancel=model,tuple(styles),combine_mode,cancel
        self.independent=any(style.config.style_guidance_scale is not None and style.config.style_guidance_scale>0 for style in styles)
        self.receipt=dict(format='moss-style-transfer-v1',combine_mode=combine_mode,cache_policy='bypass_active_positive_calls',capture_evaluations=0,target_evaluations=0,offset_units='both_current_grid_spatial_axes',release='attention_mass_and_image_adain',guidance='ordered_prefix_marginals',independent_guidance=self.independent,snr_reference='unstyled_request_opt_in' if self.independent else 'styled_positive',steps=[])

    def active(self,index,total):return tuple(style for style in self.styles if style.config.is_step_active(index,total) and (style.config.ref_k_strength or style.config.adain_strength) and release_factor(style.config,index,total)>0)

    def groups(self,index,total):
        active=self.active(index,total);groups=[]
        for position,style in enumerate(active):
            gain=style.config.style_guidance_scale or None
            if groups and groups[-1][1]==gain:groups[-1]=(position+1,gain)
            else:groups.append((position+1,gain))
        return groups

    def state(self,index,total):
        return [dict(index=style.index,fade=release_factor(style.config,index,total),window=style.config.is_step_active(index,total),rope_offset=style.config.rope_offset,gain=style.config.style_guidance_scale) for style in self.styles]

    @torch.no_grad()
    def predict(self,forward,reference,*,index,total,sigma,role,stage,prefixes=None):
        active=self.active(index,total)
        if not active:return forward(),0
        if not math.isfinite(float(sigma)) or not 0<=float(sigma)<=1:raise ValueError('MOSS style needs a native sigma in [0,1]')
        from .inference_cache import _ACTIVE as cache
        cuts=[len(active)] if prefixes is None else list(prefixes)
        if not cuts or any(type(cut) is not int or not 1<=cut<=len(active) for cut in cuts) or cuts!=sorted(set(cuts)):
            raise ValueError('MOSS style prefixes must be increasing active-reference counts')
        stores=[];batch=len(active[0].reference.clean);progress=index/max(total-1,1)
        try:
            for style in active:
                self.cancel();config=replace(style.config);config._moss_style_fade=release_factor(style.config,index,total)
                contexts=[Frame('capture',[(dict(),config)],progress) for _ in range(batch)]
                stores.append((contexts,config))
                noisy=(1-sigma)*style.reference.clean+sigma*style.reference.noise
                token=cache.set(None)
                try:
                    with scope(self.model,contexts):reference(noisy)
                finally:cache.reset(token)
                self.receipt['capture_evaluations']+=1
            outputs=[]
            for cut in cuts:
                self.cancel();contexts=[]
                for sample in range(batch):
                    ctx=Frame('inject',[(frames[sample].refs[0][0],cfg) for frames,cfg in stores[:cut]],progress)
                    ctx.combine_mode=self.combine_mode;contexts.append(ctx)
                token=cache.set(None)
                try:
                    with scope(self.model,contexts):outputs.append(forward())
                finally:cache.reset(token)
                self.receipt['target_evaluations']+=1
            self.cancel()
            self.receipt['steps'].append(dict(index=index,stage=stage,role=role,sigma=float(sigma),active=[style.index for style in active],
                captures=len(active),prefixes=[[style.index for style in active[:cut]] for cut in cuts],effective=self.state(index,total),
                blocks=[dict(style=style.index,samples=[[list(key) for key in frame.refs[0][0]] for frame in frames]) for style,(frames,_) in zip(active,stores)]))
            return outputs[0] if prefixes is None else outputs,len(active)
        finally:
            for frames,_ in stores:
                for frame in frames:frame.refs[0][0].clear()

    def close(self):self.styles=()
