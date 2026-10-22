"""Shared outpaint pixel reconciliation and codec-bound residual restoration."""
import math
import numpy as np
import torch
from PIL import Image
from api.param_defaults import OUTPAINT_DEFAULTS as D

KEYS=('outpaint_seam_fix','outpaint_seam_membrane','outpaint_seam_membrane_band','outpaint_seam_tone_strength',
      'outpaint_seam_tone_band','outpaint_seam_offset_prop','outpaint_paste_feather_px','outpaint_preserve_mode')


def settings(values):
    options={key:values.get(key,D[key]) for key in KEYS}
    for key in KEYS[:2]:
        if type(options[key]) is not bool:raise ValueError(f'MOSS {key} must be boolean')
    for key in (KEYS[2],KEYS[4],KEYS[6]):
        if type(options[key]) is not int or options[key]<0:raise ValueError(f'MOSS {key} must be a nonnegative integer')
    for key in (KEYS[3],KEYS[5]):
        if type(options[key]) not in (int,float) or not math.isfinite(options[key]) or not 0<=options[key]<=2:
            raise ValueError(f'MOSS {key} must be finite in [0,2]')
    if options[KEYS[7]] not in ('exact','vae_reconstruct','vae_reconstruct_hf'):raise ValueError('MOSS outpaint_preserve_mode is invalid')
    return options


def describe(options):
    return dict(options=options,applied=False,items=[],
        hf=dict(requested=options[KEYS[7]]=='vae_reconstruct_hf',applied=False,reference_decodes=0,reason='not_requested'),
        effective_preserve_mode=options[KEYS[7]],reason='prepared')


def raw_canvas(image,canvas,mask,rect,mode):
    if mode!='exact':return image
    # Preserve legacy outward fill blending, retaining raw keep pixels for membrane measurements.
    result=Image.composite(image,canvas,mask)
    result.paste(image.crop(rect),rect[:2])
    return result


class HighFrequency:
    def __init__(self,pixels,reference,rect,flatten,dc_bias,record):
        from core.inference.custom_sampling import _outpaint_hf_restore_weight,_HF_RESTORE_TAPER_PX
        from .postprocessing import processed_rgb
        if reference.ndim!=4 or reference.shape[0]!=1 or reference.shape[1] not in (3,4) or reference.shape[-2:]!=pixels.shape[-2:] or not torch.isfinite(reference).all():
            raise ValueError('MOSS HF reference must be finite source-sized RGB')
        self.record=record;self.flatten=flatten;self.dc_bias=dc_bias
        source=(pixels.detach().float().cpu()+1)*.5
        ref=processed_rgb(reference.detach().float().cpu().clamp(-1,1),flatten,dc_bias)
        self.residual=source-ref
        mask=torch.ones(1,1,*source.shape[-2:]);x0,y0,x1,y1=rect;mask[...,y0:y1,x0:x1]=0
        self.weight=_outpaint_hf_restore_weight(mask,_HF_RESTORE_TAPER_PX)*(1-mask)
        record.update(reason='prepared',taper_pixels=_HF_RESTORE_TAPER_PX,reference_space='postprocessed_rgb',host_bytes=self.residual.numel()*4+self.weight.numel()*4)

    def to_uint8(self,decoded):
        from .postprocessing import processed_rgb
        if decoded.ndim!=4 or decoded.shape[1] not in (3,4) or decoded.shape[-2:]!=self.residual.shape[-2:] or not torch.isfinite(decoded).all():raise ValueError('MOSS HF output must be finite source-sized RGB')
        rgb=processed_rgb(decoded,self.flatten,self.dc_bias)
        delta=self.residual.to(rgb)*self.weight.to(rgb)
        restored=(rgb+delta).clamp(0,1)
        items=[dict(batch_index=i,applied=bool(torch.any(restored[i]!=rgb[i]))) for i in range(len(rgb))]
        active=any(item['applied'] for item in items)
        self.record.update(applied=active,items=items,reason='applied' if active else 'no_residual')
        if not torch.isfinite(restored).all():raise ValueError('MOSS HF restore produced nonfinite RGB')
        scaled=torch.cat((restored*255,(decoded[:,3:]+1)*127.5),1)
        return scaled.round().byte().permute(0,2,3,1).cpu().numpy()


def finish(images,placed,rect,canvas_size,options,record,*,mask_blur,boundary,bdr_masks,stride,passthrough,warn,cancel):
    from core.inference.outpaint_utils import reconcile_and_paste,build_paste_alpha,paste_preserved_region
    mode=record['effective_preserve_mode']
    if passthrough:
        mode='exact';record['effective_preserve_mode']=mode
        if record['hf']['requested']:record['hf']['reason']='passthrough'
    boundary['paste_strip_pixels']=0
    overridden=options[KEYS[6]]>0 or mode!='exact'
    if boundary.get('paste_applied') and overridden:
        boundary.update(paste_applied=False,paste_overridden_by='preserve_mode' if mode!='exact' else 'outpaint_paste_feather_px')
        for item in boundary.get('items',[]):item['paste_applied']=False
    if not passthrough and mode!='exact':warn('MOSS outpaint preserved pixels use a VAE reconstruction; they are not byte-identical to the input','outpaint_preserve_mode_nonexact')
    if not passthrough and mode=='exact' and options[KEYS[6]]>0:warn(f'MOSS outpaint paste blends the last {options[KEYS[6]]} keep-side pixels at generated-adjacent edges; the deep interior stays exact','outpaint_paste_feather_nonexact')
    results=[]
    for index,image in enumerate(images):
        cancel();alpha=None
        if passthrough:
            result=paste_preserved_region(image,placed,rect)
            active=False;policy='exact_passthrough'
        else:
            if not overridden and boundary.get('effective_paste')=='feather' and index<len(bdr_masks) and boundary.get('paste_applied'):
                raw=build_paste_alpha(rect,canvas_size,2.*stride,float(stride)).astype(np.float32)
                permission=np.asarray(bdr_masks[index].crop(rect),dtype=np.float32)/255
                alpha=np.round(255-(255-raw)*permission).clip(0,255).astype('uint8')
                boundary['paste_strip_pixels']=3*stride
            result=reconcile_and_paste(image,placed,rect,canvas_size,mask_blur=mask_blur,
                outpaint_seam_fix=options[KEYS[0]],paste_alpha=alpha,paste_feather_px=options[KEYS[6]],
                seam_membrane=options[KEYS[1]],seam_membrane_band=options[KEYS[2]],seam_tone_strength=options[KEYS[3]],
                seam_tone_band=options[KEYS[4]],seam_offset_prop=options[KEYS[5]],outpaint_preserve_mode=mode,warn_callback=warn)
            policy=mode if mode!='exact' else 'paste_feather' if options[KEYS[6]] else 'bdr_feather' if alpha is not None else 'exact'
            active=mode!='exact' or any(options[key] for key in KEYS[:2]+(KEYS[3],KEYS[5],KEYS[6])) or alpha is not None
        before=image if image.size==canvas_size else image.resize(canvas_size,Image.Resampling.LANCZOS)
        changed=int(np.count_nonzero(np.any(np.asarray(result.convert('RGB'))!=np.asarray(before.convert('RGB')),axis=-1)))
        record['items'].append(dict(batch_index=index,applied=active,paste_policy=policy,changed_pixels=changed,preserve_mode=mode,
            effective_paste_feather_px=options[KEYS[6]] if policy=='paste_feather' else 0))
        record['applied']|=active;results.append(result)
    record['reason']='passthrough' if passthrough else 'applied' if record['applied'] else 'strict_paste_only'
    cancel()
    return results
