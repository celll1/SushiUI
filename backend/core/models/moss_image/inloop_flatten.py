"""Late clean-prediction round trips through the active image codec."""
import math
import numpy as np
import torch
from api.param_defaults import GENERATION_DEFAULTS as D


def settings(values):
    enabled=values.get('flatten_in_loop',D['flatten_in_loop'])
    tail=values.get('flatten_in_loop_last_steps',D['flatten_in_loop_last_steps'])
    area=values.get('flatten_in_loop_min_region',D['flatten_in_loop_min_region'])
    if type(enabled) is not bool:raise ValueError('MOSS flatten_in_loop must be boolean')
    if type(tail) is not int or not 1<=tail<=16:raise ValueError('MOSS flatten_in_loop_last_steps must be an integer in [1,16]')
    if type(area) not in (int,float) or not math.isfinite(area) or not .005<=area<=.5:
        raise ValueError('MOSS flatten_in_loop_min_region must be finite in [0.005,0.5]')
    return dict(enabled=enabled,last_steps=tail,min_region=area)


def describe(options):
    return dict(options,applied=False,decodes=0,encodes=0,history_resets=0,steps=[],
        coordinate='native_flow_clean_contribution',order='after_guides_before_source_pins')


class InLoopFlatten:
    def __init__(self,vae,device,cancel,warn,record):
        self.vae=vae;self.device=device;self.cancel=cancel;self.warn=warn;self.record=record

    def active(self,index,total):
        return index>=max(0,total-self.record['last_steps'])

    def correct(self,clean,index,total):
        from core.inference.inloop_flatten import hard_flatten
        from .conditioning import decode_latents,encode_images
        row=dict(index=index,total=total,forced_exact=True,items=[])
        self.record['steps'].append(row)
        corrected=clean
        def attempt(operation,item,stage):
            try:value=operation()
            except Exception as exc:
                self.cancel()
                item.update(reason=stage+'_failed',error=f'{type(exc).__name__}: {str(exc)[:200]}')
                self.warn('MOSS in-loop flatten '+item['error'],'moss_flatten_step_skipped')
                return None
            self.cancel()
            return value
        def decode(value):
            pixels=decode_latents(self.vae,value).float()
            if pixels.ndim!=4 or pixels.shape[0]!=1 or pixels.shape[1]!=3 or not torch.isfinite(pixels).all():
                raise ValueError('MOSS in-loop flatten decode must produce finite single-image RGB')
            return (pixels/2+.5).clamp(0,1)[0].permute(1,2,0).cpu().numpy()
        def encode(pixels):
            value=torch.from_numpy(np.ascontiguousarray(pixels)).permute(2,0,1)[None].to(self.device)*2-1
            result=encode_images(self.vae,value,sample=False).float()
            if result.shape!=clean[:1].shape or not torch.isfinite(result).all():
                raise ValueError('MOSS in-loop flatten encode must match finite packed source geometry')
            return result
        def flatten(pixels):
            result,applied=hard_flatten(pixels,min_region_frac=self.record['min_region'])
            if np.asarray(result).shape!=pixels.shape or not np.isfinite(result).all():
                raise ValueError('MOSS in-loop flatten returned invalid pixels')
            return result,applied
        self.cancel()
        try:
            transfer=attempt(lambda:self.vae.to(self.device),row,'transfer')
            if transfer is None:return corrected,row
            for index_in_batch,source in enumerate(clean.split(1)):
                self.cancel()
                item=dict(batch_index=index_in_batch,applied=False,decoded=False,encoded=False,reason='pending')
                row['items'].append(item)
                pixels=attempt(lambda:decode(source),item,'decode')
                if pixels is None:continue
                item['decoded']=True
                self.record['decodes']+=1
                result=attempt(lambda:flatten(pixels),item,'detect')
                if result is None:continue
                pixels,applied=result
                if not applied:item['reason']='no_confident_region';continue
                value=attempt(lambda:encode(pixels),item,'encode')
                if value is None:continue
                item['encoded']=True
                self.record['encodes']+=1
                if corrected is clean:corrected=clean.clone()
                corrected[index_in_batch:index_in_batch+1]=value
                item.update(applied=True,reason='applied');self.record['applied']=True
            return corrected,row
        finally:self.vae.to('cpu')
