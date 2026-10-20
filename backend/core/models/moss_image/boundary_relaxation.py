"""Keep-side BDR on native flow stages; reuse the immutable source and init noise."""
import math
import torch
from api.param_defaults import GENERATION_DEFAULTS as D

KEYS=tuple('boundary_relax_'+name for name in ('strength','width','noise','full_until','end','paste'))


def settings(values):
    result={key:values.get(key,D[key]) for key in KEYS}
    for key,(lo,hi) in zip(KEYS[:-1],((0,.5),(1,None),(0,1),(0,1),(0,1))):
        value=result[key]
        if type(value) not in (int,float) or not math.isfinite(value) or value<lo or hi is not None and value>hi:
            raise ValueError(f'MOSS {key} must be finite in [{lo},{hi}]')
    if result[KEYS[-1]] not in ('feather','exact'):raise ValueError('MOSS boundary_relax_paste must be feather or exact')
    if result[KEYS[3]]>result[KEYS[4]]:raise ValueError('MOSS boundary_relax_full_until must not exceed end')
    return result


def describe(options,masked):
    enabled=options[KEYS[0]]>0
    return dict(requested=enabled,applied=False,options=options,items=[],stages=[],
        coordinate_system='active_normalized_packed_latents',noise_ratio='flow_sigma/(1-flow_sigma)',
        reason='disabled' if not enabled else 'passthrough' if masked else 'no_mask')


def ratio(sigma):
    value=float(sigma)
    if not math.isfinite(value) or not 0<=value<=1:raise ValueError('MOSS BDR requires native sigma in [0,1]')
    return value/max(1-value,1e-8)


class BoundaryRelaxation:
    def __init__(self,options,source,mask,record,*,outpaint=False,paste=None,cancel=lambda:None):
        if source.ndim!=4 or mask.shape!=(source.shape[0],1,*source.shape[-2:]) or mask.device!=source.device:
            raise ValueError('MOSS BDR requires matching source and mask geometry/device')
        if not torch.isfinite(source).all() or not torch.isfinite(mask).all() or torch.any((mask<0)|(mask>1)):
            raise ValueError('MOSS BDR requires finite source and mask in [0,1]')
        self.options=options;self.source=source.float().clone();self.mask=mask.float().clone();self.record=record
        self.outpaint=outpaint;self.paste=options[KEYS[-1]] if paste is None else paste
        if self.paste not in ('feather','exact'):raise ValueError('Invalid effective MOSS BDR paste')
        self.strip_floor=outpaint and self.paste=='feather';self.cancel=cancel;self.states=[];self.shape=tuple(source.shape)
        record.update(mode='outpaint_clean_projection' if outpaint else 'inpaint_noised_pin',effective_paste=self.paste,
            noise_applies=outpaint,paste_applied=False,paste_overridden=self.paste!=options[KEYS[-1]])

    def prepare(self,scheduler,noise,mask):
        from core.inference.custom_sampling import _bdr_precompute
        if tuple(noise.shape)!=self.shape or tuple(mask.shape) not in (tuple(self.mask.shape),self.shape):raise ValueError('MOSS BDR trajectory geometry changed')
        self.noise=noise;self.effective=mask
        count=len(scheduler.timesteps)
        indices=[min(max(round(self.options[key]*count),0),count-1) for key in KEYS[3:5]]
        endpoints=tuple(ratio(scheduler.sigmas[index]) for index in indices)
        self.states=[];self.record['items']=[]
        for index in range(noise.shape[0]):
            self.cancel()
            state=None if min(noise.shape[-2:])<2 else _bdr_precompute(self.mask[index:index+1],self.source[index:index+1],scheduler,count,
                width=self.options[KEYS[1]],full_until=self.options[KEYS[3]],end=self.options[KEYS[4]],sigma_endpoints=endpoints)
            self.states.append(state)
            self.record['items'].append(dict(batch_index=index,prepared=state is not None,applied=False,
                active_cells=0 if state is None else int(torch.count_nonzero(state['b']))))
        self.record['reason']='prepared' if any(s is not None for s in self.states) else 'no_crossing_structure'
        self.cancel()

    def omega(self,state,sigma):
        from core.inference.custom_sampling import _bdr_omega
        return _bdr_omega(ratio(sigma),state['sigma_F'],state['sigma_E'])

    def velocity(self,value,prediction,sigma,*,index,stage,visit_count=1):
        if not self.outpaint or float(sigma)<=0:return prediction
        from core.inference.custom_sampling import _bdr_apply
        clean=value.float()-sigma*prediction.float();corrected=clean.clone();applied=[]
        for item,state in enumerate(self.states):
            if state is None:continue
            omega=self.omega(state,sigma)
            corrected[item:item+1]=_bdr_apply(clean[item:item+1],self.effective[item:item+1],self.source[item:item+1],state,
                self.noise[item:item+1],self.options[KEYS[0]],self.options[KEYS[2]],ratio(sigma),omega,visit_count,self.strip_floor)
            if not torch.equal(clean[item],corrected[item]):applied.append(item)
        if not torch.isfinite(corrected).all():raise ValueError('MOSS BDR produced nonfinite clean latents')
        self.record_stage(applied,index,stage,sigma)
        return prediction if not applied else prediction+(clean-corrected)/sigma

    def pin_mask(self,mask,sigma,*,index,stage):
        result=mask.clone();applied=[]
        for item,state in enumerate(self.states):
            if state is None:continue
            omega=self.omega(state,sigma)
            if self.outpaint:
                freedom=(state['b']>0).to(mask)*((state['strip']>0).to(mask) if self.strip_floor and omega==0 else float(omega>0))
            else:freedom=min(self.options[KEYS[0]]*omega,1.)*state['b']
            result[item:item+1]=mask[item:item+1]+(1-mask[item:item+1])*freedom
            if not torch.equal(result[item],mask[item]):applied.append(item)
        if not torch.isfinite(result).all() or torch.any((result<0)|(result>1)):raise ValueError('MOSS BDR produced invalid or nonfinite pin mask')
        self.record_stage(applied,index,stage,sigma)
        return result

    def record_stage(self,items,index,stage,sigma):
        if not items:return
        for item in items:self.record['items'][item]['applied']=True
        self.record.update(applied=True,reason='applied')
        self.record['stages'].append(dict(index=index,stage=stage,sigma=float(sigma),items=items))

    def pixel_mask(self,original,index):
        if not self.strip_floor or not self.states or self.states[index] is None or not self.record['items'][index]['applied']:return original
        from PIL import Image
        import numpy as np
        strip=self.states[index]['strip'].detach().float().cpu()
        if not torch.any(strip):return original
        strip=torch.nn.functional.interpolate(strip,size=(original.height,original.width),mode='nearest')[0,0].numpy()
        base=np.asarray(original,dtype=np.float32)/255
        self.record['paste_applied']=True
        self.record['items'][index]['paste_applied']=True
        return Image.fromarray(np.round(255*(base+(1-base)*strip)).clip(0,255).astype('uint8'))
