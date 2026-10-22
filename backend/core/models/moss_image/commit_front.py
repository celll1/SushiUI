"""Distance-graded low-frequency commitment on native flow clean estimates."""
import math
import numpy as np
import torch
from api.param_defaults import OUTPAINT_DEFAULTS as D

KEYS=tuple('outpaint_commit_'+name for name in ('strength','near','far','distance'))


def settings(values):
    options={key:values.get(key,D[key]) for key in KEYS}
    for key in KEYS:
        value=options[key];low=1 if key==KEYS[-1] else 0
        if type(value) not in (int,float) or not math.isfinite(value) or value<low or key!=KEYS[-1] and value>1:
            raise ValueError(f'MOSS {key} must be finite in [{low},{"inf" if key==KEYS[-1] else 1}]')
    return options


def describe(options):
    return dict(options=options,requested=options[KEYS[0]]>0,applied=False,items=[],stages=[],anchor_updates=[],
        coordinate_system='active_normalized_packed_latents',blur_sigma_cells=2,ramp=.08,ema=.5,
        reason='disabled' if options[KEYS[0]]==0 else 'passthrough')


class CommitFront:
    def __init__(self,options,source,mask,record,*,cancel=lambda:None):
        if source.ndim!=4 or mask.shape!=(source.shape[0],1,*source.shape[-2:]) or mask.device!=source.device:
            raise ValueError('MOSS commit-front requires matching source/mask geometry and device')
        if not torch.isfinite(source).all() or not torch.isfinite(mask).all() or torch.any((mask<0)|(mask>1)):
            raise ValueError('MOSS commit-front requires finite source and mask in [0,1]')
        self.options=options;self.shape=tuple(source.shape);self.record=record;self.cancel=cancel
        self.anchor=None;self.maximum=-1;self.front=None;self.mask=None
        if options[KEYS[0]]==0:return
        from scipy.ndimage import distance_transform_edt
        maps=[];active=[];record['items']=[]
        for index in range(len(source)):
            cancel();gen=mask[index,0].detach().float().cpu().numpy()>.5
            prepared=bool(np.any(gen) and np.any(~gen));active.append(prepared)
            distance=distance_transform_edt(gen) if prepared else np.zeros_like(gen,dtype='float64')
            maximum=max(min(float(distance.max()),options[KEYS[-1]]),1e-6)
            maps.append(options[KEYS[1]]+(options[KEYS[2]]-options[KEYS[1]])*np.clip(distance/maximum,0,1))
            record['items'].append(dict(batch_index=index,prepared=prepared,applied=False,distance_extent_cells=maximum if prepared else 0))
        if any(active):
            self.front=torch.from_numpy(np.stack(maps)[:,None]).to(device=source.device,dtype=torch.float32)
            self.mask=mask.detach().float().clone()*torch.tensor(active,device=source.device).view(-1,1,1,1)
        record['reason']='prepared' if self.front is not None else 'no_boundary';cancel()

    def velocity(self,value,prediction,sigma,*,index,stage,progress):
        if self.front is None or float(sigma)<=0:return prediction
        if tuple(value.shape)!=self.shape:raise ValueError('MOSS commit-front trajectory geometry changed')
        from core.inference.custom_sampling import _outpaint_gaussian_lowpass
        self.cancel();clean=value.float()-sigma*prediction.float()
        if progress>=.1 and index>self.maximum:
            self.anchor=clean.detach().clone() if self.anchor is None else .5*self.anchor+.5*clean.detach()
            self.maximum=index
            self.record['anchor_updates'].append(dict(index=index,stage=stage,progress=float(progress)))
        if self.anchor is None:return prediction
        z=((progress-self.front+.04)/.08).clamp(0,1)
        gate=self.mask*z*z*(3-2*z)
        if not torch.any(gate):return prediction
        delta=_outpaint_gaussian_lowpass(self.anchor,kappa=2.)-_outpaint_gaussian_lowpass(clean,kappa=2.)
        corrected=clean+self.options[KEYS[0]]*gate*delta
        if not torch.isfinite(corrected).all():raise ValueError('MOSS commit-front produced nonfinite clean latents')
        changed=[i for i in range(len(clean)) if not torch.equal(corrected[i],clean[i])]
        if not changed:return prediction
        for item in changed:self.record['items'][item]['applied']=True
        self.record.update(applied=True,reason='applied')
        self.record['stages'].append(dict(index=index,stage=stage,sigma=float(sigma),progress=float(progress),items=changed))
        self.cancel()
        return prediction+(clean-corrected)/sigma
