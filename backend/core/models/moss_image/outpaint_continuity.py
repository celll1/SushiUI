"""Native-flow outpaint clean projection, boundary color and display-only preview."""
import math
import torch
from api.param_defaults import OUTPAINT_DEFAULTS as D

KEYS=('outpaint_boundary_color_strength','outpaint_preview_unpinned_x0')


def settings(values):
    options={key:values.get(key,D[key]) for key in KEYS}
    strength=options[KEYS[0]]
    if type(strength) not in (int,float) or not math.isfinite(strength) or not 0<=strength<=1:
        raise ValueError('MOSS outpaint_boundary_color_strength must be finite in [0,1]')
    if type(options[KEYS[1]]) is not bool:raise ValueError('MOSS outpaint_preview_unpinned_x0 must be boolean')
    return options


def describe(options):
    return dict(options=options,applied=False,items=[],stages=[],reason='passthrough',
        coordinate_system='active_normalized_packed_latents',collar_cells=6,blur_sigma_cells=3,
        full_schedule_start=.2,preview=dict(requested=options[KEYS[1]],applied=False,frames=0,space='model_clean_after_seam_before_keep_projection'))


class OutpaintContinuity:
    def __init__(self,options,source,mask,record,*,cancel=lambda:None):
        if source.ndim!=4 or mask.shape!=(source.shape[0],1,*source.shape[-2:]) or mask.device!=source.device:
            raise ValueError('MOSS outpaint continuity requires matching source/mask geometry and device')
        if not torch.isfinite(source).all() or not torch.isfinite(mask).all() or torch.any((mask<0)|(mask>1)):
            raise ValueError('MOSS outpaint continuity requires finite source and mask in [0,1]')
        from core.inference.custom_sampling import _outpaint_collar_weight,_outpaint_gaussian_lowpass
        self.options=options;self.source=source.float().clone();self.mask=mask.float().clone()
        self.shape=tuple(source.shape);self.record=record;self.cancel=cancel;self.preview=None;self.weights=[];self.targets=[]
        record['items']=[]
        for index in range(len(source)):
            cancel();m=self.mask[index:index+1]
            active=bool(torch.any(m>.5) and torch.any(m<=.5)) and options[KEYS[0]]>0
            weight=_outpaint_collar_weight(m) if active else None
            target=_outpaint_gaussian_lowpass(self.source[index:index+1]) if weight is not None else None
            self.weights.append(weight);self.targets.append(target)
            record['items'].append(dict(batch_index=index,applied=False,projection_applied=False,
                color_applied=False,collar_cells=0 if weight is None else int(torch.count_nonzero(weight))))
        record['reason']='prepared';cancel()

    def prepare(self,mask):
        if tuple(mask.shape) not in (tuple(self.mask.shape),self.shape) or not torch.isfinite(mask).all() or torch.any((mask<0)|(mask>1)):
            raise ValueError('MOSS outpaint continuity trajectory mask changed')
        self.effective=mask
        self.record['packed_channel_pin_mask']=mask.shape[1]!=1

    def capture(self,value,prediction,sigma):
        if self.options[KEYS[1]]:self.preview=(value.float()-sigma*prediction.float()).clone()

    def velocity(self,value,prediction,sigma,*,index,stage,progress,boundary=None):
        if float(sigma)<=0:return prediction
        from core.inference.custom_sampling import _outpaint_apply_boundary_color
        clean=value.float()-sigma*prediction.float();corrected=clean.clone();changed=[];colored=[]
        for item in range(len(clean)):
            self.cancel();row=self.record['items'][item]
            # Active BDR states already project their own soft known-side estimate.
            if boundary is None or boundary.states[item] is None:
                m=self.effective[item:item+1]
                corrected[item:item+1]=(1-m)*self.source[item:item+1]+m*clean[item:item+1]
                row['projection_applied']|=not torch.equal(corrected[item],clean[item])
            weight=self.weights[item]
            if weight is not None and progress>=.2:
                prior=corrected[item:item+1]
                updated=_outpaint_apply_boundary_color(prior,self.targets[item],weight,self.options[KEYS[0]])
                if not torch.equal(prior,updated):colored.append(item);row['color_applied']=True
                corrected[item:item+1]=updated
            if not torch.equal(corrected[item],clean[item]):changed.append(item);row['applied']=True
        if not torch.isfinite(corrected).all():raise ValueError('MOSS outpaint continuity produced nonfinite clean latents')
        if changed:
            self.record.update(applied=True,reason='applied')
            self.record['stages'].append(dict(index=index,stage=stage,sigma=float(sigma),progress=progress,items=changed,color_items=colored))
            return prediction+(clean-corrected)/sigma
        return prediction

    def displayed(self,clean):
        record=self.record['preview']
        if self.options[KEYS[1]] and self.preview is not None:
            record.update(applied=True,frames=record['frames']+1)
            return self.preview
        return clean
