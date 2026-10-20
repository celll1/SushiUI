"""Shared seam structure proximal in native packed flow coordinates."""
import math
import torch
from api.param_defaults import GENERATION_DEFAULTS as D

KEYS=tuple('seam_structure_'+name for name in ('strength','depth','end','saliency','max_area'))


def settings(values):
    result={key:values.get(key,D[key]) for key in KEYS}
    limits=((0,2),(1,None),(0,1),(0,None),(0,1))
    for key,(low,high) in zip(KEYS,limits):
        value=result[key]
        if type(value) not in (int,float) or not math.isfinite(value) or value<low or high is not None and value>high:
            raise ValueError(f'MOSS {key} must be finite in [{low},{high}]')
    return result


def describe(options,masked):
    enabled=options['seam_structure_strength']>0
    return dict(requested=enabled,applied=False,options=options,items=[],stages=[],
        coordinate_system='active_normalized_packed_latents',mask_basis='prepared_repaint_before_pin_relaxation',
        reason='disabled' if not enabled else 'passthrough' if masked else 'no_mask')


def weight(progress,end):
    if progress>=end:return 0.
    plateau=min(.45,end)
    if progress<=plateau:return 1.
    z=1-(progress-plateau)/(end-plateau)
    return z*z*(3-2*z)


class SeamStructure:
    def __init__(self,options,source,mask,record,*,cancel=lambda:None):
        from core.inference.custom_sampling import _ssc_precompute
        if source.ndim!=4 or mask.shape!=(source.shape[0],1,*source.shape[-2:]) or mask.device!=source.device:
            raise ValueError('MOSS seam source/mask must share [B,C|1,H,W] geometry and device')
        if not torch.isfinite(source).all() or not torch.isfinite(mask).all() or torch.any((mask<0)|(mask>1)):
            raise ValueError('MOSS seam source/mask must be finite with mask in [0,1]')
        self.options=options;self.record=record;self.states=[];self.shape=tuple(source.shape)
        for index in range(source.shape[0]):
            cancel()
            state=None if min(source.shape[-2:])<2 or options['seam_structure_max_area']==0 else _ssc_precompute(mask[index:index+1].float(),source[index:index+1].float(),
                depth=options['seam_structure_depth'],saliency=options['seam_structure_saliency'],max_area=options['seam_structure_max_area'])
            self.states.append(state)
            record['items'].append(dict(batch_index=index,prepared=state is not None,applied=False,
                area_capped=bool(state is not None and state['warn']),active_cells=0 if state is None else int(torch.count_nonzero(state['G']))))
        record['reason']='prepared' if any(state is not None for state in self.states) else 'no_crossing_structure'
        cancel()

    def velocity(self,value,prediction,sigma,*,index,stage,progress):
        from core.inference.custom_sampling import _ssc_apply
        gain=weight(progress,self.options['seam_structure_end'])
        if gain==0 or float(sigma)<=0 or not any(state is not None for state in self.states):return prediction
        if tuple(value.shape)!=self.shape:raise ValueError('MOSS seam trajectory geometry changed')
        clean=value.float()-sigma*prediction.float()
        corrected=clean.clone();applied=[]
        for item,state in enumerate(self.states):
            if state is None:continue
            corrected[item:item+1]=_ssc_apply(clean[item:item+1],state,self.options['seam_structure_strength'],gain)
            changed=not torch.equal(corrected[item],clean[item])
            self.record['items'][item]['applied']|=changed
            if changed:applied.append(item)
        if not torch.isfinite(corrected).all():raise ValueError('MOSS seam correction produced nonfinite clean latents')
        if not applied:return prediction
        self.record.update(applied=True,reason='applied')
        self.record['stages'].append(dict(index=index,stage=stage,sigma=float(sigma),progress=float(progress),weight=gain,items=applied))
        return prediction+(clean-corrected)/sigma
