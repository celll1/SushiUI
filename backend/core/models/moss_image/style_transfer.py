"""Request-scoped joint image K/V capture with per-grid replay identities."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import math
import torch
from torch.nn import functional as F
from core.inference.reference_style import StyleContext,inject_kv_multi,inject_kv,cross_batch_adain_qk

_ACTIVE=ContextVar('moss_style_transfer',default=None)


def offset_images(value,count,offset,bands):
    from .vendor.pipeline_moss_image import _rotate
    if bands is None or value.shape[-1]!=8*bands.numel():raise ValueError('MOSS style offset requires native rotary bands')
    axes=bands.new_tensor([0.,0.,float(offset),float(offset)])[:,None]*bands
    delta=torch.cat((axes.sin(),axes.cos()),0).flatten()[None,None].to(value)
    positive=torch.cat((_rotate(value[:1,:count],delta),value[:1,count:]),1)
    return positive if len(value)==1 else torch.cat((positive,value[1:]),0)


def faded_kv(k,v,q,count,blocks,fades,combine_mode):
    if all(fade==1 for fade in fades):
        nk,nv,nq=inject_kv_multi(k,v,q,0,count,blocks,combine_mode)
        return nk,nv,nq,[1.]*(len(blocks) if combine_mode=='stack' else 1)
    total=sum(fades)
    average=lambda slot:sum(weight*ref[slot] for weight,ref in zip(fades,blocks))/total
    if combine_mode=='common_concept':
        mass=sum(weight*weight for weight in fades)/total
        strength=sum(weight*ref[3] for weight,ref in zip(fades,blocks))/total
        adain=mass*sum(weight*ref[4] for weight,ref in zip(fades,blocks))/total
        remaining=1.;priorities=[]
        for weight in fades:
            priorities.append(remaining*weight);remaining*=1-weight
        freq=sum(weight*ref[5] for weight,ref in zip(priorities,blocks))/sum(priorities)
        nk,nv,nq=inject_kv(k,v,average(0),average(1),0,count,strength,freq,adain,q=q,ref_q=average(2))
        return nk,nv,nq,[mass]
    strength=max(weight*ref[4] for weight,ref in zip(fades,blocks))
    iq,ik=cross_batch_adain_qk(q[:,:count],k[:,:count],average(2),average(0),strength)
    nq=torch.cat((iq,q[:,count:]),1);nk=torch.cat((ik,k[:,count:]),1);nv=v
    for ref in blocks:
        nk=torch.cat((nk,ref[0]*ref[5].view(1,1,1,-1)*(ref[3]/max(1.,total))),1)
        nv=torch.cat((nv,ref[1]),1)
    return nk,nv,nq,fades


class Frame:
    def __init__(self,mode,refs,progress):
        self.mode,self.refs,self.progress=mode,refs,progress
        self.visits=defaultdict(int)

    def apply(self,index,prefix,q,k,v,mask,*,bands=None):
        refs=[(store,cfg) for store,cfg in self.refs if cfg.is_block_active(index) and getattr(cfg,'_moss_style_fade',1.)>0]
        if not refs:return q,k,v,mask
        count=q.shape[-2]-prefix
        if index is None or count<1 or q.shape[0] not in (1,2):raise ValueError('MOSS style joint geometry is invalid')
        identity=(index,count,prefix);visit=self.visits[identity];self.visits[identity]+=1
        key=(*identity,visit)
        query,key_tensor,value=(tensor.transpose(1,2) for tensor in (q,k,v))
        if self.mode=='capture':
            offset=refs[0][1].rope_offset
            if offset:
                query=offset_images(query,count,offset,bands);key_tensor=offset_images(key_tensor,count,offset,bands)
            refs[0][0][key]=tuple(tensor[:1,:count].detach().clone() for tensor in (query,key_tensor,value))
            return query.transpose(1,2),key_tensor.transpose(1,2),v,mask
        selected=[]
        for store,cfg in refs:
            if key not in store:raise ValueError('MOSS style capture/replay geometry or visit changed')
            selected.append(({index:store[key]},cfg))
        ctx=StyleContext('inject',selected[0][1],refs=selected,progress=self.progress)
        blocks=ctx.collect_block_refs(index,value[:1,:count],k.device,k.dtype)
        fades=[getattr(cfg,'_moss_style_fade',1.) for _,cfg in refs]
        new_k,new_v,new_q,masses=faded_kv(key_tensor[:1],value[:1],query[:1],count,blocks,fades,self.combine_mode)
        added=new_k.shape[1]-key_tensor.shape[1]
        if q.shape[0]==2:
            new_q=torch.cat((new_q,query[1:]),0)
            new_k=torch.cat((new_k,F.pad(key_tensor[1:],(0,0,0,0,0,added))),0)
            new_v=torch.cat((new_v,F.pad(value[1:],(0,0,0,0,0,added))),0)
        if added:
            if mask is None:mask=torch.ones(q.shape[0],1,1,q.shape[-2],device=q.device,dtype=torch.bool)
            if mask.dtype!=torch.bool or mask.shape[-1]!=q.shape[-2]:raise ValueError('MOSS style requires a native boolean key mask')
            extension=torch.ones(*mask.shape[:-1],added,device=mask.device,dtype=torch.bool)
            if q.shape[0]==2:extension[1:]=False
            mask=torch.cat((mask,extension),-1)
            if any(mass!=1 for mass in masses):
                mask=torch.zeros_like(mask,dtype=torch.float32).masked_fill(~mask,float('-inf'))
                bias=torch.cat([mask.new_full((count,),math.log(mass)) for mass in masses])
                mask[0,...,-added:]=bias
        return new_q.transpose(1,2),new_k.transpose(1,2),new_v.transpose(1,2),mask


class JointStyle:
    def __init__(self,model,frame,prefix,nag):self.model,self.frame,self.prefix,self.nag=model,frame,prefix,nag
    def mask(self,value):return None if self.nag is None else self.nag.mask(value)
    def guide(self,value):return value if self.nag is None else self.nag.guide(value)
    def rope(self,model,height,width,device,dtype):
        return model.rope(height,width,self.prefix,device).to(dtype) if self.nag is None else self.nag.rope(model,height,width,device,dtype)
    def at_prefix(self,prefix):
        return JointStyle(self.model,self.frame,prefix,None if self.nag is None else self.nag.at_prefix(prefix))
    def style(self,index,q,k,v,mask):return self.frame.apply(index,self.prefix,q,k,v,mask,bands=self.model.rope.bands)


@contextmanager
def scope(model,frames):
    if torch.is_grad_enabled() or model.training:raise ValueError('MOSS Style Transfer requires inference mode')
    token=_ACTIVE.set((model,frames))
    try:yield
    finally:_ACTIVE.reset(token)


def attach(model,sample,nag,prefix):
    active=_ACTIVE.get()
    if active is None or active[0] is not model:return nag
    if sample>=len(active[1]):raise ValueError('MOSS style sample index exceeds prepared batch')
    return JointStyle(model,active[1][sample],prefix,nag)
