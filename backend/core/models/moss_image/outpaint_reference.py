"""Known-image attention references with scoped captures and host K/V storage."""
from contextlib import contextmanager
from contextvars import ContextVar
from collections import defaultdict
import math
import torch
from torch.nn import functional as F
from api.param_defaults import OUTPAINT_DEFAULTS as D

_ACTIVE=ContextVar('moss_outpaint_reference',default=None)
_BIAS_ELEMENTS=262144


def settings(values):
    value=values.get('outpaint_reference_strength',D['outpaint_reference_strength'])
    if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError('MOSS outpaint_reference_strength must be finite in [0,1]')
    return dict(outpaint_reference_strength=value)


def describe(options):
    return dict(options=options,requested=options['outpaint_reference_strength']>0,applied=False,
        reason='disabled' if options['outpaint_reference_strength']==0 else 'passthrough',items=[],stages=[],
        capture_evaluations=0,target_evaluations=0,attention_calls=0,peak_captured_host_bytes=0,
        window=[.2,.85],block_fraction=[.5,1.],storage='cpu_selected_post_rope_kv',
        known_tokens='mask_exact_zero',query_gate='positive_generated_images',strength_mode='reference_key_scale')


def attend(q,k,v,groups,mask=None,*,backend=None,mode=None,query_chunk_tokens=None):
    from .attention import full_kv_attention,validate_query_chunk
    chunk_limit=validate_query_chunk(query_chunk_tokens)
    active=[]
    for rk,rv,weights,valid in groups:
        if weights.shape!=(q.shape[0],q.shape[-2]) or valid.shape!=(q.shape[0],rk.shape[-2]) or rk.shape!=rv.shape or rk.shape[:2]!=k.shape[:2]:
            raise ValueError('MOSS reference attention geometry changed')
        if not torch.isfinite(weights).all() or torch.any(weights<0):raise ValueError('MOSS reference query gates must be finite and nonnegative')
        if rk.shape[-2] and torch.any((weights>0).any(-1).detach().cpu() & valid.any(-1).cpu()):active.append((rk.to(k),rv.to(v),weights,valid.to(q.device)))
    if not active:return full_kv_attention(q,k,v,attn_mask=mask,backend=backend,mode=mode,query_chunk_tokens=chunk_limit)
    keys=torch.cat([k,*[row[0] for row in active]],-2);values=torch.cat([v,*[row[1] for row in active]],-2)
    chunk=max(1,_BIAS_ELEMENTS//(q.shape[0]*keys.shape[-2]))
    if chunk_limit:chunk=min(chunk,chunk_limit)
    outputs=[]
    for start in range(0,q.shape[-2],chunk):
        end=min(start+chunk,q.shape[-2]);original=mask
        if original is not None and original.shape[-2]!=1:original=original[...,start:end,:]
        base=torch.zeros(q.shape[0],1,end-start,k.shape[-2],device=q.device,dtype=torch.float32)
        if original is not None:base=base.masked_fill(~original,float('-inf')) if original.dtype==torch.bool else base+original.float()
        biases=[base]
        for rk,rv,weights,valid in active:
            gate=weights[:,None,start:end,None].float()
            bias=torch.where(gate>0,gate.clamp_min(1e-38).log(),torch.full_like(gate,float('-inf')))
            biases.append(bias.expand(-1,-1,-1,rk.shape[-2]).masked_fill(~valid[:,None,None,:],float('-inf')))
        outputs.append(full_kv_attention(q[...,start:end,:],keys,values,attn_mask=torch.cat(biases,-1),backend=backend,mode=mode,query_chunk_tokens=0))
    return torch.cat(outputs,-2)


class Package:
    def __init__(self,k,v,positions,mask,batch,grid,strength,notify):
        self.k,self.v,self.positions=k*strength,v,positions
        self.notify=notify;self.notified=False
        self.height,self.width,_,self.origin=grid
        self.weights=mask.flatten(1).new_zeros(batch,self.height*self.width);self.weights[:1]=mask.flatten(1)
    def signal(self,weights,valid):
        if not self.notified and torch.any((weights>0).any(-1).detach().cpu() & valid.any(-1).cpu()):
            self.notified=True;self.notify()
    def dense(self):
        valid=torch.zeros(len(self.weights),self.k.shape[-2],dtype=torch.bool);valid[:1]=True
        self.signal(self.weights,valid)
        return self.k.expand(len(valid),-1,-1,-1),self.v.expand(len(valid),-1,-1,-1),self.weights,valid
    def phases(self,factor):
        from core.block_ops.modules import pack
        batch=len(self.weights);phases=factor*factor
        y,x=self.positions//self.width,self.positions%self.width
        ids=((y+self.origin[0])%factor)*factor+(x+self.origin[1])%factor
        selected=[torch.nonzero(ids==phase).flatten() for phase in range(phases)]
        maximum=max(len(index) for index in selected)
        k=self.k.new_zeros(batch*phases,self.k.shape[1],maximum,self.k.shape[-1]);v=torch.zeros_like(k)
        valid=torch.zeros(batch*phases,maximum,dtype=torch.bool)
        for phase,index in enumerate(selected):
            count=len(index)
            if count:k[phase,:,:count]=self.k[0].index_select(1,index);v[phase,:,:count]=self.v[0].index_select(1,index);valid[phase,:count]=True
        gate,_,_=pack(self.weights[:,:,None],self.height,self.width,factor,self.origin)
        gate=gate.transpose(1,2).reshape(batch*phases,-1)
        self.signal(gate,valid)
        return k,v,gate,valid


class Frame:
    def __init__(self,owner,mode,stores,*,index,stage,role,sigma,full_index=None):
        self.owner,self.mode,self.stores=owner,mode,stores
        self.index,self.stage,self.role,self.sigma=index,stage,role,float(sigma)
        self.full_index=index if full_index is None else full_index
        self.visits=defaultdict(int)
    def reference(self,sample,mask,block,q,k,v,grid):
        if not self.owner.prepared[sample] or block is None or not self.owner.first_block<=block<self.owner.depth:return None
        h,w,prefix,origin=grid
        if q.shape[-2]!=h*w+prefix:raise ValueError('MOSS reference requires an explicit joint grid')
        identity=(block,h,w,prefix,tuple(origin));visit=self.visits[(sample,identity)];self.visits[(sample,identity)]+=1
        key=(*identity,visit);spatial=F.interpolate(mask,size=(h,w),mode='nearest')
        if self.mode=='capture':
            positions=torch.nonzero(spatial[0,0].flatten().detach().cpu()==0).flatten()
            if len(positions):
                take=positions.to(k.device)
                self.stores[sample][key]=(k[:1,:,:h*w].index_select(-2,take).detach().to('cpu',copy=True),
                    v[:1,:,:h*w].index_select(-2,take).detach().to('cpu',copy=True),positions)
            else:self.stores[sample][key]=None
            return None
        if key not in self.stores[sample]:raise ValueError('MOSS reference capture/replay grid or block visits changed')
        entry=self.stores[sample][key]
        if entry is None or not torch.any(spatial):return None
        rk,rv,positions=entry
        def applied():
            record=self.owner.record;record.update(applied=True,reason='applied');record['items'][sample]['applied']=True;record['attention_calls']+=1
            record['stages'].append(dict(index=self.index,full_index=self.full_index,stage=self.stage,role=self.role,sigma=self.sigma,
                image_index=sample,block=block,grid=[h,w],origin=list(origin),known_tokens=len(positions)))
        return Package(rk,rv,positions,spatial,q.shape[0],grid,self.owner.options['outpaint_reference_strength'],applied)



class JointReference:
    def __init__(self,frame,sample,mask,base,prefix):self.frame,self.sample,self.spatial,self.base,self.prefix=frame,sample,mask,base,prefix
    def __getattr__(self,name):
        if name in ('style','nag','lengths','regional_kv','image_weights','apply') and self.base is not None:return getattr(self.base,name)
        raise AttributeError(name)
    def mask(self,value):return None if self.base is None else self.base.mask(value)
    def guide(self,value):return value if self.base is None else self.base.guide(value)
    def rope(self,model,height,width,device,dtype):
        return model.rope(height,width,self.prefix,device).to(dtype) if self.base is None else self.base.rope(model,height,width,device,dtype)
    def at_prefix(self,prefix):return JointReference(self.frame,self.sample,self.spatial,None if self.base is None else self.base.at_prefix(prefix),prefix)
    def reference(self,block,q,k,v,grid):return self.frame.reference(self.sample,self.spatial,block,q,k,v,grid)


@contextmanager
def scope(frame):
    token=_ACTIVE.set(frame)
    try:yield
    finally:_ACTIVE.reset(token)


def attach(model,sample,base,prefix,height,width,partition):
    frame=_ACTIVE.get()
    if frame is None or frame.owner.model is not model:return base
    mask=frame.owner.mask[sample:sample+1]
    if partition is not None:
        mask=F.interpolate(mask,size=(partition.full_height,partition.full_width),mode='nearest')
        box=partition.box;mask=mask[...,box.top:box.bottom,box.left:box.right]
    mask=F.interpolate(mask,size=(height,width),mode='nearest')
    return JointReference(frame,sample,mask,base,prefix)


class OutpaintReference:
    def __init__(self,options,model,source,mask,record,*,cancel=lambda:None):
        if source.ndim!=4 or mask.shape!=(source.shape[0],1,*source.shape[-2:]) or source.device!=mask.device:
            raise ValueError('MOSS B3 requires matching source/mask geometry and device')
        if not torch.isfinite(source).all() or not torch.isfinite(mask).all() or torch.any((mask<0)|(mask>1)):
            raise ValueError('MOSS B3 requires finite source and mask in [0,1]')
        self.options,self.model,self.record,self.cancel=options,model,record,cancel
        self.source=source.detach().float().clone();self.mask=mask.detach().float().clone();self.shape=tuple(source.shape)
        self.depth=len(model.layers);self.first_block=self.depth//2
        self.prepared=[bool(torch.any(row==0) and torch.any(row>0)) for row in mask]
        self.enabled=options['outpaint_reference_strength']>0 and any(self.prepared)
        record['items']=[dict(batch_index=i,prepared=ready,applied=False) for i,ready in enumerate(self.prepared)]
        record['reason']='disabled' if options['outpaint_reference_strength']==0 else 'prepared' if self.enabled else 'no_boundary'
    def prepare(self,noise):
        if tuple(noise.shape)!=self.shape:raise ValueError('MOSS B3 init-noise geometry changed')
        self.noise=noise
    def active(self,index,total,skips=()):return self.enabled and .2<=index/max(total-1,1)<=.85 and any(block not in skips for block in range(self.first_block,self.depth))
    def predict(self,forward,reference,value,sigma,*,index,total,stage,role,full_index=None,full_total=None):
        clock=index if full_index is None else full_index
        if not self.active(clock,total if full_total is None else full_total):return forward()
        if self.model.training or torch.is_grad_enabled():raise ValueError('MOSS B3 requires inference mode')
        from .style_transfer import _ACTIVE as style
        from .regional_attention import _ACTIVE as regional
        from .inference_cache import _ACTIVE as cache
        stores=[{} for _ in range(len(value))]
        self.cancel();composite=(1-self.mask)*((1-sigma)*self.source+sigma*self.noise)+self.mask*value.detach()
        capture=Frame(self,'capture',stores,index=index,stage=stage,role=role,sigma=sigma,full_index=clock)
        try:
            st,rt,ct=style.set(None),regional.set(None),cache.set(None)
            try:
                with scope(capture):reference(composite)
            finally:cache.reset(ct);regional.reset(rt);style.reset(st)
            self.record['capture_evaluations']+=1
            host_bytes=sum(tensor.numel()*tensor.element_size() for store in stores for entry in store.values() if entry is not None for tensor in entry)
            self.record['peak_captured_host_bytes']=max(self.record['peak_captured_host_bytes'],host_bytes)
            self.cancel();inject=Frame(self,'inject',stores,index=index,stage=stage,role=role,sigma=sigma,full_index=clock)
            ct=cache.set(None)
            try:
                with scope(inject):output=forward()
            finally:cache.reset(ct)
            self.record['target_evaluations']+=1;self.cancel()
            return output
        finally:
            for store in stores:store.clear()
