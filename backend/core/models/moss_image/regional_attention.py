"""Read-only regional caption K/V with query-local spatial mass in joint attention."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch.nn import functional as F

_ACTIVE=ContextVar('moss_regional_attention',default=None)
# Bound additive-mask working storage even on full-canvas requests.
_BIAS_ELEMENTS=262144


def attend(q,k,v,extra,weights,mask=None,*,backend=None,mode=None,query_chunk_tokens=None):
    from .attention import full_kv_attention,validate_query_chunk
    query_chunk_tokens=validate_query_chunk(query_chunk_tokens)
    from core.attention import AttentionMode
    mode=mode or (AttentionMode.TRAINING if torch.is_grad_enabled() else AttentionMode.INFERENCE)
    rk,rv=extra
    rk,rv=rk.to(k),rv.to(v)
    if weights.shape!=(q.shape[0],q.shape[-2]) or rk.shape[:2]!=k.shape[:2] or rk.shape!=rv.shape:
        raise ValueError('MOSS regional K/V and query weights disagree')
    if not torch.isfinite(weights).all() or torch.any(weights<0):raise ValueError('MOSS regional weights must be finite and nonnegative')
    if not torch.any(weights):return full_kv_attention(q,k,v,backend=backend,mode=mode,attn_mask=mask,query_chunk_tokens=query_chunk_tokens)
    keys=torch.cat((k,rk),-2);values=torch.cat((v,rv),-2)
    chunk=max(1,_BIAS_ELEMENTS//(q.shape[0]*keys.shape[-2]))
    if query_chunk_tokens:chunk=min(chunk,query_chunk_tokens)
    outputs=[]
    for start in range(0,q.shape[-2],chunk):
        end=min(start+chunk,q.shape[-2]);gate=weights[:,None,start:end,None].float()
        bias=torch.where(gate>0,gate.clamp_min(1e-38).log(),torch.full_like(gate,float('-inf')))
        original=mask
        if original is not None and original.shape[-2]!=1:original=original[...,start:end,:]
        base=torch.zeros(q.shape[0],1,end-start,k.shape[-2],device=q.device,dtype=torch.float32)
        if original is not None:
            base=base.masked_fill(~original,float('-inf')) if original.dtype==torch.bool else base+original.float()
        bias=torch.cat((base,bias.expand(-1,-1,-1,rk.shape[-2])),-1)
        outputs.append(full_kv_attention(q[...,start:end,:],keys,values,backend=backend,mode=mode,attn_mask=bias,query_chunk_tokens=0))
    return torch.cat(outputs,-2)


@contextmanager
def scope(regional,model,side,*,index,stage,sigma):
    if regional.options['region_prompt_method']!='attention' or regional.empty or regional.options['region_prompt_strength']==0:
        yield
        return
    extra=regional.rows.get('region_positive' if side=='positive' else 'region_negative')
    mask=regional.rows.get('region_positive_mask' if side=='positive' else 'region_negative_mask')
    if extra is None:
        yield
        return
    if torch.is_grad_enabled() or model.training:raise ValueError('MOSS regional attention requires inference mode')
    frame=Frame(regional,model,extra,mask,side,index,stage,sigma)
    token=_ACTIVE.set(frame)
    try:yield
    finally:_ACTIVE.reset(token)


class Frame:
    def __init__(self,regional,model,extra,extra_mask,side,index,stage,sigma):
        self.regional,self.model,self.extra,self.extra_mask=regional,model,extra,extra_mask
        self.side,self.index,self.stage,self.sigma=side,index,stage,float(sigma)
        self.receipts={}

    def attach(self,sample,context,prefix,height,width,partition):
        if self.extra.ndim!=3 or self.extra.shape[0]!=self.regional.mask.shape[0] or self.extra.device!=self.regional.mask.device:
            raise ValueError('MOSS regional attention caption batch/device mismatch')
        mask=self.extra_mask
        if mask is None:mask=torch.ones(self.extra.shape[:2],device=self.extra.device,dtype=torch.bool)
        if mask.shape!=self.extra.shape[:2] or mask.dtype!=torch.bool or mask.device!=self.extra.device:
            raise ValueError('MOSS regional attention caption mask mismatch')
        text=self.extra[sample:sample+1,mask[sample]]
        spatial=self.regional.mask[sample:sample+1]
        if partition is not None:
            spatial=F.interpolate(spatial,size=(partition.full_height,partition.full_width),mode='nearest')
            box=partition.box;spatial=spatial[...,box.top:box.bottom,box.left:box.right]
        spatial=F.interpolate(spatial,size=(height,width),mode='nearest')
        if not text.shape[1] or not torch.any(spatial):return context
        if not torch.isfinite(text).all():raise ValueError('MOSS regional attention caption must be finite')
        nag=getattr(context,'nag',context)
        lengths=getattr(nag,'lengths',())
        position_prefix=lengths[0] if lengths else prefix
        rope=self.model.rope(height,width,position_prefix+text.shape[1],text.device)[:,height*width+position_prefix:]
        refined=self.model.text_embedder(text,rope)
        receipt=dict(side=self.side,image_index=sample,main_tokens=position_prefix,padded_prefix=prefix,regional_tokens=text.shape[1])
        if receipt not in self.regional.record['contexts']:self.regional.record['contexts'].append(receipt)
        data=dict(text=refined,rope=rope,prefix=prefix,mask=spatial,sample=sample)
        return JointRegional(self,data,context,prefix)

    def applied(self,sample,grid):
        record=self.regional.record;record.update(applied=True,reason='applied')
        record['attention_calls']=record.get('attention_calls',0)+1
        key=(sample,tuple(grid))
        if key not in self.receipts:
            self.receipts[key]=dict(index=self.index,stage=self.stage,sigma=self.sigma,side=self.side,image_index=sample,grid=list(grid),calls=0)
            record['stages'].append(self.receipts[key])
        self.receipts[key]['calls']+=1


class JointRegional:
    def __init__(self,frame,data,base,prefix):self.frame,self.data,self.base,self.prefix=frame,data,base,prefix
    def __getattr__(self,name):
        if name in ('style','reference') and self.base is not None:return getattr(self.base,name)
        raise AttributeError(name)
    def mask(self,value):return None if self.base is None else self.base.mask(value)
    def guide(self,value):return value if self.base is None else self.base.guide(value)
    def rope(self,model,height,width,device,dtype):
        return model.rope(height,width,self.prefix,device).to(dtype) if self.base is None else self.base.rope(model,height,width,device,dtype)
    def at_prefix(self,prefix):
        if prefix<self.data['prefix'] or prefix%self.data['prefix']:raise ValueError('MOSS regional caption copies must follow the parent lattice')
        return JointRegional(self.frame,self.data,None if self.base is None else self.base.at_prefix(prefix),prefix)
    def regional_kv(self,block,shift,scale):
        from .vendor.pipeline_moss_image import _activation_dtype,_rotate
        value=block.norm1(self.data['text'])*(1+scale[:,None])+shift[:,None]
        value=value.to(_activation_dtype(block.proj['k']))
        key=block.k_norm(block.proj['k'](value).unflatten(-1,(block.heads,-1)))
        rope=self.data['rope'].to(key)
        key=_rotate(key,rope).transpose(1,2)
        value=block.proj['v'](value).unflatten(-1,(block.heads,-1)).transpose(1,2)
        copies=self.prefix//self.data['prefix']
        return key.repeat_interleave(copies,-2),value.repeat_interleave(copies,-2)
    def image_weights(self,grid,batch):
        height,width,prefix,_=grid
        if prefix!=self.prefix:raise ValueError('MOSS regional prefix differs from joint grid')
        mask=F.interpolate(self.data['mask'],size=(height,width),mode='nearest').flatten(1)
        weights=mask.new_zeros(batch,height*width);weights[:1]=self.frame.regional.options['region_prompt_strength']*mask
        if torch.any(weights):self.frame.applied(self.data['sample'],(height,width))
        return weights
    def apply(self,q,k,v,mask,grid,extra,*,backend,mode,query_chunk_tokens):
        from .attention import full_kv_attention
        height,width,_,_=grid;images=height*width
        weights=self.image_weights(grid,q.shape[0]);rk,rv=extra
        if q.shape[0]>1:
            rk=rk.expand(q.shape[0],-1,-1,-1);rv=rv.expand_as(rk)
        image_mask=mask if mask is None or mask.shape[-2]==1 else mask[...,:images,:]
        caption_mask=mask if mask is None or mask.shape[-2]==1 else mask[...,images:,:]
        image=attend(q[...,:images,:],k,v,(rk,rv),weights,image_mask,backend=backend,mode=mode,query_chunk_tokens=query_chunk_tokens)
        caption=full_kv_attention(q[...,images:,:],k,v,attn_mask=caption_mask,backend=backend,mode=mode,query_chunk_tokens=query_chunk_tokens)
        return torch.cat((image,caption),-2)


def attach(model,sample,base,prefix,height,width,partition):
    frame=_ACTIVE.get()
    return base if frame is None or frame.model is not model else frame.attach(sample,base,prefix,height,width,partition)
