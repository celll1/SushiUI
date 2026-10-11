"""Main-stream reference attention with Iris interwoven x/y RoPE frequencies."""
from contextlib import contextmanager
from dataclasses import asdict
import math
import torch
from core.inference.reference_style import (StyleTransferConfig, frequency_scale_vector,
    style_config_from_dict, inject_kv, inject_kv_multi, make_ref_value)
from .vendor.nn.attention import JointAttention
from .vendor.models.blocks.single_stream import SingleStreamBlock

_MISSING=object()


class IrisStyleConfig(StyleTransferConfig):
    def get_freq_scale_vector(self,head_dim,progress,device,dtype):
        if self.axes_dims is not None and sum(self.axes_dims)!=head_dim:
            raise ValueError("Iris style frequency geometry disagrees with attention")
        if head_dim % 4:raise ValueError("Iris style head dimension must be divisible by four")
        progress=max(0.,min(1.,float(progress)))
        high=self.high_scale_start+(self.high_scale_end-self.high_scale_start)*progress
        low=self.low_scale_start+(self.low_scale_end-self.low_scale_start)*progress
        # Iris alternates complete x/y complex pairs at each shared frequency.
        axis=frequency_scale_vector(head_dim//2,(head_dim//2,),high,low,self.beta,device,dtype)
        return axis.reshape(-1,2).repeat_interleave(2,dim=0).flatten()


def configuration(entry,total_blocks,head_dim):
    if type(head_dim) is not int or head_dim<4 or head_dim%4:
        raise ValueError("Iris style head dimension must be divisible by four")
    config=IrisStyleConfig(**asdict(style_config_from_dict(entry)))
    names=("ref_k_strength","adain_strength","value_adain_strength","ref_value_mix",
           "high_scale_start","high_scale_end","low_scale_start","low_scale_end","beta","late_release")
    if any(not math.isfinite(getattr(config,key)) or getattr(config,key)<0 for key in names):
        raise ValueError("Iris style values must be finite and nonnegative")
    if any(getattr(config,key)>1 for key in ("adain_strength","value_adain_strength","ref_value_mix","late_release")):
        raise ValueError("Iris style blend values must lie within [0,1]")
    if not 0<=config.start_step<=config.end_step<=1000:
        raise ValueError("Iris style steps must be ordered within [0,1000]")
    if config.value_mode not in ("target_adain","ref_raw"):
        raise ValueError("Iris style value mode is unsupported")
    if config.rope_offset:
        raise ValueError("Iris reference RoPE offsets are not implemented")
    if config.style_guidance_scale is not None and (not math.isfinite(config.style_guidance_scale) or config.style_guidance_scale!=0):
        raise ValueError("Iris separate style guidance is not implemented")
    config.resolve_default_block_range(total_blocks)
    if config.block_range is None or not 0<=config.block_range[0]<=config.block_range[1]<total_blocks:
        raise ValueError("Iris style block range must lie within the main stream")
    # The shared collector asks the architecture-specific frequency method when set.
    config.axes_dims=(head_dim//2,head_dim//2)
    return config


def _injected(context,index,q,k,v,start,end):
    q,k,v=(value.transpose(1,2) for value in (q,k,v))
    if context.refs is not None:
        refs=context.collect_block_refs(index,v[:,start:end],k.device,k.dtype)
        if not refs:return None
        k,v,q=inject_kv_multi(k,v,q,start,end,refs,context.combine_mode)
    else:
        if index not in context.store:return None
        ref_q,ref_k,ref_v=context.store[index]
        cfg=context.config
        ref_v=make_ref_value(v[:,start:end],ref_v,cfg.value_mode,cfg.value_adain_strength,cfg.ref_value_mix)
        freq=cfg.get_freq_scale_vector(k.shape[-1],context.progress,k.device,k.dtype)
        k,v,q=inject_kv(k,v,ref_k,ref_v,start,end,cfg.ref_k_strength,freq,cfg.adain_strength,q=q,ref_q=ref_q)
    return tuple(value.transpose(1,2) for value in (q,k,v))


def dispatch_style(module,dispatch,q,k,v,*,attn_mask=None,**kwargs):
    info=getattr(module,"_iris_style_info",None)
    if info is None:return dispatch(q,k,v,attn_mask=attn_mask,**kwargs)
    context,index,start,end,first,count=info
    if not context.active_for_block(index):return dispatch(q,k,v,attn_mask=attn_mask,**kwargs)
    if not 0<=start<end==q.shape[-2] or k.shape[-2]!=end:
        raise ValueError("Iris style image slice disagrees with main-stream attention")
    if not 0<=first<first+count<=q.shape[0]:
        raise ValueError("Iris style conditional batch slice is invalid")
    configs=[context.config] if context.refs is None else [cfg for _,cfg in context.refs if cfg.is_block_active(index)]
    if not any(cfg.ref_k_strength>0 or cfg.adain_strength>0 for cfg in configs):
        return dispatch(q,k,v,attn_mask=attn_mask,**kwargs)
    selected=slice(first,first+count)
    if context.mode=="capture":
        context.store[index]=tuple(value[selected,:,start:end].transpose(1,2).detach().clone() for value in (q,k,v))
        return dispatch(q,k,v,attn_mask=attn_mask,**kwargs)
    injected=_injected(context,index,q[selected],k[selected],v[selected],start,end)
    if injected is None:return dispatch(q,k,v,attn_mask=attn_mask,**kwargs)
    iq,ik,iv=injected
    added=ik.shape[-2]-k.shape[-2]
    def mask_for(lo,hi,extra=0):
        mask=attn_mask
        if mask is not None:
            if mask.shape[-1]!=end:raise ValueError("Iris style key-mask width disagrees with attention")
            if mask.ndim>=3 and mask.shape[0]==q.shape[0]:mask=mask[lo:hi]
            if extra:
                mask=torch.nn.functional.pad(mask,(0,extra),value=True if mask.dtype==torch.bool else 0.)
        return mask
    pieces=[]
    if first:pieces.append(dispatch(q[:first],k[:first],v[:first],attn_mask=mask_for(0,first),**kwargs))
    pieces.append(dispatch(iq,ik,iv,attn_mask=mask_for(first,first+count,added),**kwargs))
    if first+count<q.shape[0]:
        pieces.append(dispatch(q[first+count:],k[first+count:],v[first+count:],attn_mask=mask_for(first+count,q.shape[0]),**kwargs))
    return torch.cat(pieces,dim=0)


@contextmanager
def style_scope(model,context,*,first=0,count=1):
    if torch.is_grad_enabled():raise ValueError("Iris reference style attention is inference-only")
    if type(first) is not int or first<0 or type(count) is not int or count<1:
        raise ValueError("Iris style requires a valid conditional batch slice")
    if model.cfg.rope_frame_pairs:
        raise ValueError("Iris style with reserved frame RoPE pairs is not implemented")
    handles=[];snapshots=[]
    try:
        for index,block in enumerate(model.blocks):
            module=block if isinstance(block,SingleStreamBlock) else getattr(block,"attn",None)
            if not isinstance(module,(JointAttention,SingleStreamBlock)):
                raise ValueError("Iris style requires native main-stream attention")
            snapshots.append((module,module.__dict__.get("_iris_style_info",_MISSING)))
            def pre(module,args,index=index):
                image,text=args[:2]
                module._iris_style_info=(context,index,text.shape[1],text.shape[1]+image.shape[1],first,count)
            handles.append(module.register_forward_pre_hook(pre))
        yield
    finally:
        for handle in handles:handle.remove()
        for module,previous in snapshots:
            if previous is _MISSING:module.__dict__.pop("_iris_style_info",None)
            else:module._iris_style_info=previous
