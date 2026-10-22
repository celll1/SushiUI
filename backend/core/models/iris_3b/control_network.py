"""Explicit Iris low-rank control contexts with checkpoint-local projection hooks."""
from dataclasses import dataclass,replace
import math
from torch import nn
from .control_conditioning import IrisControlEncoder,IrisLLLiteResidual


def target_projections(model):
    result={}
    for stream,blocks in (("blocks",model.blocks),("pixel_blocks",model.pixel_blocks or [])):
        for index,block in enumerate(blocks):
            prefix=f"{stream}.{index}"
            if stream=="blocks" and hasattr(block,"qkv"):
                owner=block
            else:owner=block.attn;prefix+=".attn"
            names=("qkv_x","q_proj_x","k_proj_x","v_proj_x") if hasattr(owner,"qkv_x") else ("qkv","q_proj","k_proj","v_proj")
            for name in names:
                module=getattr(owner,name,None)
                if module is not None:
                    width=getattr(module,"in_features",None)
                    if type(width) is not int or width<1:raise ValueError("Iris control projection lacks its native input width")
                    result[prefix+"."+name]=module
    if not result:raise ValueError("Iris control model has no native image attention projections")
    return result


class IrisLLLiteControl(nn.Module):
    def __init__(self,model,*,input_channels,conditioning_channels,rank):
        super().__init__()
        self.patch_size=model.cfg.patch_size
        self.control_dimensions=dict(input_channels=input_channels,conditioning_channels=conditioning_channels,rank=rank)
        from .control_artifacts import base_contract
        self.base_contract=base_contract(model)
        targets=target_projections(model)
        self.target_widths={name:module.in_features for name,module in targets.items()}
        self.encoder=IrisControlEncoder(input_channels=input_channels,conditioning_channels=conditioning_channels,patch_size=self.patch_size)
        self.residuals=nn.ModuleDict({name.replace(".","__"):IrisLLLiteResidual(hidden_dim=width,
            conditioning_channels=conditioning_channels,rank=rank) for name,width in self.target_widths.items()})
        self._target_keys={name:name.replace(".","__") for name in self.target_widths}
        if len(set(self._target_keys.values()))!=len(self._target_keys):raise ValueError("Iris control target keys collide")

    def context(self,images,*,strength):
        if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength):
            raise ValueError("Iris control strength requires a finite number")
        return IrisControlContext(self,self.encoder(images),strength)


@dataclass(frozen=True)
class IrisControlContext:
    network:object
    field:object
    strength:float
    box:object=None
    layer_weights:object=None
    step_range:object=None
    block_residuals:object=None

    def select(self,indices):return replace(self,field=self.field.select(indices))


@dataclass(frozen=True)
class IrisControlBundle:
    contexts:tuple

    def select(self,indices):return IrisControlBundle(tuple(c.select(indices) for c in self.contexts))

    def at_step(self,index,total):
        active=tuple(c for c in self.contexts if c.step_range is None or
            c.step_range[0]*total//1000<=index<=c.step_range[1]*total//1000)
        return IrisControlBundle(active) if active else None


def control_entries(context):
    if isinstance(context,IrisControlBundle):
        if type(context.contexts) is not tuple or any(not isinstance(c,IrisControlContext) for c in context.contexts):
            raise ValueError("Iris control bundle requires native contexts")
        return context.contexts
    if isinstance(context,IrisControlContext):return (context,)
    raise ValueError("Iris control requires an explicit native context")


def prepare_context(model,images,context,partition_input,*,time=None,text=None,mask=None,validate_only=False,tread_config=None,tread_indices=None,block_skip_config=None,block_skip_state=None,blockskip_config=None):
    if context is None:return None
    if isinstance(context,IrisControlBundle):
        return IrisControlBundle(tuple(prepare_context(model,images,entry,partition_input,time=time,text=text,mask=mask,validate_only=validate_only,tread_config=tread_config,tread_indices=tread_indices,block_skip_config=block_skip_config,block_skip_state=block_skip_state,blockskip_config=blockskip_config)
            for entry in control_entries(context)))
    if not isinstance(context,IrisControlContext):raise ValueError("Iris control requires an explicit native context")
    from .control_conditioning import IrisControlField
    from .standard_control import IrisStandardControl
    standard=isinstance(context.network,IrisStandardControl)
    if not isinstance(context.network,(IrisLLLiteControl,IrisStandardControl)) or not isinstance(context.field,IrisControlField):
        raise ValueError("Iris control context has invalid module/field ownership")
    from .control_artifacts import validate_base
    validate_base(context.network,model)
    p=model.cfg.patch_size
    if context.field.patch_size!=p or context.network.patch_size!=p:raise ValueError("Iris control patch size disagrees with base")
    widths=context.network.target_widths if standard else {name:module.in_features for name,module in target_projections(model).items()}
    if widths!=context.network.target_widths:raise ValueError("Iris control targets disagree with base projections")
    if context.field.values.shape[0]!=images.shape[0] or context.field.values.device!=images.device:
        raise ValueError("Iris control requires an explicit matching batch/device")
    if isinstance(context.strength,bool) or not isinstance(context.strength,(int,float)) or not math.isfinite(context.strength):
        raise ValueError("Iris control strength requires a finite number")
    if context.layer_weights is not None:
        if (not isinstance(context.layer_weights,dict) or set(context.layer_weights)-set(widths)
                or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not math.isfinite(context.strength*v)
                       for v in context.layer_weights.values())):
            raise ValueError("Iris control layer weights require known projection names and finite numbers")
    if context.step_range is not None:
        span=context.step_range
        if (not isinstance(span,(tuple,list)) or len(span)!=2 or
                any(type(v) is not int for v in span) or not 0<=span[0]<=span[1]<=1000):
            raise ValueError("Iris control step range requires ordered integer bounds in 0..1000")
    if context.box is not None and partition_input is None:
        raise ValueError("Iris control regions require explicit partition geometry")
    if partition_input is not None:
        if tuple(context.field.values.shape[-2:])!=(partition_input.full_height*p,partition_input.full_width*p):
            raise ValueError("Iris control full canvas disagrees with partition geometry")
        if context.box is not None and context.box!=partition_input.box:raise ValueError("Iris control region disagrees with partition")
        context=replace(context,box=partition_input.box)
    region,_=context.field._region(context.box,None)
    if tuple(region.shape[-2:])!=tuple(images.shape[-2:]):raise ValueError("Iris control region disagrees with image pixels")
    if standard and context.strength != 0 and not validate_only:
        if time is None or text is None:
            raise ValueError("Iris standard branch requires native noisy pixels, time and text")
        context=context.network.prepare(context,images,time,text,mask,partition_input,tread_config=tread_config,tread_indices=tread_indices,block_skip_config=block_skip_config,block_skip_state=block_skip_state,blockskip_config=blockskip_config)
    return context


def controlled_block(block,context,*,stream,index,grid,token_indices=None):
    if context is None:return block
    all_entries=tuple(c for c in control_entries(context) if c.strength!=0)
    standard_entries=tuple(c for c in all_entries if c.block_residuals is not None)
    entries=tuple(c for c in all_entries if c.block_residuals is None)
    if not all_entries:return block
    prefix=f"{stream}.{index}"
    single=stream=="blocks" and hasattr(block,"qkv")
    owner=block if single else block.attn
    if not single:prefix+=".attn"
    names=("qkv_x","q_proj_x","k_proj_x","v_proj_x") if hasattr(owner,"qkv_x") else ("qkv","q_proj","k_proj","v_proj")
    targets=[(prefix+"."+name,getattr(owner,name,None)) for name in names if getattr(owner,name,None) is not None]
    def execute(*args):
        fields=tuple((c,c.field.main_tokens(c.box,grid)) for c in entries)
        if token_indices is not None:fields=tuple((c,tokens.index_select(1,token_indices)) for c,tokens in fields)
        text_prefix=args[1].shape[1] if single else 0
        handles=[]
        try:
            for name,module in targets:
                branches=tuple((c.network.residuals[c.network._target_keys[name]],tokens,
                    c.strength*(c.layer_weights or {}).get(name,1.)) for c,tokens in fields)
                branches=tuple(branch for branch in branches if branch[2]!=0)
                if not branches:continue
                def inject(projection,inputs,_branches=branches):
                    hidden=inputs[0]
                    output=hidden
                    for layer,tokens,strength in _branches:
                        output=output+strength*layer(hidden,tokens,prefix_tokens=text_prefix)
                    return (output,*inputs[1:])
                handles.append(module.register_forward_pre_hook(inject))
            output=block(*args)
            image=output[0] if isinstance(output,tuple) else output
            for entry in standard_entries:
                residual=entry.block_residuals[f"{stream}.{index}"]
                if residual.shape!=image.shape or residual.device!=image.device:
                    raise ValueError("Iris standard block residual geometry disagrees with base")
                image=image+entry.strength*(entry.layer_weights or {}).get(f"{stream}.{index}",1.)*residual
            return (image,*output[1:]) if isinstance(output,tuple) else image
        finally:
            for handle in reversed(handles):handle.remove()
    return execute
