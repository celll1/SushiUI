"""Strict sd-scripts v2 LLLite loading and canvas-aligned native Anima controls."""
from contextlib import contextmanager
from functools import wraps
import re

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from core.inference.control_scope import owned_control_hooks, control_progress
from core.inference.partition_conditioning import CanvasGeometry, SpatialCondition
from core.training.partition import PartitionBox
from .lllite_encoder import _Conditioning1


_TARGET = re.compile(r"lllite_dit_blocks_(\d+)_(self_attn_[qkv]_proj|cross_attn_q_proj|mlp_layer1)$")


def target_path(name):
    match=_TARGET.fullmatch(name)
    index,kind=int(match[1]),match[2]
    owner,projection=kind.rsplit('_',2)[:2]
    return index,f"blocks.{index}."+('mlp.layer1' if kind=='mlp_layer1' else f'{owner}.{projection}_proj')


def inspect_control(path):
    with safe_open(path, framework="pt", device="cpu") as source:
        meta = source.metadata() or {}
        keys = tuple(source.keys())
    if meta.get("lllite.version") != "2" or not any(k.startswith("lllite_dit_blocks_") for k in keys):
        raise ValueError("Anima ControlNet requires sd-scripts LLLite v2 named weights; SD U-Net ControlNets have different projection shapes")
    def integer(key, default, minimum=1):
        value = int(meta.get("lllite."+key, default))
        if value < minimum:
            raise ValueError("Invalid Anima LLLite "+key)
        return value
    def boolean(key):
        value = meta.get("lllite."+key, "false").lower()
        if value not in ("true", "false"):
            raise ValueError("Invalid Anima LLLite "+key)
        return value == "true"
    spec = dict(cond_dim=integer("cond_dim",64), cond_emb_dim=integer("cond_emb_dim",32),
        mlp_dim=integer("mlp_dim",64), n_resblocks=integer("cond_resblocks",1,0),
        use_aspp=boolean("use_aspp"), cond_in_channels=integer("cond_in_channels",3),
        inpaint_masked_input=boolean("inpaint_masked_input"))
    spec["aspp_dilations"] = tuple(int(v.strip()) for v in meta.get("lllite.aspp_dilations","1,2,4,8").split(",") if v.strip())
    if (spec["cond_dim"] % 2 or spec["cond_in_channels"] not in (3,4)
            or not spec["aspp_dilations"] or min(spec["aspp_dilations"]) < 1):
        raise ValueError("Invalid Anima LLLite encoder dimensions")
    names = sorted({key.split(".",1)[0] for key in keys if key.startswith("lllite_dit_")})
    if not names or any(_TARGET.fullmatch(name) is None for name in names):
        raise ValueError("Anima LLLite contains unsupported projection targets")
    spec["targets"] = names
    return spec


class ControlBranch(nn.Module):
    def __init__(self, width, cond_width, rank):
        super().__init__()
        self.down = nn.Linear(width,rank)
        self.mid = nn.Linear(rank+cond_width,rank)
        self.cond_to_film = nn.Linear(cond_width,2*rank)
        self.up = nn.Linear(rank,width)
        self.depth_embed = nn.Parameter(torch.zeros(cond_width))

    def forward(self,x,condition):
        shape = x.shape
        value = x.reshape(x.shape[0],-1,x.shape[-1])
        if value.shape[1] != condition.shape[1] or value.shape[0] % condition.shape[0]:
            raise ValueError("Anima LLLite condition does not match the active image-token grid")
        dtype = self.down.weight.dtype
        condition = condition.to(device=x.device,dtype=dtype) + self.depth_embed
        condition = condition.expand(value.shape[0],-1,-1) if condition.shape[0]==1 else condition.repeat(value.shape[0]//condition.shape[0],1,1)
        gamma,beta = self.cond_to_film(condition).chunk(2,dim=-1)
        hidden = F.silu(self.down(value.to(dtype)))
        hidden = F.silu(self.mid(torch.cat((condition,hidden),dim=-1))*(1+gamma)+beta)
        return self.up(hidden).reshape(shape).to(x.dtype)


class AnimaControl(nn.Module):
    def __init__(self,model,spec):
        super().__init__()
        encoder = {key:value for key,value in spec.items() if key not in ("targets","mlp_dim","inpaint_masked_input")}
        self.lllite_conditioning1 = _Conditioning1(**encoder)
        self.spec = spec
        self.targets = {}
        for name in spec["targets"]:
            index,path=target_path(name)
            try:
                target = model.get_submodule(path)
                block = model.blocks[index]
            except (AttributeError, IndexError) as exc:
                raise ValueError("Anima LLLite targets a block/projection absent from this model") from exc
            width = getattr(target,"in_features",None)
            if width is None:
                raise ValueError("Anima LLLite requires a linear-compatible target")
            self.add_module(name,ControlBranch(width,spec["cond_emb_dim"],spec["mlp_dim"]))
            # Keep references outside Module registration so base weights are never owned.
            self.targets[name] = (block,target)


def load_control(path,model):
    spec = inspect_control(path)
    with torch.random.fork_rng(devices=[]):
        with torch.device("meta"):
            module = AnimaControl(model,spec)
    state = load_file(path,device="cpu")
    if any(not value.is_floating_point() or not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Anima LLLite weights must be finite floating tensors")
    module.load_state_dict(state,strict=True,assign=True)
    return module.eval().requires_grad_(False)


def validate_entries(model,entries):
    from core.extensions.controlnet_manager import controlnet_manager
    from api.param_defaults import CONTROLNET_ITEM_DEFAULTS
    from api.controlnet_inputs import finite_number
    result = []
    for entry in entries:
        if not isinstance(entry,dict):
            raise ValueError("Anima controls require objects")
        if entry.get("is_reference_guide"):
            continue
        entry=CONTROLNET_ITEM_DEFAULTS|entry
        strength = entry.get("strength")
        start,end = entry.get("start_step"),entry.get("end_step")
        if (not finite_number(strength)
                or type(start) is not int or type(end) is not int or not 0<=start<=end<=1000):
            raise ValueError("Anima control requires finite strength and ordered integer steps in 0..1000")
        if entry.get("prompt"):
            raise ValueError("Anima LLLite is image-conditioned; a separate control text prompt has no trained input")
        path = controlnet_manager._resolve_controlnet_path(entry.get("model_path", ""))
        if path is None or not path.is_file():
            raise ValueError("Anima ControlNet model was not found")
        spec = inspect_control(path)
        with safe_open(path,framework='pt',device='cpu') as source:
            for name in spec['targets']:
                _,target=target_path(name)
                try:width=model.get_submodule(target).in_features
                except AttributeError as exc:raise ValueError('Anima LLLite projection is absent from this base model') from exc
                if name+'.down.weight' not in source.keys():
                    raise ValueError('Anima LLLite projection weights are incomplete')
                if source.get_slice(name+'.down.weight').get_shape()!=[spec['mlp_dim'],width]:
                    raise ValueError('Anima LLLite projection width differs from this base model')
        weights = entry.get("layer_weights") or {}
        if (not isinstance(weights,dict) or set(weights)-set(spec["targets"])
                or any(not finite_number(v) or not finite_number(v*strength) for v in weights.values())):
            raise ValueError("Anima control layer weights require finite values keyed by saved projection name")
        image = entry.get("image")
        if not isinstance(image,Image.Image):
            raise ValueError("Anima control requires a decoded image")
        if spec["cond_in_channels"]==4 and "A" not in image.getbands() and 'transparency' not in image.info:
            raise ValueError("Anima inpaint LLLite requires explicit condition alpha (opaque=keep, transparent=inpaint)")
        result.append((path,entry))
    return result


def condition_image(image,height,width,spec,device,dtype):
    pixels = torch.from_numpy(np.asarray(image.convert("RGB")).copy()).permute(2,0,1)[None].float()/255
    pixels = F.interpolate(pixels,size=(height*16,width*16),mode="bicubic",align_corners=False).clamp(0,1)*2-1
    if spec["cond_in_channels"]==4:
        alpha = torch.from_numpy(np.asarray(image.convert('RGBA').getchannel("A")).copy())[None,None].float()/255
        mask = 1-(F.interpolate(alpha,size=pixels.shape[-2:],mode="nearest")>=.5).float()
        if spec["inpaint_masked_input"]:
            pixels = pixels*(1-mask)
        pixels = torch.cat((pixels,mask*2-1),dim=1)
    return pixels.to(device=device,dtype=dtype)


@contextmanager
def control_scope(model,prepared):
    if not prepared:
        yield
        return
    current = {}
    from core.inference.partition_context import current_spatial_execution
    from .partition_generation import partition_geometry
    fine_scale=partition_geometry(model)['token_multiplier']**.5
    with owned_control_hooks() as handles:
        def model_input(_module,args,kwargs):
            current.clear()
            if getattr(getattr(model,"_style_ctx",None),"mode",None)=="capture":
                return
            x = kwargs.get("x",args[0] if args else None)
            full = kwargs.get("partition_full_latents")
            full = x if full is None else full
            height,width = (v//model.patch_spatial for v in full.shape[-2:])
            current.update(height=height,width=width,box=kwargs.get("partition_box") or PartitionBox(0,0,height,width))
        handles.append(model.register_forward_pre_hook(model_input,with_kwargs=True))
        for control,entry in prepared:
            cache = {}
            def block_input(_module,args,*,control=control,entry=entry,cache=cache):
                cache.pop("local",None)
                progress = control_progress()
                if (not current or progress is None or not entry["start_step"]<=progress*1000<=entry["end_step"]
                        or entry["strength"]==0):
                    return
                x = args[0]
                height,width = current["height"],current["width"]
                key = (height,width,x.device,x.dtype)
                if cache.get("key")!=key:
                    control.to(device=x.device,dtype=x.dtype)
                    fine_h,fine_w=int(height*fine_scale),int(width*fine_scale)
                    if fine_h!=height*fine_scale or fine_w!=width*fine_scale:
                        raise ValueError('Anima control canvas does not align with the native fine-token grid')
                    image = condition_image(entry["image"],fine_h,fine_w,control.spec,x.device,x.dtype)
                    features = control.lllite_conditioning1(image).transpose(1,2).reshape(1,-1,fine_h,fine_w)
                    cache.update(key=key,features=features,regions={})
                spatial=current_spatial_execution()
                box=current["box"] if spatial is None else spatial.box
                layout=(box.top,box.left,box.bottom,box.right,*x.shape[-3:-1])
                if layout not in cache["regions"]:
                    region = SpatialCondition(cache["features"],CanvasGeometry(height,width)).crop(box)
                    if tuple(region.shape[-2:])!=tuple(x.shape[-3:-1]):
                        region = F.adaptive_avg_pool2d(region,x.shape[-3:-1])
                    cache["regions"][layout] = region.flatten(2).transpose(1,2)
                cache["local"] = cache["regions"][layout]
            for block in {pair[0] for pair in control.targets.values()}:
                handles.append(block.register_forward_pre_hook(block_input))
            for name,(_block,target) in control.targets.items():
                branch = control.get_submodule(name)
                factor = entry["strength"]*(entry.get("layer_weights") or {}).get(name,1.)
                def inject(_module,args,*,branch=branch,cache=cache,factor=factor):
                    spatial=current_spatial_execution()
                    if not current or factor==0 or cache.get("local") is None and spatial is None:
                        return
                    local=cache['local']
                    if spatial is not None:
                        box=spatial.box
                        local=cache['regions'][(box.top,box.left,box.bottom,box.right,spatial.height,spatial.width)]
                    return (args[0]+factor*branch(args[0],local),*args[1:])
                handles.append(target.register_forward_pre_hook(inject))
        try:
            yield
        finally:
            current.clear()


def controlled_sampler(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        entries = kwargs.pop("control_conditions",None)
        if not entries:
            return function(*args,**kwargs)
        if any((kwargs.get("spectrum_params") or {}).get(key) for key in ("spectrum_enable","fbcache_enable")):
            raise ValueError("Anima image conditions require uncached sampling")
        from .anima_pipeline_ops import _unwrap_transformer
        model = _unwrap_transformer(kwargs.get("transformer",args[0] if args else None))
        prepared = [(load_control(path,model),entry) for path,entry in validate_entries(model,entries)]
        with control_scope(model,prepared):
            return function(*args,**kwargs)
    return wrapped
