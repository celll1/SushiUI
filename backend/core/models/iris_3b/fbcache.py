"""Request-local first-main-block cache for native and rewired Iris trunks."""
from contextlib import contextmanager
import math
import torch
from api.param_defaults import GENERATION_DEFAULTS


def resolve(params=None):
    values={key:value for key,value in GENERATION_DEFAULTS.items() if key.startswith("fbcache_")}
    if params:values.update({key:value for key,value in params.items() if key in values})
    if type(values["fbcache_enable"]) is not bool:raise ValueError("Iris fbcache_enable requires a boolean")
    if not values["fbcache_enable"]:return values
    threshold=values["fbcache_threshold"]
    if isinstance(threshold,bool) or not isinstance(threshold,(int,float)) or not math.isfinite(threshold) or threshold<0:
        raise ValueError("Iris FBCache threshold must be finite and nonnegative")
    for key in ("fbcache_warmup_steps","fbcache_cache_branch"):
        if type(values[key]) is not int or values[key]<0:raise ValueError(f"Iris {key} requires a nonnegative integer")
    return values


class TrunkCacheHit(Exception):
    pass


class Frame:
    def __init__(self,cache,index):
        self.cache=cache;self.index=index;self.hit=False

    def decide(self,indicator):
        indicator=indicator.detach()
        self.hit=self.cache.use_cache(indicator,self.index,guard_indicator=indicator)
        return self.hit

    @contextmanager
    def native(self,model):
        handles=[];originals=[];before=[]
        def first_input(module,args):before[:]=[args[0],args[1]]
        def first_output(module,args,result):self.decide(result[0]-before[0])
        def last_output(module,args,result):
            if self.hit:
                residual=self.cache.get()
                return before[0]+residual[0],before[1]+residual[1]
            self.cache.store(tuple((value-source).detach() for value,source in zip(result,before)))
        try:
            handles.append(model.blocks[0].register_forward_pre_hook(first_input))
            handles.append(model.blocks[0].register_forward_hook(first_output))
            handles.append(model.blocks[-1].register_forward_hook(last_output))
            for block in model.blocks[1:]:
                previous=block.__dict__.get("forward");original=block.forward
                originals.append((block,previous))
                def wrapped(*args,_original=original,**kwargs):
                    return (args[0],args[1]) if self.hit else _original(*args,**kwargs)
                block.forward=wrapped
            yield
        finally:
            for handle in reversed(handles):handle.remove()
            for block,previous in originals:
                if previous is None:block.__dict__.pop("forward",None)
                else:block.forward=previous

    def rewired(self,hidden,prefix,execute,run):
        def wrapped(index,value,context):
            result=execute(index,value,context)
            if index==0 and self.decide(result[:,prefix:]-value[:,prefix:]):raise TrunkCacheHit
            return result
        try:result=run(wrapped)
        except TrunkCacheHit:return hidden+self.cache.get()
        self.cache.store((result-hidden).detach())
        return result


class FirstBlockForecast:
    def __init__(self,params,total,*,warn,spectrum=False,guard_reason=None,model=None):
        self.params=resolve(params);self.total=total;self.identity=None;self.banks={}
        self.enabled=self.params["fbcache_enable"] and self.params["fbcache_threshold"]>0
        if not self.enabled:return
        if spectrum:guard_reason="Spectrum output forecasting"
        elif model is not None and (model.training or len(model.blocks)<2):guard_reason="training mode or a single-block trunk"
        elif model is not None and (getattr(model,"_layer_offload_conductor",None) is not None or getattr(model,"_block_offloader",None) is not None):guard_reason="Block Swap"
        if guard_reason:
            self.enabled=False
            behavior="Spectrum remains active." if spectrum else "Sampling uses actual model passes."
            warn(f"Iris FBCache is disabled with {guard_reason}. {behavior}","fbcache_guard")
        elif self.params["fbcache_cache_branch"]!=GENERATION_DEFAULTS["fbcache_cache_branch"]:
            warn("Iris FBCache always probes the first main block; the U-Net cache-branch setting is unused.","fbcache_branch_unused")

    def begin_step(self,index,identity):
        if identity!=self.identity:self.banks.clear();self.identity=identity
        self.index=index

    @contextmanager
    def frame(self,model,key):
        if not self.enabled:
            yield;return
        if key not in self.banks:
            from core.inference.fbcache import build_fbcache
            remaining=self.total-self.index-int(key[0]==1)
            self.banks[key]=(self.index,build_fbcache(self.params,"Iris-3B",total_steps=remaining,tail_steps=1))
        start,cache=self.banks[key];frame=Frame(cache,self.index-start)
        previous=model.__dict__.get("_iris_fbcache_frame")
        try:
            model._iris_fbcache_frame=frame
            if getattr(model,"_residual_unet_spec",None) is None:
                with frame.native(model):yield
            else:yield
        finally:
            if previous is None:model.__dict__.pop("_iris_fbcache_frame",None)
            else:model._iris_fbcache_frame=previous
