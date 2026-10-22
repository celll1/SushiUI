"""CPU replacement kernels execute the real frozen autograd nodes and MOSS wiring."""
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from core.models.common.convrot_int8_linear import ConvRotInt8Linear


def cpu_backend(monkeypatch):
    from ming_image_01_block_offload_test import cpu_transfers
    from core.models.common import quantized_frozen_training as shared
    from core.models.moss_image import convrot_training as policy
    import comfy_kitchen
    cpu_transfers(monkeypatch)
    def decode(child,dtype):
        code={torch.float32:0,torch.float16:1,torch.bfloat16:2}[dtype]
        return torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(child.weight,child.weight_scale.reshape(-1,1),256,code)
    def kernel(x,weight,scale,*,bias=None,out_dtype=None,**kwargs):
        dtype=out_dtype or x.dtype;code={torch.float32:0,torch.float16:1,torch.bfloat16:2}[dtype]
        w=torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(weight,scale.reshape(-1,1),256,code)
        return F.linear(x.to(dtype),w,None if bias is None else bias.to(dtype))+.03125
    monkeypatch.setattr(comfy_kitchen,'int8_linear',kernel)
    def dispatch(child,x):
        args=(x,child.weight,child.weight_scale,child.bias)
        group,path=child.convrot_groupsize,child._frozen_training_path
        if child._frozen_training_prefetch_backward:
            return shared.ConvRotPrefetchBackwardLinearFn.apply(*args,group,path,child._frozen_training_prefetch_cache)
        if child._frozen_training_cached_backward:
            return shared.ConvRotCachedBackwardLinearFn.apply(*args,child._frozen_training_backward_weight,group,path)
        return shared.ConvRotFrozenLinearFn.apply(*args,group,path)
    monkeypatch.setattr(shared,'maybe_frozen_fused_forward',dispatch)
    def cached(model,*,dtype,**kwargs):
        count=size=0
        for path,child in model.named_modules():
            if type(child) is not ConvRotInt8Linear:continue
            value=decode(child,dtype)
            child.register_buffer('_frozen_training_backward_weight',value,persistent=False)
            child._frozen_training_fused=True;child._frozen_training_cached_backward=True;child._frozen_training_path=path
            count+=1;size+=value.numel()*value.element_size()
        return count,size
    monkeypatch.setattr(shared,'enable_frozen_training_cached_backward',cached)
    class Cache:
        def __init__(self,model,dtype,blocks,depth,groups):
            self.dtype=dtype;self.limit=blocks;self.depth=depth;self.live=[];self.weights={};self.peak=0;self.syncs=0
            self.stream=SimpleNamespace(synchronize=lambda:setattr(self,'syncs',self.syncs+1))
            mapping=shared.convrot_block_paths(model,groups)
            self.children={path:child for path,child in model.named_modules() if type(child) is ConvRotInt8Linear}
            self.mapping=mapping;self.blocks={}
            for path,child in self.children.items():
                block=mapping.get(path)
                if block is None:self.weights[path]=decode(child,dtype)
                else:self.blocks.setdefault(block,[]).append(path)
            sizes=[sum(self.children[p].weight.numel()*2 for p in paths) for paths in self.blocks.values()]
            self.resident_limit_bytes=sum(v.numel()*v.element_size() for v in self.weights.values())+sum(sorted(sizes,reverse=True)[:blocks])
        def schedule(self,block):
            if block not in self.blocks or block in self.live:return
            for path in self.blocks[block]:self.weights[path]=decode(self.children[path],self.dtype)
            self.live.append(block);self.peak=max(self.peak,len(self.live))
        def acquire(self,path,device,dtype):
            assert torch.device(device).type=='cpu' and dtype==self.dtype
            block=self.mapping.get(path)
            if block is None:return self.weights[path]
            keep={block,*range(block-1,block-1-self.depth,-1)}
            for old in self.live[:]:
                if old not in keep:
                    for p in self.blocks[old]:self.weights.pop(p,None)
                    self.live.remove(old)
            self.schedule(block)
            for future in range(block-1,block-1-self.depth,-1):self.schedule(future)
            assert len(self.live)<=self.limit
            return self.weights[path]
    caches=[]
    def prefetch(model,*,dtype,cache_blocks,prefetch_depth,block_groups,**kwargs):
        cache=Cache(model,dtype,cache_blocks,prefetch_depth,block_groups);caches.append(cache)
        for path,child in cache.children.items():
            child._frozen_training_fused=True;child._frozen_training_prefetch_backward=True
            child._frozen_training_prefetch_cache=cache;child._frozen_training_path=path
        return len(cache.children),cache.resident_limit_bytes,cache
    monkeypatch.setattr(shared,'enable_frozen_training_prefetch_backward',prefetch)
    original=policy.configure_training
    def configure(trainer):
        device=trainer.device;trainer.device=torch.device('cuda')
        try:return original(trainer)
        finally:trainer.device=device
    monkeypatch.setattr(policy,'configure_training',configure)
    return caches
