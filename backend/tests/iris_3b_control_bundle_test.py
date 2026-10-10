"""Multiple native control branches against independent simultaneous injection."""
from copy import deepcopy
from dataclasses import replace
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_network_test import models
from iris_3b_rewiring_test import fixture
from core.models.iris_3b.vendor.text.base import TextEncoding
from core.models.iris_3b.control_network import IrisLLLiteControl,IrisControlBundle,target_projections
from core.models.iris_3b.runtime import sample


class Oracle(nn.Module):
    def __init__(self,base,contexts,profile):
        super().__init__();self.base=base
        object.__setattr__(self,"contexts",contexts)
        self.profile=profile;self.step=0;self.total=0;self.calls=[]
    def __getattr__(self,name):
        try:return super().__getattr__(name)
        except AttributeError:return getattr(super().__getattr__("base"),name)
    def set_step(self,index,total):self.step=index;self.total=total
    def forward(self,x,time,text,**kwargs):
        handles=[]
        full=tuple(v//self.base.cfg.patch_size for v in x.shape[-2:])
        active=[c for c in self.contexts if c.step_range[0]*self.total//1000<=self.step<=c.step_range[1]*self.total//1000]
        self.calls.append((self.step,len(active),x.shape[0]))
        for name,projection in target_projections(self.base).items():
            parts=name.split(".");stream,index=parts[0],int(parts[1])
            coarse=self.profile!="native" and (1<=index<3 if stream=="blocks" else index==1)
            grid=tuple(n//2 for n in full) if coarse else full
            prefix=text.shape[1] if stream=="blocks" and len(parts)==3 else 0
            branches=[]
            for context in active:
                values=context.field.values.repeat(x.shape[0]//context.field.values.shape[0],1,1,1)
                tokens=F.avg_pool2d(values,(values.shape[-2]//grid[0],values.shape[-1]//grid[1])).flatten(2).transpose(1,2)
                branches.append((context.network.residuals[name.replace(".","__")],tokens,
                    context.strength*context.layer_weights.get(name,1.)))
            def inject(module,args,branches=branches,prefix=prefix):
                original=args[0];out=original
                for layer,tokens,weight in branches:
                    if weight==0:continue
                    rows=original[:,prefix:]
                    down=F.linear(rows,layer.down.weight,layer.down.bias)
                    residual=F.linear(F.linear(torch.cat((tokens,down),dim=-1),layer.mid.weight,layer.mid.bias),layer.up.weight,layer.up.bias)
                    out=out+weight*torch.cat((torch.zeros_like(original[:,:prefix]),residual),dim=1)
                return (out,*args[1:])
            handles.append(projection.register_forward_pre_hook(inject))
        try:return self.base(x,time,text,**kwargs)
        finally:
            for handle in handles:handle.remove()


def setup(profile):
    model=models(profile,True).eval();_,cfg,_=fixture();cfg.model=model.cfg
    contexts=[]
    for channels,strength,span in [(3,.8,(0,500)),(4,-.4,(250,1000))]:
        network=IrisLLLiteControl(model,input_channels=channels,conditioning_channels=5,rank=3)
        with torch.no_grad():
            for layer in network.residuals.values():layer.up.weight.normal_(std=.07)
        with torch.no_grad():context=network.context(torch.rand(2,channels,16,24),strength=strength)
        names=list(network.target_widths)
        weights={names[0]:0.,names[-1]:1.7}
        contexts.append(replace(context,layer_weights=weights,step_range=span))
    positive=TextEncoding(torch.randn(2,8,2,32),torch.ones(2,8,dtype=torch.long))
    negative=TextEncoding(torch.randn(1,8,2,32),torch.ones(1,8,dtype=torch.long))
    return model,cfg,tuple(contexts),positive,negative


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
@pytest.mark.parametrize("cfg_scale",[1.,2.5])
@pytest.mark.parametrize("nag",[False,True])
def test_multi_control_windows_weights_cfg_nag_matches_oracle(profile,sampler,cfg_scale,nag):
    model,cfg,contexts,positive,negative=setup(profile)
    oracle=Oracle(deepcopy(model),deepcopy(contexts),profile)
    options=dict(height=16,width=24,steps=4,cfg_scale=cfg_scale,seed=17,device="cpu",sampler=sampler,
        guidance=dict(nag_enable=nag,nag_scale=3.,nag_alpha=.4,nag_sigma_end=.1),
        nag_negative=negative if nag else None,attention_type="native")
    before=deepcopy(model.state_dict())
    expected=sample(oracle,cfg,positive,negative,before_step=oracle.set_step,**options)
    actual=sample(model,cfg,positive,negative,control_context=IrisControlBundle(contexts),**options)
    torch.testing.assert_close(actual,expected,rtol=3e-5,atol=4e-7)
    assert {(step,count) for step,count,batch in oracle.calls}=={(0,1),(1,2),(2,2),(3,1)}
    assert max(batch for step,count,batch in oracle.calls)==2*((2 if cfg_scale>1 else 1)+(1 if nag else 0))
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])
    assert not any(m._forward_pre_hooks for m in model.modules())


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_empty_or_zero_weight_bundle_is_bit_exact_noop(profile):
    model,cfg,contexts,positive,negative=setup(profile)
    options=dict(height=16,width=24,steps=3,cfg_scale=2.,seed=18,device="cpu",sampler="heun")
    plain=sample(model,cfg,positive,negative,**options)
    for entries in [(),tuple(replace(c,strength=0.) for c in contexts),
                    tuple(replace(c,layer_weights={k:0. for k in c.network.target_widths}) for c in contexts)]:
        actual=sample(model,cfg,positive,negative,control_context=IrisControlBundle(entries),**options)
        assert torch.equal(plain,actual)


@pytest.mark.parametrize("bad",[dict(layer_weights={"IN00":1.}),dict(layer_weights={"bad":False}),
    dict(step_range=(800,200)),dict(step_range=(0.,1000)),dict(step_range=(0,1001)),
    dict(strength=1e308,layer_weights={"blocks.0.qkv":1e308})])
def test_invalid_bundle_refuses_before_sampling_rng(bad):
    model,cfg,contexts,positive,negative=setup("native")
    context=replace(contexts[0],**bad);rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        sample(model,cfg,positive,negative,height=16,width=24,steps=3,cfg_scale=2.,seed=18,device="cpu",
            sampler="heun",control_context=IrisControlBundle((context,)))
    assert torch.equal(rng,torch.get_rng_state())
    assert not any(m._forward_pre_hooks for m in model.modules())
