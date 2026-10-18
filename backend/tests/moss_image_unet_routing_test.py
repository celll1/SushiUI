"""Resolution-aware MOSS routing against an independent joint-stream execution port."""
from types import SimpleNamespace
from copy import deepcopy
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image import training_depth as depth
from core.models.moss_image.partition import execute,training_plan,Coordinates,coarse_coordinates
from core.models.moss_image.repa import capture,record
from moss_image_partition_test import owner
from moss_image_unet_stochastic_test import body,PROFILES


def options(kind,span,blocks=4):
    start,end,tap=(0,2,2) if span=='down' else (1,blocks,0)
    return dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=start,tread_end_block=end,
        block_skip_rate=.25 if kind=='combined' else 0.,block_skip_protect_start=tap,block_skip_protect_end=tap+1,
        repa_enable=True,repa_align_depth=tap)


def grids(profile,height,width,ratio):
    up,down=ratio;h,w=height*up//down,width*up//down
    if profile=='nested':return [(h,w),(h//2,w//2),(h//4,w//4)]
    return [(h,w),(h//2,w if profile=='anisotropic' else w//2)]


def oracle_port(value,hidden,rope,modulation,height,width,skip_layers,*,control=None,control_features=None,control_strength=1.,attention_context=None,repa_sample=0,partition=None):
    from core.rewiring.runtime import run_rewired_stream
    spec=value._residual_unet_spec;count=height*width;prefix=hidden.shape[1]-count;text_rope=rope[:,count:]
    plans=value._oracle_routing;config=value._oracle_options;dropped=value._oracle_dropped;eligible=value._oracle_eligible
    def coarse(context,states,h,w,p):
        coordinates=coarse_coordinates(partition,height,width,h,w)
        return torch.cat((value.rope(h,w,prefix,states.device,**({} if coordinates is None else dict(partition=coordinates))).to(states.dtype)[:,:h*w],text_rope),1)
    def layer(index,states,current,prefix=prefix,height=height,width=width):
        if dropped[index]:return states
        native=torch.cat((states[:,prefix:],states[:,:prefix]),1);full=native
        kept=plans[(height,width)] if config['tread_start_block']<=index<config['tread_end_block'] else None
        indices=None
        if kept is not None:
            indices=torch.cat((kept,torch.arange(height*width,native.shape[1])))
            native=native[:,indices];current=current[:,indices]
        value._oracle_calls.append((index,native.shape[1]))
        result=value.layers[index](native,current,modulation)
        if index in eligible and config['block_skip_rate']:result=native+(result-native)/(1-config['block_skip_rate'])
        if indices is not None:result=full.clone().index_copy(1,indices,result)
        if not config['tread_start_block']<=index<config['tread_end_block']:record(value,repa_sample,index,result,height,width)
        return torch.cat((result[:,height*width:],result[:,:height*width]),1)
    transported=torch.cat((hidden[:,count:],hidden[:,:count]),1)
    common=dict(preservation=getattr(value,'rewiring_preservation',None),owner=value,context_image_first=True,context_sequence_axis=1)
    if spec['method']=='hybrid_unet_ssdit':
        result=value.rewiring_modules.forward_stream(transported,'main',height,width,prefix,rope,layer,coarse,checkpoint_modules=False,**common)
    else:result=run_rewired_stream(transported,spec,'main',height,width,prefix,rope,layer,coarse,**common)
    return torch.cat((result[:,prefix:],result[:,:prefix]),1)


def independent(value,states,times,text,mask,plan,profile,ratio,config,summary):
    output=torch.zeros_like(states,dtype=torch.float32);features=None;value._oracle_options=config;value._oracle_calls=[]
    excluded=set(range(config['tread_start_block'],config['tread_end_block']))
    eligible=[i for i in range(len(value.layers)) if not config['block_skip_protect_start']<=i<config['block_skip_protect_end'] and i not in excluded]
    value._oracle_eligible=set(eligible)
    for region in plan.regions:
        sizes=grids(profile,region.input.height,region.input.width,ratio)
        dropped=[False]*len(value.layers)
        if config['block_skip_rate']:
            for i,draw in zip(eligible,torch.rand(len(eligible))):dropped[i]=bool(draw<config['block_skip_rate'])
        value._oracle_dropped=dropped
        value._oracle_routing={(h,w):torch.randperm(h*w)[:max(1,h*w-int(round(h*w*.5)))].sort().values if h*w>1 else None for h,w in sizes}
        window,core,local=region.input,region.core,region.core_in_input
        with capture(value,len(states),True) as tap:
            pred=value(states[...,window.top:window.bottom,window.left:window.right],times,text,mask,
                partition=Coordinates(plan.full_height,plan.full_width,window),**(dict(full_canvas=states) if summary else {})).sample.float()
        crop=pred[...,local.top:local.bottom,local.left:local.right]
        output=output+F.pad(crop,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
        h,w=tap.grid;y=lambda n:n*h//window.height;x=lambda n:n*w//window.width
        grid=value._repa_tap_out.reshape(len(states),h,w,-1).movedim(-1,1);value._repa_tap_out=None
        crop=grid[...,y(local.top):y(local.bottom),x(local.left):x(local.right)]
        padded=F.pad(crop,(x(core.left),x(plan.full_width)-x(core.right),y(core.top),y(plan.full_height)-y(core.bottom)))
        features=padded if features is None else features+padded
    return output,features.flatten(2).transpose(1,2)


@pytest.mark.parametrize('profile',PROFILES)
@pytest.mark.parametrize('kind',['tread','combined'])
@pytest.mark.parametrize('span',['down','up'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('partitioned',[False,True])
def test_cross_resolution_routing_all_gradients_rotary_text_and_rng(monkeypatch,profile,kind,span,dtype,checkpointing,partitioned,*,ratio=None,shape=(8,12),summary=True):
    from core.training.partition import PartitionBox
    import core.models.moss_image.residual_unet as runtime
    ratio=ratio or ((2,1) if profile.startswith('parent') else (1,1))
    torch.manual_seed(83);value=body(profile,summary,dtype)
    reference=body('hybrid' if profile in ('hybrid_cpu','hybrid_recompute') else profile,summary,dtype)
    reference.load_state_dict(value.state_dict());value.gradient_checkpointing=checkpointing
    config=options(kind,span,len(value.layers));tap=config['repa_align_depth']
    value._repa_tap_depth=tap;reference._repa_tap_depth=tap
    trainer=owner(value,dict(config,dit_partition_training_enabled=partitioned,dit_partition_fixed_count=4,dit_partition_halo_tokens=1))
    states=torch.randn(2,8,*shape,dtype=dtype,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,dtype=dtype,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[v.detach().clone().requires_grad_() for v in (states,times,text)]
    if partitioned:plan=training_plan(trainer,states)
    else:
        box=PartitionBox(0,0,*shape);plan=SimpleNamespace(full_height=shape[0],full_width=shape[1],regions=[SimpleNamespace(input=box,core=box,core_in_input=box)])
    calls=[];hooks=[layer.register_forward_pre_hook(lambda module,args,i=i:calls.append((i,args[0].shape[1]))) for i,layer in enumerate(value.layers)]
    before=torch.get_rng_state()
    try:
        with depth.training_forward(trainer),capture(value,2,True):actual=execute(trainer,states,times,text,mask) if partitioned else value(states,times,text,mask).sample.float()
    finally:
        for hook in hooks:hook.remove()
    features=value._repa_tap_out;value._repa_tap_out=None;after=torch.get_rng_state()
    objective=lambda pred,feat:pred.float().square().mean()+feat.float().square().mean()*.01
    objective(actual,features).backward()
    assert torch.equal(after,torch.get_rng_state()) and depth._ACTIVE.get() is None
    monkeypatch.setattr(runtime,'run_joint',oracle_port);torch.set_rng_state(before)
    expected,wanted=independent(reference,*others,mask,plan,profile,ratio,config,summary)
    assert torch.equal(after,torch.get_rng_state())
    objective(expected,wanted).backward()
    atol=.003 if dtype==torch.bfloat16 else 4e-6;rtol=.04 if dtype==torch.bfloat16 else 3e-4
    torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol);torch.testing.assert_close(features,wanted,atol=atol,rtol=rtol)
    assert set(calls)==set(reference._oracle_calls)
    for left,right in zip((states,times,text),others):torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol)
    for (name,left),(key,right) in zip(value.named_parameters(),reference.named_parameters()):
        assert name==key and (left.grad is None)==(right.grad is None),name
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol,msg=name)
    if partitioned:assert len(trainer._moss_partition_last_receipt['routing_grids'])==4
