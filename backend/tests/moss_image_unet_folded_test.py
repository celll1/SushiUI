"""U-Net folded teacher values and independent identity-joint surrogate gradients."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image import training_depth as depth,repa
from core.models.moss_image.partition import execute,training_plan,Coordinates
from core.models.moss_image.repa import capture
from moss_image_partition_test import owner
from moss_image_unet_stochastic_test import body,PROFILES


def options(front=1,back=1):
    return dict(blockskip_enable=True,blockskip_front=front,blockskip_back=back,repa_enable=True,repa_align_depth=front)


def freeze(value,front,back):
    for i,layer in enumerate(value.layers):layer.requires_grad_(front<=i<len(value.layers)-back)


def independent(value,states,times,text,mask,plan,summary,front,back):
    output=torch.zeros_like(states,dtype=torch.float32);features=None
    gradient_fold=bool((front or back) and torch.is_grad_enabled())
    for region in plan.regions:
        window,core,local=region.input,region.core,region.core_in_input
        args=(states[...,window.top:window.bottom,window.left:window.right],times,text,mask)
        kwargs=dict(partition=Coordinates(plan.full_height,plan.full_width,window),**(dict(full_canvas=states) if summary else {}))
        teacher=None
        if gradient_fold:
            token=repa._ACTIVE.set(None)
            try:
                with torch.no_grad():teacher=value(*args,**kwargs).sample.float()
            finally:repa._ACTIVE.reset(token)
        originals=[layer.forward for layer in value.layers]
        def wrapped(index):
            original=originals[index]
            def forward(hidden,*args,**kwargs):
                with torch.no_grad():local=original(hidden,*args,**kwargs)
                return local+(hidden-hidden.detach())
            return forward
        for i,layer in enumerate(value.layers):
            if gradient_fold and (i<front or i>=len(value.layers)-back):layer.forward=wrapped(i)
        try:
            with capture(value,len(states),True) as tap:surrogate=value(*args,**kwargs).sample.float()
            pred=surrogate if teacher is None else teacher+(surrogate-surrogate.detach())
            crop=pred[...,local.top:local.bottom,local.left:local.right]
            output=output+F.pad(crop,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom))
            h,w=tap.grid;y=lambda n:n*h//window.height;x=lambda n:n*w//window.width
            grid=value._repa_tap_out.reshape(len(states),h,w,-1).movedim(-1,1);value._repa_tap_out=None
            crop=grid[...,y(local.top):y(local.bottom),x(local.left):x(local.right)]
            padded=F.pad(crop,(x(core.left),x(plan.full_width)-x(core.right),y(core.top),y(plan.full_height)-y(core.bottom)))
            features=padded if features is None else features+padded
        finally:
            for layer,original in zip(value.layers,originals):layer.forward=original
    return output,features.flatten(2).transpose(1,2)


@pytest.mark.parametrize('profile',PROFILES)
@pytest.mark.parametrize('front,back',[(1,1),(0,0)])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('partitioned',[False,True])
def test_dense_teacher_independent_surrogate_all_gradients_rng_and_repa(profile,front,back,dtype,checkpointing,partitioned,*,summary=True,shape=(8,12)):
    from core.training.partition import PartitionBox
    torch.manual_seed(89)
    value=body(profile,summary,dtype);reference=body('hybrid' if profile in ('hybrid_cpu','hybrid_recompute') else profile,summary,dtype)
    reference.load_state_dict(value.state_dict());value.gradient_checkpointing=checkpointing
    for item in (value,reference):freeze(item,front,back);item._repa_tap_depth=front
    config=options(front,back);trainer=owner(value,dict(config,dit_partition_training_enabled=partitioned,dit_partition_fixed_count=4,dit_partition_halo_tokens=1))
    states=torch.randn(2,8,*shape,dtype=dtype,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,dtype=dtype,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[v.detach().clone().requires_grad_() for v in (states,times,text)]
    if partitioned:plan=training_plan(trainer,states)
    else:
        box=PartitionBox(0,0,*shape);plan=SimpleNamespace(full_height=shape[0],full_width=shape[1],regions=[SimpleNamespace(input=box,core=box,core_in_input=box)])
    calls=[];hooks=[layer.register_forward_pre_hook(lambda module,args,i=i:calls.append((i,torch.is_grad_enabled()))) for i,layer in enumerate(value.layers)]
    before=torch.get_rng_state()
    try:
        with depth.training_forward(trainer),capture(value,2,True):actual=execute(trainer,states,times,text,mask) if partitioned else value(states,times,text,mask).sample.float()
    finally:
        for hook in hooks:hook.remove()
    features=value._repa_tap_out;value._repa_tap_out=None;after=torch.get_rng_state()
    objective=lambda pred,feature:pred.float().square().mean()+feature.float().square().mean()*.01
    objective(actual,features).backward()
    assert torch.equal(after,torch.get_rng_state()) and depth._ACTIVE.get() is None and not depth.fold_base_active(value)
    torch.set_rng_state(before)
    expected,wanted=independent(reference,*others,mask,plan,summary,front,back)
    assert torch.equal(after,torch.get_rng_state());objective(expected,wanted).backward()
    atol=.003 if dtype==torch.bfloat16 else 4e-6;rtol=.04 if dtype==torch.bfloat16 else 3e-4
    torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol);torch.testing.assert_close(features,wanted,atol=atol,rtol=rtol)
    for left,right in zip((states,times,text),others):torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol)
    for (name,left),(key,right) in zip(value.named_parameters(),reference.named_parameters()):
        assert name==key and (left.grad is None)==(right.grad is None),name
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol,msg=name)
    assert all(not active for i,active in calls if i<front or i>=len(value.layers)-back)
    assert any(active for i,active in calls if front<=i<len(value.layers)-back)
    if partitioned:assert len(trainer._moss_partition_last_receipt['depth_regions'])==4
