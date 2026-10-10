"""Explicit Iris image-attention control versus independently hooked native projections."""
from copy import deepcopy
from dataclasses import asdict
import pytest
import torch
import torch.nn.functional as F
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_rewiring_test import fixture
from core.models.iris_3b.control_network import IrisLLLiteControl,target_projections
from core.models.iris_3b.residual_unet import restore_topology,streams,stream_widths
from core.rewiring.hybrid_spec import default_hybrid_spec
from core.rewiring.spec import build_spec
from core.models.iris_3b.partition import IrisPartitionInput
from core.training.partition import PartitionBox


def models(profile,gqa):
    model,cfg,spec=fixture()
    if not gqa:
        from core.models.iris_3b.vendor.models import IrisDiT
        cfg.model.num_kv_heads=None
        spec=build_spec("iris_3b",streams(cfg.model),spec["regions"],asdict(cfg.model))
        model=IrisDiT(cfg.model)
        torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    if profile!="native":restore_topology(model,spec if profile=="residual" else default_hybrid_spec(spec,stream_widths(cfg.model)))
    model.requires_grad_(False)
    return model


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("gqa",[False,True])
@pytest.mark.parametrize("policy",["none","full","selective_layer","selective_op"])
@pytest.mark.parametrize("region",[False,True])
def test_native_projection_control_output_all_gradients_and_replay(profile,gqa,policy,region):
    torch.manual_seed(41)
    model=models(profile,gqa);model.activation_checkpointing=policy
    network=IrisLLLiteControl(model,input_channels=4,conditioning_channels=5,rank=3)
    with torch.no_grad():
        for module in network.residuals.values():module.up.weight.normal_(std=.03)
    reference=deepcopy(model);reference.activation_checkpointing="none";other=deepcopy(network)
    pixels=torch.randn(2,3,16,24,requires_grad=True);image= pixels[...,8:24] if region else pixels
    condition=torch.rand(2,4,16,24,requires_grad=True);text=torch.randn(2,8,2,32,requires_grad=True)
    time=torch.tensor([200.,700.]);mask=torch.ones(2,8,dtype=torch.long)
    box=PartitionBox(0,2,4,6) if region else None
    partition=IrisPartitionInput(4,6,box) if region else None
    context=network.context(condition,strength=.7)
    ref_pixels=pixels.detach().clone().requires_grad_();ref_condition=condition.detach().clone().requires_grad_()
    ref_text=text.detach().clone().requires_grad_()
    field=other.encoder(ref_condition).values
    field=field[...,8:24] if region else field
    full_grid=(4,4) if region else (4,6)
    handles=[];seen=[]
    for name,projection in target_projections(reference).items():
        parts=name.split(".");stream,index=parts[0],int(parts[1])
        coarse=profile!="native" and (1<=index<3 if stream=="blocks" else index==1)
        grid=tuple(n//2 for n in full_grid) if coarse else full_grid
        tokens=F.avg_pool2d(field,(field.shape[-2]//grid[0],field.shape[-1]//grid[1])).flatten(2).transpose(1,2)
        prefix=8 if stream=="blocks" and len(parts)==3 else 0
        layer=other.residuals[name.replace(".","__")]
        def inject(module,args,layer=layer,tokens=tokens,prefix=prefix,name=name):
            x=args[0];rows=x[:,prefix:]
            down=F.linear(rows,layer.down.weight,layer.down.bias)
            residual=F.linear(F.linear(torch.cat((tokens,down),dim=-1),layer.mid.weight,layer.mid.bias),layer.up.weight,layer.up.bias)
            delta=torch.cat((torch.zeros_like(x[:,:prefix]),residual),dim=1)
            seen.append((name,prefix,tuple(tokens.shape)))
            return (x+.7*delta,)
        handles.append(projection.register_forward_pre_hook(inject))
    try:
        expected=reference(ref_pixels[...,8:24] if region else ref_pixels,time,ref_text,y_mask=mask,partition_input=partition).x
        actual=model(image,time,text,y_mask=mask,partition_input=partition,control_context=context).x
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-7)
        actual.square().mean().backward();expected.square().mean().backward()
    finally:
        for handle in handles:handle.remove()
    for a,b in ((pixels.grad,ref_pixels.grad),(condition.grad,ref_condition.grad),(text.grad,ref_text.grad)):
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-7)
    for (name,a),(other_name,b) in zip(network.named_parameters(),other.named_parameters()):
        assert name==other_name and a.grad is not None and b.grad is not None,name
        torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-7,msg=name)
    assert all(p.grad is None for p in model.parameters())
    assert all(not module._forward_pre_hooks for module in target_projections(model).values())
    assert any(name.startswith("pixel_blocks") for name,_,_ in seen)
    assert not any("_y" in name or "y_embedder" in name for name,_,_ in seen)


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_control_zero_init_strength_selection_and_uncontrolled_reuse(profile):
    model=models(profile,True)
    network=IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3)
    pixels=torch.randn(2,3,16,24);time=torch.tensor([200.,700.]);text=torch.randn(2,8,2,32);mask=torch.ones(2,8,dtype=torch.long)
    condition=torch.rand(2,3,16,24);snapshot=deepcopy(model.state_dict())
    baseline=model(pixels,time,text,y_mask=mask).x.detach()
    assert torch.equal(model(pixels,time,text,y_mask=mask,control_context=network.context(condition,strength=1.)).x,baseline)
    with torch.no_grad():
        for module in network.residuals.values():module.up.weight.normal_(std=.03)
    assert torch.equal(model(pixels,time,text,y_mask=mask,control_context=network.context(condition,strength=0.)).x,baseline)
    original=network.context(condition,strength=1.);selected=original.select(torch.tensor([1]))
    full=model(pixels,time,text,y_mask=mask,control_context=original).x
    single=model(pixels[1:],time[1:],text[1:],y_mask=mask[1:],control_context=selected).x
    torch.testing.assert_close(single,full[1:],rtol=1e-5,atol=2e-7)
    assert not torch.equal(full,baseline)
    assert torch.equal(model(pixels,time,text,y_mask=mask).x,baseline)
    for key,value in snapshot.items():assert torch.equal(value,model.state_dict()[key])


def test_control_exception_and_backward_do_not_leave_projection_hooks():
    model=models("native",True);network=IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3)
    context=network.context(torch.rand(1,3,16,24),strength=1.)
    original=model.blocks[0].forward
    def fail(*args):
        original(*args)
        raise RuntimeError("cancelled")
    model.blocks[0].forward=fail
    with pytest.raises(RuntimeError,match="cancelled"):
        model(torch.randn(1,3,16,24),torch.tensor([200.]),torch.randn(1,8,2,32),y_mask=torch.ones(1,8,dtype=torch.long),control_context=context)
    assert all(not module._forward_pre_hooks for module in target_projections(model).values())


@pytest.mark.parametrize("bad",["context","batch","patch","strength","canvas","folded","unbound_region"])
def test_bad_control_context_refuses_before_projection(bad):
    from dataclasses import replace
    model=models("native",True);network=IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3)
    context=network.context(torch.rand(1,3,16,24),strength=1.)
    if bad=="context":context=object()
    if bad=="batch":context=network.context(torch.rand(2,3,16,24),strength=1.)
    if bad=="patch":network.patch_size=2
    if bad=="strength":context=replace(context,strength=float("nan"))
    if bad=="canvas":context=network.context(torch.rand(1,3,16,16),strength=1.)
    if bad=="unbound_region":context=replace(context,box=PartitionBox(0,0,4,6))
    kwargs={"blockskip_config":{"blockskip_front":4,"blockskip_back":0}} if bad=="folded" else {}
    with pytest.raises(ValueError,match="Iris (control|folded)"):
        model(torch.randn(1,3,16,24),torch.tensor([200.]),torch.randn(1,8,2,32),y_mask=torch.ones(1,8,dtype=torch.long),control_context=context,**kwargs)
    assert all(not module._forward_pre_hooks for module in target_projections(model).values())


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("gqa",[False,True])
def test_control_and_model_local_attention_routing_compose(profile,gqa):
    from core.models.iris_3b.attention import attention_backend
    model=models(profile,gqa);model.activation_checkpointing="full"
    network=IrisLLLiteControl(model,input_channels=3,conditioning_channels=5,rank=3)
    with torch.no_grad():
        for module in network.residuals.values():module.up.weight.normal_(std=.03)
    reference=deepcopy(model);other=deepcopy(network)
    pixels=torch.randn(1,3,16,24);time=torch.tensor([400.]);text=torch.randn(1,8,2,32);mask=torch.ones(1,8,dtype=torch.long)
    condition=torch.rand(1,3,16,24,requires_grad=True);ref_condition=condition.detach().clone().requires_grad_()
    expected=reference(pixels,time,text,y_mask=mask,control_context=other.context(ref_condition,strength=1.)).x
    before={name:module.__dict__.get("forward") for name,module in model.named_modules()}
    with attention_backend(model,"native"):
        actual=model(pixels,time,text,y_mask=mask,control_context=network.context(condition,strength=1.)).x
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(condition.grad,ref_condition.grad,rtol=0,atol=0)
    for (name,a),(other_name,b) in zip(network.named_parameters(),other.named_parameters()):
        assert name==other_name and a.grad is not None and b.grad is not None,name
        torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
    assert all(module.__dict__.get("forward") is before[name] for name,module in model.named_modules())
    assert all(not module._forward_pre_hooks for module in target_projections(model).values())
