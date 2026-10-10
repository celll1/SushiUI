"""Full native branch ownership, initialization, gradient flow and geometry."""
from copy import deepcopy
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_network_test import models
from core.models.iris_3b.standard_control import IrisStandardControl
from core.models.iris_3b.partition import IrisPartitionInput
from core.training.partition import PartitionBox


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("copy",[False,True])
@pytest.mark.parametrize("region",[False,True])
def test_full_branch_zero_start_independent_updates_and_regions(profile,copy,region):
    torch.manual_seed(271)
    model=models(profile,True)
    base=deepcopy(model.state_dict())
    control=IrisStandardControl(model,input_channels=4,conditioning_channels=5,init_from_base=copy)
    original=control.branch.state_dict()
    if copy:
        for key,value in base.items():assert torch.equal(value,original[key]),key
    else:assert any(not torch.equal(value,original[key]) for key,value in base.items())
    assert not {p.data_ptr() for p in model.parameters()} & {p.data_ptr() for p in control.parameters()}
    assert all(p.requires_grad for name,p in control.named_parameters() if not name.startswith("branch.final_layer."))
    noisy=torch.randn(2,3,16,24);condition=torch.rand(2,4,16,24)
    text=torch.randn(2,8,2,32);time=torch.tensor([150.,725.]);mask=torch.ones(2,8,dtype=torch.long)
    partition=IrisPartitionInput(4,6,PartitionBox(0,2,4,6)) if region else None
    image=noisy[...,8:24] if region else noisy
    arguments=dict(y_mask=mask,partition_input=partition)
    baseline=model(image,time,text,**arguments).x.detach()
    optimizer=torch.optim.AdamW((p for p in control.parameters() if p.requires_grad),lr=.01)
    target=torch.randn_like(baseline)
    for step in range(3):
        optimizer.zero_grad()
        output=model(image,time,text,control_context=control.context(condition,strength=.7),**arguments).x
        if step==0:assert torch.equal(output,baseline)
        else:assert not torch.equal(output,baseline)
        (output-target).square().mean().backward()
        assert all(p.grad is None for p in model.parameters())
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in control.outputs.parameters())
        if step>0:
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in control.branch.blocks.parameters())
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in control.encoder.parameters())
        optimizer.step()
    for key,value in base.items():assert torch.equal(value,model.state_dict()[key]),key
    assert torch.equal(model(image,time,text,**arguments).x,baseline)
    for module in control.branch.modules():assert not module._forward_hooks and not module._forward_pre_hooks
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("offload",[None,"blocking","pinned"])
@pytest.mark.parametrize("policy",["full","selective_layer","selective_op"])
def test_base_checkpoint_replay_matches_uncheckpointed_branch_gradients(profile,policy,offload):
    torch.manual_seed(509)
    model=models(profile,True);control=IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
    with torch.no_grad():
        for layer in control.outputs.values():layer.weight.normal_(std=.03)
    other=deepcopy(model);reference=deepcopy(control)
    model.activation_checkpointing=policy;other.activation_checkpointing="none"
    control.branch.activation_checkpointing=policy
    control.branch._iris_checkpoint_offload=offload
    calls=[]
    handle=control.branch.blocks[0].register_forward_pre_hook(lambda *args:calls.append(1))
    image=torch.randn(2,3,16,24);condition=torch.rand_like(image);text=torch.randn(2,8,2,32)
    time=torch.tensor([100.,800.]);mask=torch.ones(2,8,dtype=torch.long)
    outputs=[]
    for base,network in ((model,control),(other,reference)):
        result=base(image,time,text,y_mask=mask,control_context=network.context(condition,strength=.6)).x
        result.square().mean().backward();outputs.append(result)
    handle.remove()
    assert len(calls)>1
    torch.testing.assert_close(outputs[0],outputs[1],rtol=0,atol=0)
    for (name,p),(other_name,q) in zip(control.named_parameters(),reference.named_parameters()):
        assert name==other_name
        if p.grad is None:assert q.grad is None
        else:torch.testing.assert_close(p.grad,q.grad,rtol=2e-5,atol=2e-7,msg=name)


def test_failed_branch_forward_removes_all_hooks():
    model=models("native",True);control=IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
    image=torch.randn(1,3,16,24)
    with pytest.raises(ValueError):
        model(image,torch.tensor([100.]),torch.randn(1,8,2,32),control_context=control.context(torch.rand_like(image),strength=1.))
    for module in control.branch.modules():assert not module._forward_hooks and not module._forward_pre_hooks


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_standard_artifact_roundtrip_and_incompatible_branch_refusal(profile,tmp_path):
    from core.models.iris_3b.control_artifacts import save_control,load_control,restore_control,inspect_control
    from core.models.iris_3b.control_network import IrisLLLiteControl
    model=models(profile,True)
    network=IrisStandardControl(model,input_channels=4,conditioning_channels=5,init_from_base=True)
    with torch.no_grad():
        for layer in network.outputs.values():layer.weight.normal_(std=.02)
    path=tmp_path/"standard.safetensors"
    save_control(network,model,path,step=3,epoch=1)
    spec=inspect_control(path)
    assert spec["algorithm"]=="image_block_output_standard"
    restored,metadata=load_control(path,model,device="cpu",dtype=torch.float32)
    assert isinstance(restored,IrisStandardControl) and metadata==spec
    for name,value in network.state_dict().items():assert torch.equal(value,restored.state_dict()[name]),name
    lowrank=IrisLLLiteControl(model,input_channels=4,conditioning_channels=5,rank=3)
    before=deepcopy(lowrank.state_dict())
    with pytest.raises(ValueError):restore_control(lowrank,model,path)
    for name,value in before.items():assert torch.equal(value,lowrank.state_dict()[name]),name
    assert not {p.data_ptr() for p in network.parameters()} & {p.data_ptr() for p in restored.parameters()}


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_copied_branch_constructs_on_meta_then_materializes_independent_parameters(profile,monkeypatch):
    from core.models.iris_3b.vendor.models import IrisDiT
    original=IrisDiT.__init__;devices=[]
    model=models(profile,True)
    def initialize(owner,*args,**kwargs):
        original(owner,*args,**kwargs);devices.append({p.device.type for p in owner.parameters()})
    monkeypatch.setattr(IrisDiT,"__init__",initialize)
    control=IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
    assert devices==[{"meta"}]
    assert all(p.device.type=="cpu" for p in control.parameters())
    for key,value in model.state_dict().items():assert torch.equal(value,control.branch.state_dict()[key])
    assert not {p.data_ptr() for p in model.parameters()} & {p.data_ptr() for p in control.branch.parameters()}


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_branch_checkpoint_reduces_nonparameter_saved_tensor_volume(profile):
    torch.manual_seed(743)
    model=models(profile,True);control=IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
    image=torch.randn(2,3,16,24);condition=torch.rand_like(image);text=torch.randn(2,8,2,32)
    time=torch.tensor([150.,825.]);mask=torch.ones(2,8,dtype=torch.long)
    parameters={p.untyped_storage().data_ptr() for p in [*model.parameters(),*control.parameters()]}
    volumes=[]
    for policy in ("none","full"):
        control.zero_grad();control.branch.activation_checkpointing=policy
        saved=[]
        def pack(value):
            if value.untyped_storage().data_ptr() not in parameters:saved.append(value.numel()*value.element_size())
            return value
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda value:value):
            result=model(image,time,text,y_mask=mask,control_context=control.context(condition,strength=.7)).x
            result.square().mean().backward()
        volumes.append(sum(saved))
    assert volumes[1]<volumes[0],volumes


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
def test_meta_copy_preserves_uniform_source_dtype_and_native_artifacts(tmp_path,dtype):
    from core.models.iris_3b.control_artifacts import save_control,load_control
    model=models("native",True).to(dtype=dtype)
    control=IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
    assert {p.dtype for p in control.parameters()}=={dtype}
    for name,value in model.state_dict().items():
        assert control.branch.state_dict()[name].dtype==value.dtype
        assert torch.equal(value,control.branch.state_dict()[name])
    path=tmp_path/"copy.safetensors";save_control(control,model,path,step=0,epoch=0)
    restored,_=load_control(path,model,device="cpu",dtype=dtype)
    for name,value in control.state_dict().items():assert torch.equal(value,restored.state_dict()[name])
    image=torch.randn(1,3,16,24,dtype=dtype);condition=torch.rand_like(image)
    text=torch.randn(1,8,2,32,dtype=dtype);time=torch.tensor([200.],dtype=dtype);mask=torch.ones(1,8,dtype=torch.long)
    baseline=model(image,time,text,y_mask=mask).x
    actual=model(image,time,text,y_mask=mask,control_context=control.context(condition,strength=.5)).x
    assert torch.equal(baseline,actual)


@pytest.mark.parametrize("offload",[None,"blocking","pinned"])
def test_condition_encoder_checkpoint_replay_preserves_fields_and_all_gradients(offload):
    torch.manual_seed(967)
    model=models("native",True)
    control=IrisStandardControl(model,input_channels=4,conditioning_channels=5,init_from_base=True)
    reference=deepcopy(control)
    control.enable_gradient_checkpointing();control.branch._iris_checkpoint_offload=offload
    calls=[];handle=control.encoder.register_forward_pre_hook(lambda *args:calls.append(1))
    images=torch.rand(2,4,16,24);fields=[]
    for network in (control,reference):
        field=network.context(images,strength=.7).field.values
        fields.append(field)
        field.square().mean().backward()
    handle.remove();assert len(calls)>1
    torch.testing.assert_close(fields[0],fields[1],rtol=0,atol=0)
    for (name,p),(other_name,q) in zip(control.encoder.named_parameters(),reference.encoder.named_parameters()):
        assert name==other_name
        torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
    control.disable_gradient_checkpointing()
    assert not control.checkpoint_conditioning and control.branch.activation_checkpointing=="none"


@pytest.mark.parametrize("format",["int8","int8_convrot","fp8","fp8_e5m2"])
@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_packed_base_copy_materializes_independent_native_weights(format,dtype,tmp_path):
    from iris_3b_quantization_test import fixture
    from core.models.iris_3b.quantization import convert_model,materialize_model
    from core.models.iris_3b.control_artifacts import save_control,load_control
    model,_=fixture();model.to(dtype=dtype);assert convert_model(model,format)["converted"]>0
    before={name:value.view(torch.uint8).clone() for name,value in model.state_dict().items()}
    modules={name:id(module) for name,module in model.named_modules()}
    reference=deepcopy(model);materialize_model(reference,dtype)
    control=IrisStandardControl(model,input_channels=4,conditioning_channels=5,init_from_base=True)
    for name,value in reference.state_dict().items():
        assert torch.equal(value,control.branch.state_dict()[name]),name
    assert all(parameter.dtype==dtype for parameter in control.parameters())
    base_storage={value.data_ptr() for value in model.state_dict().values()}
    assert not base_storage & {value.data_ptr() for value in control.state_dict().values()}
    if dtype==torch.float32:
        x=torch.randn(2,3,8,12,requires_grad=True);condition=torch.rand(2,4,8,12)
        time=torch.tensor([150.,700.]);text=torch.randn(2,8,2,32);mask=torch.ones(2,8,dtype=torch.long)
        baseline=model(x,time,text,y_mask=mask).x.detach()
        optimizer=torch.optim.AdamW((p for p in control.parameters() if p.requires_grad),lr=.003)
        for step in range(3):
            optimizer.zero_grad()
            actual=model(x,time,text,y_mask=mask,control_context=control.context(condition,strength=.7)).x
            if step==0:assert torch.equal(actual,baseline)
            actual.square().mean().backward();optimizer.step()
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in control.branch.blocks.parameters())
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    path=tmp_path/"packed-source-control.safetensors"
    save_control(control,model,path,step=3,epoch=1)
    restored,_=load_control(path,model,device="cpu",dtype=dtype)
    for name,value in control.state_dict().items():assert torch.equal(value,restored.state_dict()[name]),name
    for name,value in model.state_dict().items():assert torch.equal(value.view(torch.uint8),before[name]),name
    assert modules=={name:id(module) for name,module in model.named_modules()}
    assert not hasattr(model,"_iris_full_initialization")
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("damage",["unknown_buffer","missing_scale","zero_scale","nonfinite_scale","column_scale","wrong_marker","nonfinite_native"])
def test_copied_packed_base_refuses_malformed_state_without_mutation(damage):
    from iris_3b_quantization_test import fixture
    from core.models.iris_3b.quantization import convert_model
    model,_=fixture();convert_model(model,"int8_convrot" if damage=="wrong_marker" else "int8")
    layer=model.modulation_cores["adaln_img"]
    if damage=="unknown_buffer":layer.register_buffer("foreign",torch.ones(1))
    elif damage=="missing_scale":del layer.weight_scale
    elif damage=="zero_scale":layer.weight_scale.zero_()
    elif damage=="nonfinite_scale":layer.weight_scale[0]=float("inf")
    elif damage=="column_scale":layer.weight_scale=layer.weight_scale[:,None]
    elif damage=="wrong_marker":layer.comfy_quant.zero_()
    else:model.final_layer.linear.bias[0]=float("nan")
    before={name:value.view(torch.uint8).clone() for name,value in model.state_dict().items()}
    with pytest.raises(ValueError):IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
    for name,value in model.state_dict().items():assert torch.equal(value.view(torch.uint8),before[name]),name


@pytest.mark.parametrize("profile",["residual","hybrid"])
@pytest.mark.parametrize("format",["int8","int8_convrot","fp8","fp8_e5m2"])
def test_packed_copy_preserves_saved_unet_topology_and_codecs(profile,format):
    from core.models.iris_3b.quantization import convert_model,materialize_model
    model=models(profile,True);assert convert_model(model,format)["converted"]>0
    before={name:value.view(torch.uint8).clone() for name,value in model.state_dict().items()}
    reference=deepcopy(model);materialize_model(reference,torch.float32)
    control=IrisStandardControl(model,input_channels=3,conditioning_channels=5,init_from_base=True)
    for name,value in reference.state_dict().items():assert torch.equal(value,control.branch.state_dict()[name]),name
    image=torch.randn(2,3,16,24,requires_grad=True);time=torch.tensor([150.,725.])
    text=torch.randn(2,8,2,32);mask=torch.ones(2,8,dtype=torch.long)
    baseline=model(image,time,text,y_mask=mask).x
    actual=model(image,time,text,y_mask=mask,control_context=control.context(torch.rand_like(image),strength=.7)).x
    assert torch.equal(actual,baseline)
    for name,value in model.state_dict().items():assert torch.equal(value.view(torch.uint8),before[name]),name
