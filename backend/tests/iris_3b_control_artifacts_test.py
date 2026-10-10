"""Native Iris control payload identity, atomicity and optimizer continuation."""
from copy import deepcopy
import json
import pytest
import torch
from api.param_defaults import TRAINING_DEFAULTS
from safetensors import safe_open
from safetensors.torch import save_file
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_quantization_test import cpu_only
from iris_3b_control_network_test import models
from core.models.iris_3b.control_network import IrisLLLiteControl
from core.models.iris_3b.control_artifacts import (save_control,load_control,restore_control,METADATA_KEY)


def network_for(model,channels=3,rank=3):
    control=IrisLLLiteControl(model,input_channels=channels,conditioning_channels=5,rank=rank)
    with torch.no_grad():
        for module in control.residuals.values():module.up.weight.normal_(std=.03)
    return control


def inputs(channels,step=0,height=16,width=24):
    generator=torch.Generator().manual_seed(70+step)
    return (torch.randn(1,3,height,width,generator=generator),torch.tensor([400.]),
            torch.randn(1,8,2,32,generator=generator),torch.ones(1,8,dtype=torch.long),
            torch.rand(1,channels,height,width,generator=generator))


def prediction(model,control,data):
    pixels,time,text,mask,condition=data
    return model(pixels,time,text,y_mask=mask,control_context=control.context(condition,strength=.7)).x


def assert_state(actual,expected):
    assert set(actual)==set(expected)
    for name,value in actual.items():assert torch.equal(value.view(torch.uint8),expected[name].view(torch.uint8)),name


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("channels",[3,4])
@pytest.mark.parametrize("dtype",[torch.float32,torch.float16,torch.bfloat16])
def test_artifact_roundtrip_dimensions_outputs_rng_and_base_isolation(tmp_path,profile,channels,dtype):
    model=models(profile,True);control=network_for(model,channels).to(dtype=dtype)
    base=deepcopy(model.state_dict());rng=torch.get_rng_state().clone()
    path=tmp_path/"control.safetensors"
    saved=save_control(control,model,path,step=12,epoch=3)
    assert torch.equal(rng,torch.get_rng_state())
    loaded,spec=load_control(path,model,device="cpu",dtype=torch.float32)
    assert torch.equal(rng,torch.get_rng_state()) and spec==saved
    assert spec["step"]==12 and spec["epoch"]==3 and spec["dimensions"]["input_channels"]==channels
    reference=deepcopy(control).float()
    assert_state(loaded.state_dict(),reference.state_dict())
    data=inputs(channels)
    torch.testing.assert_close(prediction(model,loaded,data),prediction(model,reference,data),rtol=0,atol=0)
    destination=network_for(model,channels)
    resumed=restore_control(destination,model,path)
    assert resumed==spec
    assert_state(destination.state_dict(),reference.state_dict())
    assert_state(model.state_dict(),base)
    assert all(p.grad is None for p in model.parameters())
    assert not any(name.startswith(("blocks.","pixel_blocks.")) for name in loaded.state_dict())


_BAD = ["missing_tensor","extra_tensor","shape","integer","mixed_dtype","nan","inf",
        "foreign","algorithm","version","missing_declaration","duplicate_json","nonfinite_json",
        "bool_dimensions","extra_field","step_bool","epoch_negative","float_base_dimension",
        "target_missing","global_summary","topology"]


@pytest.mark.parametrize("bad",_BAD)
def test_reject_complete_malformed_payload_before_any_live_mutation(tmp_path,bad):
    model=models("native",True);control=network_for(model);path=tmp_path/"source.safetensors"
    save_control(control,model,path,step=2,epoch=1)
    with safe_open(str(path),framework="pt",device="cpu") as handle:
        state={name:handle.get_tensor(name) for name in handle.keys()};metadata=handle.metadata()
    spec=json.loads(metadata[METADATA_KEY]);name=next(iter(state));raw=None
    if bad=="missing_tensor":state.pop(name)
    if bad=="extra_tensor":state["foreign.weight"]=torch.ones(1)
    if bad=="shape":state[name]=state[name].flatten()[:1]
    if bad=="integer":state[name]=state[name].to(torch.int8)
    if bad=="mixed_dtype":state[name]=state[name].bfloat16()
    if bad in ("nan","inf"):state[name].flatten()[0]=float(bad)
    if bad=="foreign":metadata["model_type"]="sdxl"
    if bad=="algorithm":spec["algorithm"]="standard"
    if bad=="version":spec["schema_version"]=2
    if bad=="duplicate_json":raw=json.dumps(spec)[:-1]+',"step":2}'
    if bad=="nonfinite_json":raw=json.dumps(spec).replace('"step": 2','"step": NaN')
    if bad=="bool_dimensions":spec["dimensions"]["rank"]=True
    if bad=="extra_field":spec["unknown"]=1
    if bad=="step_bool":spec["step"]=True
    if bad=="epoch_negative":spec["epoch"]=-1
    if bad=="float_base_dimension":spec["base"]["model"]["in_channels"]=3.0
    if bad=="target_missing":spec["base"]["targets"].pop(next(iter(spec["base"]["targets"])))
    if bad=="global_summary":spec["base"]["global_summary"]={"rank":5}
    if bad=="topology":spec["base"]["topology"]={"method":"residual_delta_unet"}
    metadata[METADATA_KEY]=raw or json.dumps(spec)
    if bad=="missing_declaration":metadata.pop(METADATA_KEY)
    corrupted=tmp_path/"bad.safetensors";save_file(state,str(corrupted),metadata=metadata)
    prior=deepcopy(control.state_dict());base=deepcopy(model.state_dict());rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError):restore_control(control,model,corrupted)
    assert torch.equal(rng,torch.get_rng_state());assert_state(control.state_dict(),prior);assert_state(model.state_dict(),base)
    with pytest.raises(ValueError):load_control(corrupted,model,device="cpu",dtype=torch.float32)
    assert torch.equal(rng,torch.get_rng_state());assert_state(model.state_dict(),base)


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_artifact_optimizer_continuation_uses_control_only_and_exact_counters(tmp_path,profile):
    model=models(profile,True);model.activation_checkpointing="full"
    control=network_for(model,4);optimizer=torch.optim.AdamW(control.parameters(),lr=.01)
    base=deepcopy(model.state_dict())
    def update(network,optim,step):
        optim.zero_grad(set_to_none=True)
        loss=prediction(model,network,inputs(4,step)).square().mean()
        loss.backward();optim.step()
        return loss.detach()
    for step in range(2):update(control,optimizer,step)
    path=tmp_path/"step_2.safetensors";save_control(control,model,path,step=2,epoch=1)
    state=deepcopy(optimizer.state_dict())
    expected=[update(control,optimizer,step) for step in range(2,4)]
    loaded,spec=load_control(path,model,device="cpu",dtype=torch.float32)
    restored=torch.optim.AdamW(loaded.parameters(),lr=.01);restored.load_state_dict(state)
    actual=[update(loaded,restored,step) for step in range(spec["step"],4)]
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert_state(loaded.state_dict(),control.state_dict());assert_state(model.state_dict(),base)
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is not None for p in loaded.parameters())
    for name,module in model.named_modules():assert not module._forward_pre_hooks,name


def test_resume_rejects_rank_change_and_runtime_rejects_configuration_drift(tmp_path):
    model=models("native",True);control=network_for(model);path=tmp_path/"control.safetensors"
    save_control(control,model,path,step=2,epoch=1)
    changed=network_for(model,rank=4);prior=deepcopy(changed.state_dict())
    with pytest.raises(ValueError,match="dimensions"):restore_control(changed,model,path)
    assert_state(changed.state_dict(),prior)
    model.cfg.text_dim+=1
    with pytest.raises(ValueError,match="configuration"):prediction(model,control,inputs(3))


@pytest.mark.parametrize("failure",["nan","save_error","overflow"])
def test_failed_write_or_conversion_preserves_existing_payload_and_live_weights(tmp_path,monkeypatch,failure):
    import core.models.iris_3b.control_artifacts as artifacts
    model=models("native",True);control=network_for(model);path=tmp_path/"control.safetensors"
    save_control(control,model,path,step=2,epoch=1);original=path.read_bytes()
    if failure=="nan":
        with torch.no_grad():next(control.parameters()).flatten()[0]=float("nan")
        with pytest.raises(ValueError):save_control(control,model,path,step=3,epoch=1)
    elif failure=="save_error":
        def fail(state,path,metadata):
            from pathlib import Path
            Path(path).write_bytes(b"partial")
            raise OSError("disk failure")
        monkeypatch.setattr(artifacts,"save_file",fail)
        with pytest.raises(OSError,match="disk"):save_control(control,model,path,step=3,epoch=1)
    else:
        with torch.no_grad():next(control.parameters()).flatten()[0]=1e10
        save_control(control,model,path,step=3,epoch=1);original=path.read_bytes()
        destination=network_for(model).half();prior=deepcopy(destination.state_dict())
        with pytest.raises(ValueError):restore_control(destination,model,path)
        assert_state(destination.state_dict(),prior)
        with pytest.raises(ValueError):load_control(path,model,device="cpu",dtype=torch.float16)
    assert path.read_bytes()==original
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("format",["int8","int8_convrot","fp8","fp8_e5m2"])
def test_control_artifact_and_gradients_on_packed_frozen_base(tmp_path,format):
    from iris_3b_quantization_test import fixture
    from core.models.iris_3b.quantization import convert_model
    model,cfg=fixture();report=convert_model(model,format);assert report["converted"]>0
    base=deepcopy(model.state_dict());control=network_for(model);path=tmp_path/"control.safetensors"
    save_control(control,model,path,step=0,epoch=0)
    restored,spec=load_control(path,model,device="cpu",dtype=torch.float32)
    data=inputs(3,height=8,width=12)
    actual=prediction(model,restored,data);expected=prediction(model,control,data)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    actual.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in restored.parameters())
    assert all(p.grad is None for p in model.parameters());assert_state(model.state_dict(),base)


def test_loaded_weights_own_storage_after_source_file_overwrite(tmp_path):
    model=models("native",True);control=network_for(model);path=tmp_path/"control.safetensors"
    save_control(control,model,path,step=2,epoch=1)
    loaded,spec=load_control(path,model,device="cpu",dtype=torch.float32)
    prior=deepcopy(loaded.state_dict())
    with torch.no_grad():
        for parameter in control.parameters():parameter.add_(.25)
    replacement=tmp_path/"replacement.safetensors"
    save_control(control,model,replacement,step=3,epoch=1)
    path.write_bytes(replacement.read_bytes())
    assert_state(loaded.state_dict(),prior)
    assert not torch.equal(next(loaded.parameters()),next(control.parameters()))


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("channels",[3,4])
@pytest.mark.parametrize("pretrained",[False,True])
def test_native_adapter_creation_optimizer_artifact_prediction_and_metadata_resume(tmp_path,profile,channels,pretrained):
    from types import SimpleNamespace
    from core.training.adapters.iris_3b_control_adapter import Iris3BControlAdapter
    model=models(profile,True);base=deepcopy(model.state_dict())
    trainer=SimpleNamespace(transformer=model,blocks_to_swap=TRAINING_DEFAULTS["blocks_to_swap"],lllite_conditioning_channels=5,lllite_rank=3,weight_dtype=torch.float32,unet_lr=.01)
    adapter=Iris3BControlAdapter(trainer,"lllite",channels)
    path=tmp_path/"misnamed_step_999.safetensors"
    if pretrained:save_control(network_for(model,channels),model,path,step=2,epoch=1)
    control=adapter.create_controlnet(init_from_unet=True,pretrained_path=str(path) if pretrained else None)
    group=adapter.setup_trainable_parameters(control)
    assert group[0]["component"]=="controlnet" and group[0]["lr"]==.01
    assert {id(p) for p in group[0]["params"]}=={id(p) for p in control.parameters()}
    assert not {id(p) for p in group[0]["params"]}&{id(p) for p in model.parameters()}
    optim=torch.optim.AdamW(group)
    data=inputs(channels);pixels,time,text,mask,condition=data
    baseline=model(pixels,time,text,y_mask=mask).x.detach()
    if not pretrained:
        initial=adapter.predict(control,pixels,time,text,condition,y_mask=mask).x
        torch.testing.assert_close(initial,baseline,rtol=0,atol=0)
    for _ in range(2):
        optim.zero_grad(set_to_none=True)
        prediction=adapter.predict(control,pixels,time,text,condition,y_mask=mask).x
        prediction.square().mean().backward();optim.step()
    expected=adapter.predict(control,pixels,time,text,condition,y_mask=mask).x.detach()
    assert not torch.equal(expected,baseline)
    saved=adapter.save_checkpoint(control,2,1,path)
    fresh=adapter.create_controlnet(init_from_unet=False,pretrained_path=None)
    assert adapter.load_checkpoint(fresh,str(path))==2 and adapter.checkpoint_metadata==saved
    torch.testing.assert_close(adapter.predict(fresh,pixels,time,text,condition,y_mask=mask).x,expected,rtol=0,atol=0)
    with pytest.raises(ValueError,match="UNet"):adapter.controlnet_forward(fresh,pixels,time,text,condition)
    assert_state(model.state_dict(),base);assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("bad",["unknown_type","channels","foreign","unfrozen","rank_pretrained","learning_rate","runtime_thaw","integer_condition"])
def test_native_adapter_refuses_wrong_owner_or_contract_before_prediction(tmp_path,bad):
    from types import SimpleNamespace
    from core.training.adapters.iris_3b_control_adapter import Iris3BControlAdapter
    model=models("native",True)
    trainer=SimpleNamespace(transformer=model,blocks_to_swap=TRAINING_DEFAULTS["blocks_to_swap"],lllite_conditioning_channels=5,lllite_rank=3,weight_dtype=torch.float32,unet_lr=.01)
    if bad=="unknown_type":
        with pytest.raises(ValueError,match="control type"):Iris3BControlAdapter(trainer,"unknown",3)
        return
    if bad=="channels":
        with pytest.raises(ValueError):Iris3BControlAdapter(trainer,"lllite",True)
        return
    if bad=="foreign":
        trainer.transformer=torch.nn.Linear(2,2)
        with pytest.raises(ValueError,match="native"):Iris3BControlAdapter(trainer,"lllite",3)
        return
    adapter=Iris3BControlAdapter(trainer,"lllite",3)
    if bad=="unfrozen":
        next(model.parameters()).requires_grad_(True)
        with pytest.raises(ValueError,match="frozen"):adapter.create_controlnet(True,None)
        return
    if bad=="rank_pretrained":
        path=tmp_path/"control.safetensors";save_control(network_for(model,rank=4),model,path,step=1,epoch=0)
        with pytest.raises(ValueError,match="dimensions"):adapter.create_controlnet(True,str(path))
        return
    control=adapter.create_controlnet(True,None)
    if bad=="learning_rate":
        trainer.unet_lr=float("nan")
        with pytest.raises(ValueError,match="learning rate"):adapter.setup_trainable_parameters(control)
    elif bad=="runtime_thaw":
        next(model.parameters()).requires_grad_(True)
        with pytest.raises(ValueError,match="frozen"):adapter.setup_trainable_parameters(control)
        with pytest.raises(ValueError,match="frozen"):adapter.predict(control,*inputs(3)[:3],inputs(3)[4])
    else:
        with pytest.raises(ValueError,match="floating"):adapter.predict(control,*inputs(3)[:3],inputs(3)[4].to(torch.uint8))


@pytest.mark.parametrize("bad",["roundable_high","roundable_negative","nonfinite"])
def test_adapter_rejects_source_values_before_low_precision_conversion(bad):
    from types import SimpleNamespace
    from core.training.adapters.iris_3b_control_adapter import Iris3BControlAdapter
    model=models("native",True)
    trainer=SimpleNamespace(transformer=model,blocks_to_swap=TRAINING_DEFAULTS["blocks_to_swap"],lllite_conditioning_channels=5,lllite_rank=3,weight_dtype=torch.bfloat16,unet_lr=.01)
    adapter=Iris3BControlAdapter(trainer,"lllite",3);control=adapter.create_controlnet(True,None)
    pixels,time,text,mask,condition=inputs(3)
    condition.flatten()[0]={"roundable_high":1.00001,"roundable_negative":-1e-50,"nonfinite":float("nan")}[bad]
    if bad=="roundable_negative":condition=condition.double();condition.flatten()[0]=-1e-50
    with pytest.raises(ValueError,match="finite floating"):
        adapter.predict(control,pixels,time,text,condition,y_mask=mask)


def test_requested_dimensions_reject_before_any_tensor_materialization(tmp_path,monkeypatch):
    import core.models.iris_3b.control_artifacts as artifacts
    model=models("native",True);control=network_for(model);path=tmp_path/"control.safetensors"
    save_control(control,model,path,step=1,epoch=0)
    original=artifacts.safe_open
    class HeaderOnly:
        def __enter__(self):
            self.handle=original(str(path),framework="pt",device="cpu")
            return self
        def __exit__(self,*args):self.handle.__exit__(*args)
        def metadata(self):return self.handle.metadata()
        def get_tensor(self,*args):raise AssertionError("read a mismatched payload")
        def keys(self):raise AssertionError("constructed a mismatched template")
    monkeypatch.setattr(artifacts,"safe_open",lambda *a,**k:HeaderOnly())
    with pytest.raises(ValueError,match="dimensions"):
        load_control(path,model,device="cpu",dtype=torch.float32,dimensions=dict(input_channels=3,conditioning_channels=5,rank=4))


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_adapter_actual_bf16_autocast_updates_and_restoration(tmp_path,profile):
    from types import SimpleNamespace
    from core.training.adapters.iris_3b_control_adapter import Iris3BControlAdapter
    model=models(profile,True).bfloat16();base=deepcopy(model.state_dict())
    trainer=SimpleNamespace(transformer=model,blocks_to_swap=TRAINING_DEFAULTS["blocks_to_swap"],lllite_conditioning_channels=5,lllite_rank=3,weight_dtype=torch.bfloat16,unet_lr=.01)
    adapter=Iris3BControlAdapter(trainer,"lllite",4);control=adapter.create_controlnet(True,None)
    pixels,time,text,mask,condition=inputs(4);original=condition.clone()
    optim=torch.optim.SGD(adapter.setup_trainable_parameters(control))
    for _ in range(2):
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            output=adapter.predict(control,pixels,time,text,condition,y_mask=mask).x
            loss=output.float().square().mean()
        loss.backward();optim.step()
    path=tmp_path/"control.safetensors";adapter.save_checkpoint(control,2,1,path)
    restored=adapter.create_controlnet(True,str(path))
    with torch.autocast("cpu",dtype=torch.bfloat16):
        expected=adapter.predict(control,pixels,time,text,condition,y_mask=mask).x
        actual=adapter.predict(restored,pixels,time,text,condition,y_mask=mask).x
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in control.parameters())
    assert all(p.grad is None for p in model.parameters());assert_state(model.state_dict(),base)
    assert torch.equal(condition,original)


def test_artifact_global_summary_geometry_is_part_of_base_contract(tmp_path):
    from core.models.iris_3b.partition_global import install,declaration
    model=models("native",True)
    install(model,declaration(model,rank=3,summary_tokens=2),dtype=torch.float32)
    model.requires_grad_(False)
    control=network_for(model);path=tmp_path/"control.safetensors"
    save_control(control,model,path,step=1,epoch=0)
    restored,spec=load_control(path,model,device="cpu",dtype=torch.float32)
    torch.testing.assert_close(prediction(model,restored,inputs(3)),prediction(model,control,inputs(3)),rtol=0,atol=0)
    plain=models("native",True)
    with pytest.raises(ValueError,match="configuration"):load_control(path,plain,device="cpu",dtype=torch.float32)
