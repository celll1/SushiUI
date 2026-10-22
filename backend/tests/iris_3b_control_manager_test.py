"""Native control header discovery, architecture-bound loading and manager lifecycle."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_network_test import models
from core.models.iris_3b.control_network import IrisLLLiteControl,target_projections
from core.models.iris_3b.control_artifacts import save_control,inspect_control,METADATA_KEY
from core.extensions.controlnet_manager import ControlNetManager


def artifact(tmp_path,profile="native",channels=3,dtype=torch.float32):
    model=models(profile,True).eval()
    network=IrisLLLiteControl(model,input_channels=channels,conditioning_channels=5,rank=3).to(dtype=dtype)
    with torch.no_grad():
        for layer in network.residuals.values():layer.up.weight.normal_(std=.03)
    path=tmp_path/"iris_control.safetensors"
    spec=save_control(network,model,path,step=2,epoch=1)
    return model,network,path,spec


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("channels",[3,4])
@pytest.mark.parametrize("dtype",[torch.float32,torch.float16,torch.bfloat16])
def test_native_header_inventory_and_manager_load_without_cuda(tmp_path,profile,channels,dtype):
    model,network,path,spec=artifact(tmp_path,profile,channels,dtype)
    manager=ControlNetManager(str(tmp_path));rng=torch.get_rng_state().clone();base=deepcopy(model.state_dict())
    assert inspect_control(path)==spec
    assert manager._is_valid_controlnet_file(path)
    assert manager.is_iris_control_model(path.name) and manager.is_lllite_model(path.name)
    assert set(manager.get_controlnet_layers(path.name))==set(target_projections(model))
    assert path.name in manager.get_available_controlnets(force_rescan=True)
    loaded=manager.load_iris_control(path.name,model,device="cpu",dtype=dtype)
    assert loaded is manager.load_iris_control(path.name,model,device="cpu",dtype=dtype)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    for key,value in network.state_dict().items():assert torch.equal(value,loaded.state_dict()[key]),key
    assert torch.equal(rng,torch.get_rng_state())
    for key,value in base.items():assert torch.equal(value,model.state_dict()[key])
    assert not manager.loaded_controlnets and not manager.loaded_lllites
    with pytest.raises(ValueError,match="compatible Iris base"):
        manager.load_controlnet(path.name,device="cpu",dtype=dtype,is_lllite=True)
    assert manager.loaded_iris_controls[path.name]["module"] is loaded
    manager.unload_controlnet(path.name)
    assert not manager.loaded_iris_controls
    manager.load_iris_control(path.name,model,device="cpu",dtype=dtype);manager.unload_all()
    assert not manager.loaded_iris_controls
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("bad",["names","shape","dtype","mixed","metadata","base","targets","dimensions","duplicate","type"])
def test_native_inventory_rejects_malformed_header_contract(tmp_path,bad):
    model,network,path,spec=artifact(tmp_path)
    values=load_file(str(path))
    with safe_open(str(path),framework="pt") as handle:metadata=dict(handle.metadata())
    if bad=="names":values.pop(next(iter(values)))
    if bad=="shape":
        key=next(iter(values));values[key]=values[key].flatten()[:1]
    if bad=="dtype":
        key=next(iter(values));values[key]=values[key].to(torch.int8)
    if bad=="mixed":
        key=next(iter(values));values[key]=values[key].half()
    if bad=="metadata":spec["unexpected"]=1
    if bad=="base":spec["base"]["model"]["hidden_dim"]=999
    if bad=="targets":spec["base"]["targets"][next(iter(spec["base"]["targets"]))]+=1
    if bad=="dimensions":spec["dimensions"]["input_channels"]=True
    if bad=="type":metadata["model_type"]="sdxl"
    metadata[METADATA_KEY]=json.dumps(spec)
    if bad=="duplicate":metadata[METADATA_KEY]=metadata[METADATA_KEY].replace('"step": 2','"step": 2, "step": 3')
    save_file(values,str(path),metadata=metadata)
    manager=ControlNetManager(str(tmp_path));rng=torch.get_rng_state().clone()
    with pytest.raises(Exception):inspect_control(path)
    assert not manager._is_valid_controlnet_file(path)
    assert not manager.is_lllite_model(path.name)
    assert path.name not in manager.get_available_controlnets(force_rescan=True)
    assert torch.equal(rng,torch.get_rng_state())
    with pytest.raises((ValueError,RuntimeError)):manager.load_iris_control(path.name,model,device="cpu",dtype=torch.float32)
    assert not manager.loaded_iris_controls


@pytest.mark.parametrize("change",["source","dtype","placement_dtype","topology","bad_source"])
def test_native_cache_revalidates_identity_and_preserves_previous_on_failure(tmp_path,change):
    model,network,path,spec=artifact(tmp_path)
    manager=ControlNetManager(str(tmp_path))
    loaded=manager.load_iris_control(path.name,model,device="cpu",dtype=torch.float32)
    old=deepcopy(loaded.state_dict())
    if change=="source":
        with torch.no_grad():next(network.parameters()).add_(.25)
        save_control(network,model,path,step=3,epoch=1)
        new=manager.load_iris_control(path.name,model,device="cpu",dtype=torch.float32)
        assert new is not loaded
        assert torch.equal(next(new.parameters()),next(network.parameters()))
        for key,value in old.items():assert torch.equal(value,loaded.state_dict()[key])
    if change=="dtype":
        new=manager.load_iris_control(path.name,model,device="cpu",dtype=torch.bfloat16)
        assert new is not loaded and all(p.dtype==torch.bfloat16 for p in new.parameters())
    if change=="placement_dtype":
        loaded.to(torch.float64)
        new=manager.load_iris_control(path.name,model,device="cpu",dtype=torch.float32)
        assert new is not loaded and all(p.dtype==torch.float32 for p in new.parameters())
    if change=="topology":
        other=models("residual",True)
        with pytest.raises(ValueError,match="topology"):manager.load_iris_control(path.name,other,device="cpu",dtype=torch.float32)
        assert manager.loaded_iris_controls[path.name]["module"] is loaded
    if change=="bad_source":
        values=load_file(str(path))
        with safe_open(str(path),framework="pt") as handle:metadata=dict(handle.metadata())
        values[next(iter(values))].fill_(float("nan"))
        save_file(values,str(path),metadata=metadata)
        # Inventory is deliberately header-only; actual loading rejects nonfinite payloads.
        assert manager._is_valid_controlnet_file(path)
        with pytest.raises(ValueError,match="value"):manager.load_iris_control(path.name,model,device="cpu",dtype=torch.float32)
        assert manager.loaded_iris_controls[path.name]["module"] is loaded
        for key,value in old.items():assert torch.equal(value,loaded.state_dict()[key])


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_header_inspection_does_not_fork_or_rewind_process_rng(tmp_path,monkeypatch,profile):
    model,network,path,spec=artifact(tmp_path,profile)
    def forbidden(*a,**kw):raise AssertionError("inspection must not snapshot/rewind concurrent process RNG")
    monkeypatch.setattr(torch.random,"fork_rng",forbidden)
    rng=torch.get_rng_state().clone()
    assert inspect_control(path)==spec
    manager=ControlNetManager(str(tmp_path));assert manager._is_valid_controlnet_file(path)
    loaded=manager.load_iris_control(path.name,model,device="cpu",dtype=torch.float32)
    assert not loaded.training and torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize("name",["iris_ema_step_000002.safetensors","optimizer_experiment.safetensors","scheduler_control.safetensors"])
def test_explicit_native_artifact_contract_takes_priority_over_filename_heuristics(tmp_path,name):
    model,network,path,spec=artifact(tmp_path)
    renamed=path.with_name(name);path.rename(renamed)
    manager=ControlNetManager(str(tmp_path))
    assert manager._is_valid_controlnet_file(renamed)
    assert name in manager.get_available_controlnets(force_rescan=True)


def test_saved_global_summary_and_additional_directory_native_inventory(tmp_path):
    from core.models.iris_3b.partition_global import install,declaration
    base=models("hybrid",True);install(base,declaration(base,rank=3,summary_tokens=2))
    folder=tmp_path/"extra";folder.mkdir()
    network=IrisLLLiteControl(base,input_channels=4,conditioning_channels=5,rank=3)
    path=folder/"global_control.safetensors";spec=save_control(network,base,path,step=2,epoch=1)
    assert inspect_control(path)==spec
    manager=ControlNetManager(str(tmp_path/"default"));manager.set_additional_dirs([str(folder)])
    assert path.name in manager.get_available_controlnets(force_rescan=True)
    loaded=manager.load_iris_control(path.name,base,device="cpu",dtype=torch.float32)
    assert loaded.base_contract["global_summary"]==spec["base"]["global_summary"]


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_existing_async_inventory_and_info_handlers_identify_native_artifact(tmp_path,monkeypatch,profile):
    import asyncio
    import api.routes as routes
    model,network,path,spec=artifact(tmp_path,profile)
    manager=ControlNetManager(str(tmp_path));monkeypatch.setattr(routes,"controlnet_manager",manager)
    rng=torch.get_rng_state().clone()
    inventory=asyncio.run(routes.get_controlnets())
    assert {"path":path.name,"name":path.name} in inventory["controlnets"]
    info=asyncio.run(routes.get_controlnet_info(path.name))
    assert info["name"]==path.name and info["path"]==path.name and info["exists"] is True
    assert info["is_lllite"] is True and set(info["layers"])==set(spec["base"]["targets"])
    assert info["architecture"]=="iris_3b" and info["input_channels"]==3 and info["supports_layer_weights"] is True
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()


@pytest.mark.parametrize("dtype",[torch.float32,torch.float16,torch.bfloat16])
def test_manager_loaded_native_control_actually_samples_with_matching_base_dtype(tmp_path,dtype):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.vendor.text.base import TextEncoding
    from core.models.iris_3b.runtime import sample
    model,network,path,spec=artifact(tmp_path)
    model.to(dtype);_,cfg,_=fixture();cfg.model=model.cfg
    manager=ControlNetManager(str(tmp_path))
    loaded=manager.load_iris_control(path.name,model,device="cpu",dtype=dtype)
    encoding=TextEncoding(torch.randn(1,8,2,32),torch.ones(1,8,dtype=torch.long))
    negative=TextEncoding(torch.randn(1,8,2,32),torch.ones(1,8,dtype=torch.long))
    context=loaded.context(torch.rand(1,3,16,24).to(dtype),strength=1.)
    before=deepcopy(model.state_dict())
    kwargs=dict(height=16,width=24,steps=2,cfg_scale=2.,seed=17,device="cpu",sampler="heun")
    active=sample(model,cfg,encoding,negative,control_context=context,**kwargs)
    plain=sample(model,cfg,encoding,negative,**kwargs)
    assert torch.isfinite(active).all() and not torch.equal(active,plain)
    for key,value in before.items():assert torch.equal(value,model.state_dict()[key])
    assert not any(p.grad is not None for p in loaded.parameters())
