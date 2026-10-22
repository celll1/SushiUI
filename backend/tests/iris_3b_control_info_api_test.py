"""Actual ControlNet info router and OpenAPI contracts without starting a server."""
from pathlib import Path
import asyncio
import json
import pytest
import torch
import yaml
import httpx
from fastapi import FastAPI
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_control_manager_test import artifact
from core.models.iris_3b.control_artifacts import METADATA_KEY
from core.extensions.controlnet_manager import ControlNetManager


@pytest.fixture(scope="module")
def app():
    import api.routes as routes
    instance=FastAPI();instance.include_router(routes.router,prefix="/api/v1")
    return instance


class InfoSchema:
    def __init__(self,schema):self.schema=schema
    def validate(self,payload):
        assert set(self.schema["required"])<=set(payload)
        assert set(payload)<=set(self.schema["properties"])
        types={"string":str,"boolean":bool,"integer":int,"array":list}
        for key,value in payload.items():
            spec=self.schema["properties"][key]
            if value is None:
                assert spec.get("nullable") is True,key
                continue
            assert type(value) is types[spec["type"]],key
            if spec["type"]=="array":assert all(type(v) is types[spec["items"]["type"]] for v in value),key


@pytest.fixture(scope="module")
def validator():
    schema=yaml.safe_load(Path("openapi.yaml").read_text(encoding="utf-8"))["components"]["schemas"]["ControlNetInfo"]
    return InfoSchema(schema)


def get(app,path):
    async def fetch():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            return await client.get(path)
    return asyncio.run(fetch())


def install(tmp_path,monkeypatch):
    import api.routes as routes
    manager=ControlNetManager(str(tmp_path));monkeypatch.setattr(routes,"controlnet_manager",manager)
    return manager


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
@pytest.mark.parametrize("channels",[3,4])
def test_http_native_info_reports_exact_layers_channels_and_schema(tmp_path,monkeypatch,app,validator,profile,channels):
    model,network,path,spec=artifact(tmp_path,profile,channels)
    manager=install(tmp_path,monkeypatch);rng=torch.get_rng_state().clone()
    response=get(app,f"/api/v1/controlnets/{path.name}/info")
    assert response.status_code==200
    info=response.json();validator.validate(info)
    assert info["architecture"]=="iris_3b" and info["input_channels"]==channels
    assert info["is_lllite"] is True and info["supports_layer_weights"] is True and info["exists"] is True
    assert set(info["layers"])==set(spec["base"]["targets"]) and "error" not in info
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()
    assert not manager.loaded_iris_controls


@pytest.mark.parametrize("bad",["missing","metadata","shape","mixed"])
def test_http_missing_or_bad_native_headers_are_explicit_failures(tmp_path,monkeypatch,app,validator,bad):
    model,network,path,spec=artifact(tmp_path)
    if bad=="missing":path.unlink()
    else:
        with safe_open(str(path),framework="pt",device="cpu") as handle:metadata=handle.metadata()
        tensors=load_file(str(path));key=next(iter(tensors))
        if bad=="metadata":
            spec["base"]["architecture"]="sdxl";metadata[METADATA_KEY]=json.dumps(spec)
        if bad=="shape":tensors[key]=tensors[key].flatten()[:1]
        if bad=="mixed":tensors[key]=tensors[key].half()
        save_file(tensors,str(path),metadata=metadata)
    manager=install(tmp_path,monkeypatch)
    response=get(app,f"/api/v1/controlnets/{path.name}/info")
    assert response.status_code==200
    info=response.json();validator.validate(info)
    assert info["exists"] is False and info["layers"]==[] and info["supports_layer_weights"] is False
    assert info["architecture"] is None and info["input_channels"] is None and info["error"]
    assert not manager.loaded_iris_controls and not torch.cuda.is_initialized()


@pytest.mark.parametrize("lllite",[False,True])
def test_http_legacy_standard_and_lllite_info_keep_existing_semantics(tmp_path,monkeypatch,app,validator,lllite):
    path=tmp_path/"legacy_control.safetensors"
    key="lllite_unet.condition.weight" if lllite else "controlnet_cond_embedding.conv_in.weight"
    save_file({key:torch.ones(2,2)},str(path))
    install(tmp_path,monkeypatch)
    response=get(app,f"/api/v1/controlnets/{path.name}/info")
    assert response.status_code==200
    info=response.json();validator.validate(info)
    assert info["exists"] is True and info["is_lllite"] is lllite
    assert info["supports_layer_weights"] is (not lllite)
    assert info["architecture"] is None and info["input_channels"] is None
    assert info["layers"]==([] if lllite else [f"IN{i:02d}" for i in range(12)]+["MID"])


def test_http_header_inspection_does_not_materialize_nonfinite_payload(tmp_path,monkeypatch,app,validator):
    model,network,path,spec=artifact(tmp_path)
    with safe_open(str(path),framework="pt",device="cpu") as handle:metadata=handle.metadata()
    tensors=load_file(str(path));tensors[next(iter(tensors))].fill_(float("nan"));save_file(tensors,str(path),metadata=metadata)
    manager=install(tmp_path,monkeypatch)
    info=get(app,f"/api/v1/controlnets/{path.name}/info").json();validator.validate(info)
    assert info["exists"] is True and info["architecture"]=="iris_3b"
    with pytest.raises(ValueError,match="shape/dtype/value"):
        manager.load_iris_control(path.name,model,device="cpu",dtype=torch.float32)
    assert not manager.loaded_iris_controls


@pytest.mark.parametrize("absolute",[False,True])
def test_http_encoded_nested_and_absolute_native_paths(tmp_path,monkeypatch,app,validator,absolute):
    from urllib.parse import quote
    model,network,original,spec=artifact(tmp_path)
    directory=tmp_path/"nested controls";directory.mkdir()
    path=directory/"iris control.safetensors";original.rename(path)
    install(tmp_path,monkeypatch)
    requested=str(path.resolve()) if absolute else str(path.relative_to(tmp_path))
    response=get(app,f"/api/v1/controlnets/{quote(requested,safe='')}/info")
    assert response.status_code==200
    info=response.json();validator.validate(info)
    assert info["exists"] is True and info["architecture"]=="iris_3b"
    assert info["path"]==requested and info["name"]==path.name


def test_http_legacy_directory_info_remains_available(tmp_path,monkeypatch,app,validator):
    directory=tmp_path/"control_directory";directory.mkdir()
    (directory/"config.json").write_text(json.dumps({"_class_name":"ControlNetModel"}),encoding="utf-8")
    install(tmp_path,monkeypatch)
    info=get(app,f"/api/v1/controlnets/{directory.name}/info").json();validator.validate(info)
    assert info["exists"] is True and info["is_lllite"] is False and info["supports_layer_weights"] is True
    assert info["architecture"] is None and info["input_channels"] is None and len(info["layers"])==13


@pytest.mark.parametrize("profile",["native","residual","hybrid"])
def test_http_standard_native_info_and_inventory_are_architecture_bound(tmp_path,monkeypatch,app,validator,profile):
    from core.models.iris_3b.standard_control import IrisStandardControl
    from core.models.iris_3b.control_artifacts import save_control
    from iris_3b_control_network_test import models
    model=models(profile,True)
    control=IrisStandardControl(model,input_channels=4,conditioning_channels=5,init_from_base=True)
    path=tmp_path/"standard.safetensors";save_control(control,model,path,step=2,epoch=0)
    manager=install(tmp_path,monkeypatch);rng=torch.get_rng_state().clone()
    assert manager.is_iris_control_model(path.name) and not manager.is_lllite_model(path.name)
    assert path.name in manager.get_available_controlnets(force_rescan=True)
    response=get(app,f"/api/v1/controlnets/{path.name}/info")
    assert response.status_code==200
    info=response.json();validator.validate(info)
    assert info["architecture"]=="iris_3b" and info["is_lllite"] is False and info["input_channels"]==4
    assert info["exists"] is True and info["supports_layer_weights"] is True
    assert set(info["layers"])==set(control.target_widths)==set(manager.get_controlnet_layers(path.name))
    loaded=manager.load_iris_control(path.name,model,device="cpu",dtype=torch.float32)
    assert isinstance(loaded,IrisStandardControl) and not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()
    with pytest.raises(ValueError):manager.load_controlnet(path.name,device="cpu",dtype=torch.float32,is_lllite=False)
    manager.unload_all();assert not manager.loaded_iris_controls
