"""Iris preparation, streamed publication and public initializer source contract."""
from copy import deepcopy
import json
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from omegaconf import OmegaConf
from safetensors import safe_open
from safetensors.torch import save_file

from iris_3b_rewiring_test import fixture,cpu_only,cpu_threads
from iris_3b_full_trainer_test import Encoder
from core.models.iris_3b.loader import save_model,load_model,configuration
from core.models.iris_3b.quantization import convert_model
from core.rewiring.hybrid_spec import default_hybrid_spec
from core.rewiring.iris_initialization import initialize_loaded_iris
from core.rewiring.iris_initialized_export import export_initialized_iris
from core.rewiring.fitting import InitializationCancelled
from api.hybrid_initialization_job import _checked_source
from api.rewiring_routes import HybridInitializationRequest,rewiring_schema


def native(tmp_path,format="float",official=False):
    model,cfg,base=fixture()
    model.eval().requires_grad_(False)
    if format=="bf16":
        model.to(torch.bfloat16)
    elif format!="float":
        convert_model(model,format)
    if official:
        source=tmp_path/"model.safetensors"
        save_file(model.state_dict(),str(source))
        OmegaConf.save(OmegaConf.create(configuration(cfg)),tmp_path/"config.yaml")
    else:
        source=Path(save_model(model,cfg,tmp_path/"source.safetensors"))
    encoder=Encoder(cfg.text_encoder)
    encoder.decoder.eval().requires_grad_(False)
    components=dict(type="iris_3b",transformer=model,config=cfg,text_encoder=encoder,vae=None)
    from core.models.iris_3b.residual_unet import stream_widths
    spec=default_hybrid_spec(base,stream_widths(cfg.model))
    images=[]
    for index,color in enumerate([(100,80,60),(60,90,120)]):
        image=tmp_path/f"image{index}.png"
        Image.new("RGB",(64,64),color).save(image)
        images.append(dict(image_path=str(image),caption=f"fox {index}"))
    options=HybridInitializationRequest(model_path=str(source),output_name="fitted.safetensors",dataset_id=1,
        sample_count=2,holdout_count=1,resolution=64,seed=17,teacher_steps=2,teacher_cfg=3.,
        optimizer="adamw",attention_backend="native",stochastic_rounding=False,conditioning_dropout=0.,
        phases=[dict(kind="data_noising",updates=1,learning_rate=.001),
                dict(kind="native_trajectory",updates=1,learning_rate=.001)]).model_dump()
    return components,source,spec,images,options


def payload(path):
    with Path(path).open("rb") as handle:
        size=struct.unpack("<Q",handle.read(8))[0]
        handle.seek(size,1)
        return handle.read()


@pytest.mark.parametrize("format,official", [("float",False),("float",True),("bf16",False),("int8",False),
                                             ("int8_convrot",False),("fp8",False)])
def test_native_preparation_fitting_publication_and_loaded_state_restore(tmp_path,monkeypatch,format,official):
    components,source,spec,items,options=native(tmp_path,format,official)
    model=components["transformer"]
    before=deepcopy(model.state_dict())
    flags=[p.requires_grad for p in model.parameters()]
    modes=[m.training for m in model.modules()]
    forwards=[module.__dict__.get("forward") for module in model.modules()]
    rng=torch.get_rng_state().clone()
    events=[]
    from core.rewiring import iris_initialization as preparation
    original_fit=preparation.fit_teacher_modules
    examples=[]
    def fit(network,phases,*args,**kwargs):
        def observe(kind,iterator):
            for example in iterator:
                examples.append((kind,example))
                yield example
        for phase in phases:
            phase.examples=observe(phase.kind,phase.examples)
        return original_fit(network,phases,*args,**kwargs)
    monkeypatch.setattr(preparation,"fit_teacher_modules",fit)
    result=initialize_loaded_iris(components,source,spec,items,options,events.append,lambda:False)
    output=Path(result["model_path"])
    assert output.exists()
    from core.rewiring.inspect import inspect_model
    assert inspect_model(output)["initialization"]==result["initialization"]
    assert [kind for kind,_ in examples]==["data_noising","native_trajectory"]
    noising=examples[0][1]
    generator=torch.Generator().manual_seed(17)
    dtype=next(model.parameters()).dtype
    noise=torch.randn(1,3,64,64,generator=generator,dtype=dtype)
    density=torch.sigmoid(torch.randn(1,generator=generator))
    count=components["config"].flow.num_train_timesteps
    shift=components["config"].flow.shift
    index=(density*count).long().clamp(max=count-1)
    grid=1-torch.linspace(1.,.001,count,dtype=torch.float64)
    sigma64=shift*grid/(1+(shift-1)*grid)
    sigma=sigma64.float()[index].reshape(1,1,1,1).to(dtype)
    clean=torch.tensor([100.,80.,60.]).reshape(1,3,1,1).expand(1,3,64,64)/127.5-1.
    clean=clean.to(dtype)
    torch.testing.assert_close(noising.args[0],(1-sigma)*clean+sigma*noise,rtol=0,atol=0)
    torch.testing.assert_close(noising.args[1],(sigma64*count).long()[index].float(),rtol=0,atol=0)
    encoded=components["text_encoder"].encode([items[0]["caption"]])
    torch.testing.assert_close(noising.args[2],encoded.embeddings.to(dtype),rtol=0,atol=0)
    trajectory=examples[1][1]
    if trajectory.args[2].shape[0]==2:
        null=components["text_encoder"].encode([""])
        expected=torch.cat([null.embeddings,encoded.embeddings])
    else:
        expected=encoded.embeddings
    torch.testing.assert_close(trajectory.args[2],expected.to(dtype),rtol=0,atol=0)
    with torch.no_grad():
        native_velocity=model(*trajectory.args,**trajectory.kwargs).x
    torch.testing.assert_close(trajectory.target,native_velocity,rtol=1e-6,atol=1e-7)
    assert payload(output).startswith(payload(source))
    assert result["initialization"]["sample_count"]==2
    assert result["initialization"]["recipe"]["settings"]["holdout_count"]==1
    assert [phase["kind"] for phase in result["initialization"]["phases"]]==["data_noising","native_trajectory"]
    assert {event["stage"] for event in events}>={"encoding_pixels","encoding_captions","teacher_trajectory","fitting","saving"}
    restored,cfg=load_model(output,dtype=dtype)
    assert restored._hybrid_initialization==result["initialization"]
    assert restored._residual_unet_spec==spec
    for name,value in before.items():
        torch.testing.assert_close(model.state_dict()[name],value,rtol=0,atol=0)
        torch.testing.assert_close(restored.state_dict()[name],value,rtol=0,atol=0)
    assert flags==[p.requires_grad for p in model.parameters()]
    assert modes==[m.training for m in model.modules()]
    assert forwards==[module.__dict__.get("forward") for module in model.modules()]
    assert torch.equal(rng,torch.get_rng_state())
    assert not hasattr(model,"rewiring_modules") and not hasattr(model,"_hybrid_initialization")
    assert components["text_encoder"].device==torch.device("cpu")
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("stage", ["encoding_pixels","teacher_trajectory","fitting","saving"])
def test_cancellation_restores_native_without_publishing(tmp_path,stage):
    components,source,spec,items,options=native(tmp_path)
    model=components["transformer"]
    before=deepcopy(model.state_dict())
    rng=torch.get_rng_state().clone()
    cancel=threading.Event()
    def progress(event):
        if event["stage"]==stage:
            cancel.set()
    with pytest.raises(InitializationCancelled):
        initialize_loaded_iris(components,source,spec,items,options,progress,cancel.is_set)
    assert not (source.parent/options["output_name"]).exists()
    assert not list(source.parent.glob(".sushi-hybrid-*.tmp"))
    assert not hasattr(model,"rewiring_modules")
    assert not any(p.grad is not None for p in model.parameters())
    assert not any(p.requires_grad for p in model.parameters())
    assert not model.training
    assert torch.equal(rng,torch.get_rng_state())
    for key,value in before.items():
        torch.testing.assert_close(model.state_dict()[key],value,rtol=0,atol=0)


def test_schema_offers_iris_execution():
    assert "iris_3b" in rewiring_schema()["initializer_architectures"]


@pytest.mark.parametrize("format,official", [("float",False),("float",True),("int8_convrot",False)])
def test_public_source_preflight_and_native_identity(tmp_path,format,official):
    components,source,spec,items,options=native(tmp_path,format,official)
    requested=tmp_path if official else source
    options.update(model_path=str(requested),spec=spec)
    manager=SimpleNamespace(current_model_info=dict(type="iris_3b",source=str(requested)),iris_3b_components=components)
    actual,loaded,validated=_checked_source(manager,options)
    assert actual==source and loaded is components and validated==spec
    with torch.no_grad():
        parameter=next(p for p in components["transformer"].parameters() if p.dtype==torch.float32)
        parameter.flatten()[0].add_(.1)
    with pytest.raises(ValueError,match="weights differ"):
        _checked_source(manager,options)


@pytest.mark.parametrize("bad", ["source","output","gradient","offloader","sharded"])
def test_public_preflight_refuses_conflicting_sources_and_ownership(tmp_path,bad):
    components,source,spec,items,options=native(tmp_path)
    options["spec"]=spec
    manager=SimpleNamespace(current_model_info=dict(type="iris_3b",source=str(source)),iris_3b_components=components)
    if bad=="source":
        manager.current_model_info["source"]=str(tmp_path/"other.safetensors")
    elif bad=="output":
        (tmp_path/options["output_name"]).write_bytes(b"existing")
    elif bad=="gradient":
        parameter=next(components["transformer"].parameters())
        parameter.grad=torch.zeros_like(parameter)
    elif bad=="offloader":
        components["transformer"]._block_offloader=object()
    else:
        source=Path(save_model(components["transformer"],components["config"],tmp_path/"sharded.safetensors",max_shard_bytes=12000))
        manager.current_model_info["source"]=options["model_path"]=str(source)
    with pytest.raises((ValueError,FileExistsError)):
        _checked_source(manager,options)


@pytest.mark.parametrize("outcome", ["complete","cancel"])
@pytest.mark.parametrize("official", [False,True])
def test_actual_exclusive_job_publishes_or_cancels_and_restores(tmp_path,monkeypatch,outcome,official):
    from api import hybrid_initialization_job as job,routes
    from core.model_state_coordinator import ModelStateCoordinator
    components,source,spec,items,options=native(tmp_path,"float" if official else "int8_convrot",official)
    requested=tmp_path if official else source
    options.update(spec=spec,model_path=str(requested))
    manager=SimpleNamespace(current_model_info=dict(type="iris_3b",source=str(requested)),
                            iris_3b_components=components,_load_model_lock=threading.Lock())
    coordinator=ModelStateCoordinator()
    monkeypatch.setattr(job,"model_state_coordinator",coordinator)
    monkeypatch.setattr(job,"_thread",None)
    monkeypatch.setattr(job,"_job",None)
    monkeypatch.setattr(job,"_cancel",threading.Event())
    monkeypatch.setattr(routes,"_fp8_scaled_mm_busy_reason",lambda:None)
    if outcome=="cancel":
        original=job.execute
        def execute(*args):
            def progress(event):
                args[-2](event)
                if event["stage"]=="teacher_trajectory":
                    job._cancel.set()
            return original(*args[:-2],progress,args[-1])
        monkeypatch.setattr(job,"execute",execute)
    snapshot=job.start(manager,options,items)
    job._thread.join(30)
    assert not job.job_is_running()
    status=job.status()
    assert status["job_id"]==snapshot["job_id"]
    assert status["model_path"]==str(requested)
    assert status["state"]==("completed" if outcome=="complete" else "cancelled")
    assert status["error"] is None
    assert coordinator.snapshot()["mutation"] is None
    assert not hasattr(components["transformer"],"rewiring_modules")
    assert (source.parent/options["output_name"]).exists()==(outcome=="complete")


@pytest.mark.parametrize("bad", ["existing","modules","source","cancel_copy"])
def test_streamed_export_refuses_changes_without_partial_artifact(tmp_path,bad):
    from iris_3b_initialization_test import prepared,fit
    from safetensors.torch import load_file
    model,cfg,native_model,phases,kwargs=prepared(tmp_path)
    fit(model,phases,kwargs)
    source=tmp_path/"source.safetensors"
    output=tmp_path/"result.safetensors"
    error=ValueError
    cancelled=None
    if bad=="existing":
        output.write_bytes(b"existing")
        error=FileExistsError
    elif bad=="modules":
        with torch.no_grad():
            next(model.rewiring_modules.parameters()).flatten()[0].add_(.1)
    elif bad=="source":
        with safe_open(str(source),framework="pt",device="cpu") as handle:
            metadata=handle.metadata()
        state=load_file(str(source))
        next(iter(state.values())).flatten()[0].add_(.1)
        save_file(state,str(source),metadata=metadata)
    else:
        calls=[]
        def cancelled():
            calls.append(None)
            return len(calls)>=2
        error=InitializationCancelled
    with pytest.raises(error):
        export_initialized_iris(model,cfg,source,output.name,cancelled=cancelled)
    if bad=="existing":
        assert output.read_bytes()==b"existing"
    else:
        assert not output.exists()
    assert not list(tmp_path.glob(".sushi-hybrid-*.tmp"))


def test_http_dataset_job_status_inspection_and_conflict_contract(tmp_path,monkeypatch):
    from fastapi import FastAPI
    import asyncio
    from httpx import AsyncClient,ASGITransport
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool
    from api import hybrid_initialization_job as job,rewiring_routes,routes
    from core import pipeline
    from core.model_state_coordinator import ModelStateCoordinator
    from database.models import DatasetBase,Dataset,DatasetItem,DatasetCaption
    components,source,spec,items,options=native(tmp_path,official=True)
    options.update(model_path=str(tmp_path),spec=spec,caption_type="caption")
    manager=SimpleNamespace(current_model_info=dict(type="iris_3b",source=str(tmp_path)),
        iris_3b_components=components,_load_model_lock=threading.Lock())
    monkeypatch.setattr(pipeline,"pipeline_manager",manager)
    monkeypatch.setattr(job,"model_state_coordinator",ModelStateCoordinator())
    monkeypatch.setattr(job,"_thread",None)
    monkeypatch.setattr(job,"_job",None)
    monkeypatch.setattr(job,"_cancel",threading.Event())
    monkeypatch.setattr(routes,"_fp8_scaled_mm_busy_reason",lambda:None)
    engine=create_engine("sqlite://",connect_args={"check_same_thread":False},poolclass=StaticPool)
    DatasetBase.metadata.create_all(engine)
    app=FastAPI()
    app.include_router(rewiring_routes.router,prefix="/api/v1")
    with Session(engine) as db:
        dataset=Dataset(name="calibration",path=str(tmp_path))
        db.add(dataset);db.flush()
        for index,item in enumerate(items):
            row=DatasetItem(dataset_id=dataset.id,base_name=f"image{index}",image_path=item["image_path"],item_type="single")
            db.add(row);db.flush()
            db.add(DatasetCaption(item_id=row.id,caption_type="caption",content=item["caption"]))
        db.commit()
        options["dataset_id"]=dataset.id
        app.dependency_overrides[rewiring_routes.get_datasets_db]=lambda:db
        async def exercise():
            async with AsyncClient(transport=ASGITransport(app=app),base_url="http://iris-test") as client:
                schema=await client.get("/api/v1/schema/dit-rewiring")
                assert schema.status_code==200 and "iris_3b" in schema.json()["initializer_architectures"]
                response=await client.post("/api/v1/models/rewiring/initialize",json=options)
                assert response.status_code==202,response.text
                assert response.json()["model_path"]==str(tmp_path)
                job._thread.join(30)
                assert not job.job_is_running()
                status=(await client.get("/api/v1/models/rewiring/initialize")).json()
                assert status["state"]=="completed",status
                inspected=await client.post("/api/v1/models/rewiring/inspect",json={"model_path":status["result"]["model_path"]})
                assert inspected.status_code==200,inspected.text
                assert inspected.json()["initialization"]==status["result"]["initialization"]
                assert (await client.post("/api/v1/models/rewiring/initialize",json=options)).status_code==409
                assert (await client.delete("/api/v1/models/rewiring/initialize/stale")).status_code==409
                assert (await client.post("/api/v1/models/rewiring/initialize",json=dict(options,dataset_id=99999))).status_code==404
        asyncio.run(exercise())
    engine.dispose()


def test_architecture_probe_does_not_claim_json_manifests_or_broken_weights(tmp_path):
    from core.models.iris_3b.loader import is_iris_package,inspect_package
    from safetensors import SafetensorError
    for filename in ("manifest.json","broken.safetensors"):
        path=tmp_path/filename
        path.write_text('{"model_type":"ming_image_01"}',encoding="utf-8")
        assert not is_iris_package(path)
        with pytest.raises(SafetensorError):
            inspect_package(path)
