"""Indexed Iris native sources: byte-preserving initialization and refusal gates."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from iris_3b_initialization_job_test import native
from iris_3b_rewiring_test import cpu_only,cpu_threads
from core.models.iris_3b.loader import save_model,load_model
from core.rewiring.iris_initialization import initialize_loaded_iris
from core.rewiring.iris_source import inspect_source,source_identity
from core.rewiring.fitting import InitializationCancelled
from api.hybrid_initialization_job import _checked_source


def sharded(tmp_path,format="float"):
    components,_,spec,items,options=native(tmp_path,format)
    source=Path(save_model(components["transformer"],components["config"],
                          tmp_path/"indexed.safetensors",max_shard_bytes=40000))
    assert source.name.endswith(".safetensors.index.json")
    options.update(model_path=str(source),spec=spec)
    manager=SimpleNamespace(current_model_info=dict(type="iris_3b",source=str(source)),
                            iris_3b_components=components,_load_model_lock=threading.Lock())
    index=json.loads(source.read_text())
    files=sorted({source.parent/name for name in index["weight_map"].values()}|{source})
    assert len(files)>2
    return components,source,spec,items,options,manager,files


def independent_identity(files):
    digest=hashlib.sha256()
    for path in sorted(files,key=lambda value:value.name):
        name=path.name.encode("utf-8")
        digest.update(struct.pack("<Q",len(name))+name+hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def tensor_payloads(path):
    raw=path.read_bytes()
    size=struct.unpack("<Q",raw[:8])[0]
    header=json.loads(raw[8:8+size])
    body=raw[8+size:]
    return {name:body[value["data_offsets"][0]:value["data_offsets"][1]]
            for name,value in header.items() if name!="__metadata__"}


@pytest.mark.parametrize("format",["float","bf16","int8","int8_convrot","fp8"])
def test_sharded_public_preflight_fit_stream_copy_and_strict_reload(tmp_path,monkeypatch,format):
    components,source,spec,items,options,manager,files=sharded(tmp_path,format)
    accepted,loaded,declaration=_checked_source(manager,options)
    assert accepted==source and loaded is components and declaration==spec
    original={path.name:path.read_bytes() for path in files}
    expected={}
    for path in files:
        if path!=source:expected.update(tensor_payloads(path))
    checksum=independent_identity(files)
    assert source_identity(inspect_source(source))[0]==checksum
    before=deepcopy(components["transformer"].state_dict())
    flags=[parameter.requires_grad for parameter in components["transformer"].parameters()]
    modes=[module.training for module in components["transformer"].modules()]
    rng=torch.get_rng_state().clone()
    from core.rewiring import iris_initialized_export as publisher
    original_open=publisher.safe_open
    class HeaderOnly:
        def __init__(self,context):self.context=context
        def __enter__(self):self.handle=self.context.__enter__();return self
        def __exit__(self,*args):return self.context.__exit__(*args)
        def metadata(self):return self.handle.metadata()
        def keys(self):return self.handle.keys()
        def get_tensor(self,name):
            assert name.startswith("transformer.rewiring_modules."), "Native export must copy bytes"
            return self.handle.get_tensor(name)
    monkeypatch.setattr(publisher,"safe_open",lambda *a,**kw:HeaderOnly(original_open(*a,**kw)))
    inputs=[]
    expected_forward=[]
    export=publisher.export_initialized_iris
    def publish(model,cfg,*args,**kwargs):
        dtype=next(parameter.dtype for parameter in model.parameters() if parameter.dtype.is_floating_point)
        encoded=components["text_encoder"].encode(["fox"])
        inputs.extend([torch.linspace(-1,1,3*16*24).reshape(1,3,16,24).to(dtype),
                       torch.tensor([300.]).to(dtype),encoded.embeddings.to(dtype),encoded.mask])
        with torch.no_grad():
            expected_forward.append(model(*inputs[:3],y_mask=inputs[3]).x.detach())
        return export(model,cfg,*args,**kwargs)
    monkeypatch.setattr(publisher,"export_initialized_iris",publish)
    events=[]
    result=initialize_loaded_iris(components,source,spec,items,options,events.append,lambda:False)
    output=Path(result["model_path"])
    output_bytes=tensor_payloads(output)
    assert {name:output_bytes[name] for name in expected}==expected
    assert result["initialization"]["source_sha256"]==checksum
    assert [(event["completed"],event["total"]) for event in events if event["stage"]=="source_verification"][-1]==(sum(len(raw) for raw in original.values()),)*2
    restored,cfg=load_model(output,dtype=torch.bfloat16 if format=="bf16" else torch.float32)
    assert restored._residual_unet_spec==spec and restored._hybrid_initialization==result["initialization"]
    restored.eval()
    with torch.no_grad():
        prediction=restored(*inputs[:3],y_mask=inputs[3]).x
    assert torch.isfinite(prediction).all()
    torch.testing.assert_close(prediction,expected_forward[0],rtol=1e-5,atol=1e-6)
    for name,value in before.items():
        torch.testing.assert_close(restored.state_dict()[name],value,rtol=0,atol=0)
        torch.testing.assert_close(components["transformer"].state_dict()[name],value,rtol=0,atol=0)
    assert [p.requires_grad for p in components["transformer"].parameters()]==flags
    assert [m.training for m in components["transformer"].modules()]==modes
    assert torch.equal(torch.get_rng_state(),rng)
    assert all(path.read_bytes()==original[path.name] for path in files)
    assert not list(tmp_path.glob(".sushi-hybrid-*.tmp"))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("bad",["mapping","metadata","missing","escape","duplicate"])
def test_sharded_source_refuses_bad_index_before_fitting(tmp_path,bad):
    components,source,spec,items,options,manager,files=sharded(tmp_path)
    index=json.loads(source.read_text())
    key=next(iter(index["weight_map"]))
    name=index["weight_map"][key]
    if bad=="mapping":
        index["weight_map"]["transformer.unknown"]=index["weight_map"].pop(key)
    elif bad=="metadata":
        shard=source.parent/name
        with safe_open(str(shard),framework="pt",device="cpu") as handle:
            state={name:handle.get_tensor(name) for name in handle.keys()}
            metadata=handle.metadata()
        metadata["unknown"]="changed"
        save_file(state,str(shard),metadata=metadata)
    elif bad=="missing":
        index["weight_map"][key]="absent.safetensors"
    elif bad=="escape":
        index["weight_map"][key]="../outside.safetensors"
    else:
        encoded=json.dumps(index)
        source.write_text(encoded[:-1]+',"weight_map":'+json.dumps(index["weight_map"])+'}')
    if bad!="duplicate":source.write_text(json.dumps(index))
    with pytest.raises((ValueError,FileNotFoundError)):
        _checked_source(manager,options)
    assert not hasattr(components["transformer"],"rewiring_modules")
    assert not (tmp_path/options["output_name"]).exists()


@pytest.mark.parametrize("changed",["index","shard"])
def test_sharded_export_refuses_source_change_after_fitting_without_partial_output(tmp_path,changed):
    components,source,spec,items,options,manager,files=sharded(tmp_path)
    before=deepcopy(components["transformer"].state_dict())
    def progress(event):
        if event["stage"]!="saving":return
        if changed=="index":
            index=json.loads(source.read_text());index["metadata"]["total_size"]+=1
            source.write_text(json.dumps(index))
        else:
            shard=next(path for path in files if path!=source)
            raw=bytearray(shard.read_bytes());raw[-1]^=1;shard.write_bytes(raw)
    with pytest.raises(ValueError,match="checksum"):
        initialize_loaded_iris(components,source,spec,items,options,progress,lambda:False)
    assert not (tmp_path/options["output_name"]).exists()
    assert not list(tmp_path.glob(".sushi-hybrid-*.tmp"))
    assert not hasattr(components["transformer"],"rewiring_modules")
    for name,value in before.items():torch.testing.assert_close(components["transformer"].state_dict()[name],value,rtol=0,atol=0)


@pytest.mark.parametrize("cancel",[False,True])
def test_sharded_exclusive_job_publishes_or_cancels_during_copy(tmp_path,monkeypatch,cancel):
    from api import hybrid_initialization_job as job,routes
    from core.model_state_coordinator import ModelStateCoordinator
    from core.rewiring import iris_initialized_export as publisher
    components,source,spec,items,options,manager,files=sharded(tmp_path,"int8_convrot")
    original={path.name:path.read_bytes() for path in files}
    coordinator=ModelStateCoordinator()
    monkeypatch.setattr(job,"model_state_coordinator",coordinator)
    monkeypatch.setattr(job,"_thread",None)
    monkeypatch.setattr(job,"_job",None)
    monkeypatch.setattr(job,"_cancel",threading.Event())
    monkeypatch.setattr(routes,"_fp8_scaled_mm_busy_reason",lambda:None)
    if cancel:
        create=publisher.tempfile.NamedTemporaryFile
        def temporary(*args,**kwargs):
            result=create(*args,**kwargs);job._cancel.set();return result
        monkeypatch.setattr(publisher.tempfile,"NamedTemporaryFile",temporary)
    snapshot=job.start(manager,options,items)
    job._thread.join(30)
    assert not job.job_is_running()
    status=job.status()
    assert status["job_id"]==snapshot["job_id"] and status["model_path"]==str(source)
    assert status["state"]==("cancelled" if cancel else "completed")
    assert status["error"] is None and coordinator.snapshot()["mutation"] is None
    assert not hasattr(components["transformer"],"rewiring_modules")
    assert (tmp_path/options["output_name"]).exists()==(not cancel)
    assert not list(tmp_path.glob(".sushi-hybrid-*.tmp"))
    assert all(path.read_bytes()==original[path.name] for path in files)


def test_index_header_verification_honors_cancel_before_opening_shards(tmp_path,monkeypatch):
    _,source,_,_,_,_,_=sharded(tmp_path)
    from core.rewiring import iris_source
    opened=[]
    original=iris_source.safe_open
    def read(*args,**kwargs):
        opened.append(args[0]);return original(*args,**kwargs)
    monkeypatch.setattr(iris_source,"safe_open",read)
    checks=[]
    def cancelled():
        checks.append(True);return len(checks)==3
    with pytest.raises(InitializationCancelled):
        inspect_source(source,cancelled=cancelled)
    assert len(opened)==1
