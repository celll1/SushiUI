"""Default/source and admission contracts, without tagger/model execution."""
from pathlib import Path
import inspect
import pytest
import torch
import yaml
from fastapi import FastAPI
import asyncio
import httpx

torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None

from api import routes
from api.batch_operations import (BatchTaggerRequest, BatchReplaceTagRequest,
    BatchReorderTagsRequest, BatchSelection, BatchBackfillTagDataRequest)
from api.param_defaults import DATASET_BATCH_DEFAULTS, DATASET_DEFAULTS, TAGGER_INFERENCE_DEFAULTS, METRICS_QUERY_DEFAULTS


@pytest.fixture(scope="module")
def spec():
    return yaml.safe_load((Path(__file__).resolve().parents[2]/"openapi.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("model,required", [
    (routes.TaggerRequest,{"image_base64":"fixture"}),
    (routes.TaggerLoadModelRequest,{}),
    (BatchTaggerRequest,{"item_ids":[]}),
    (BatchReplaceTagRequest,{"item_ids":[],"from_tag":"a","to_tag":"b"}),
    (BatchReorderTagsRequest,{"item_ids":[],"category_order":[]}),
    (BatchSelection,{"mode":"query"}),
])
def test_model_defaults_and_openapi_match_central_source(model,required,spec):
    schema_name="DatasetBatchSelection" if model is BatchSelection else model.__name__
    schema=spec["components"]["schemas"][schema_name]
    values=model(**required).model_dump()
    for name,field in model.model_fields.items():
        if field.is_required():
            assert name in schema["required"]
            continue
        central=DATASET_DEFAULTS if name=="selection" else TAGGER_INFERENCE_DEFAULTS if name in TAGGER_INFERENCE_DEFAULTS else DATASET_BATCH_DEFAULTS
        key="batch_selection" if name=="selection" else name
        assert values[name]==central[key]
        if "default" in schema["properties"][name]:
            assert schema["properties"][name]["default"]==values[name]
    assert not torch.cuda.is_initialized()


def test_mutable_exclusions_are_isolated_and_false_zero_null_survive():
    first,second=BatchSelection(mode="query"),BatchSelection(mode="query")
    first.excluded_ids.append(42)
    assert second.excluded_ids==[] and DATASET_BATCH_DEFAULTS["excluded_ids"]==[]
    value=BatchTaggerRequest(item_ids=[],gen_threshold=0,char_threshold=0,
        remove_below_threshold=False,merge_with_existing=False,thresholds={},selection=None)
    assert value.gen_threshold==value.char_threshold==0
    assert value.remove_below_threshold is False and value.merge_with_existing is False
    assert value.thresholds=={} and value.selection is None
    assert BatchBackfillTagDataRequest(dataset_id=1).batch_size==DATASET_BATCH_DEFAULTS["backfill_batch_size"]


@pytest.mark.parametrize("function,path,names",[
    (routes.search_tag_dictionary,"/tag-dictionary",["page","page_size"]),
    (routes.get_training_metrics_db,"/training/runs/{run_id}/metrics_db",["max_points"]),
])
def test_query_defaults_and_bounds_match_runtime(function,path,names,spec):
    app=FastAPI()
    app.add_api_route(path,function,methods=["GET"])
    signature=inspect.signature(function)
    for name in names:
        documented=next(p["schema"] for p in spec["paths"][path]["get"]["parameters"] if p["name"]==name)
        assert documented["default"]==signature.parameters[name].default
        assert documented["minimum"]==1
        published=next(p["schema"] for p in app.openapi()["paths"][path]["get"]["parameters"] if p["name"]==name)
        assert published["default"]==documented["default"]
        assert published["minimum"]==1


@pytest.mark.parametrize("endpoint,query",[
    ("/tag-dictionary","page=0"),("/tag-dictionary","page_size=0"),
    ("/tag-dictionary","page=-1"),("/training/runs/1/metrics_db","max_points=0"),
])
def test_invalid_query_is_rejected_before_database_query(endpoint,query):
    app=FastAPI()
    app.add_api_route("/tag-dictionary",routes.search_tag_dictionary,methods=["GET"])
    app.add_api_route("/training/runs/{run_id}/metrics_db",routes.get_training_metrics_db,methods=["GET"])
    app.dependency_overrides[routes.get_training_db]=lambda:None
    app.dependency_overrides[routes.get_datasets_db]=lambda:None
    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://synthetic") as client:
            response=await client.get(endpoint+"?"+query)
            assert response.status_code==422
    asyncio.run(check())


@pytest.mark.parametrize("path,name",[("/tagger/predict","TaggerRequest"),("/tagger/load-model","TaggerLoadModelRequest")])
def test_tagger_json_transport_documented(path,name,spec):
    body=spec["paths"][path]["post"]["requestBody"]
    assert body["required"] is True
    assert set(body["content"])=={"application/json"}
    assert body["content"]["application/json"]["schema"]["$ref"].endswith("/"+name)
