"""OpenAPI/default parity and lifecycle-safe native depth jobs without CUDA."""
from copy import deepcopy
import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
import asyncio
import httpx
import torch

from api.depth_routes import router,DepthConversionRequest,DepthPreviewRequest
from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
from api import depth_job
from core.model_state_coordinator import model_state_coordinator
from anima_token_lift_training_test import tiny
from depth_artifacts_test import source_file


def request(method,path,**kwargs):
    app=FastAPI();app.include_router(router)
    async def perform():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.request(method,path,**kwargs)
    return asyncio.run(perform())


def test_defaults_openapi_contract():
    import yaml
    from pathlib import Path
    schema=request('GET','/schema/depth-conversion').json()
    assert schema['defaults']==DEPTH_CONVERSION_DEFAULTS
    assert len(schema['architectures'])>=5
    from core.block_ops.ports import PORTS
    assert set(schema['operator_architectures'])==set(PORTS)
    assert schema['multiscale_architectures']==['anima','moss_image']
    spec=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    request_schema=spec['components']['schemas']['DepthConversionRequest']
    assert set(request_schema['properties'])==set(DepthConversionRequest.model_fields)
    for key,definition in request_schema['properties'].items():
        if 'default' in definition:assert definition['default']==DEPTH_CONVERSION_DEFAULTS[key]


def test_multiscale_defaults_and_early_execution_validation(tmp_path):
    from multiscale_test_models import source as make_source
    from api.param_defaults import MULTISCALE_REGION_DEFAULTS
    model,_=make_source()
    source=source_file(tmp_path/'source.safetensors',model)
    manager=SimpleNamespace(current_model_info=dict(type='anima',source=str(source['root'])),
        anima_components={'transformer':model},_load_model_lock=threading.RLock())
    value=DepthConversionRequest(model_path=str(source['root']),output_name='compact.safetensors',
        multiscale_regions=[dict(region='middle',width=8)])
    assert value.keep_best and value.selection_interval==DEPTH_CONVERSION_DEFAULTS['selection_interval']
    assert value.multiscale_regions[0].start_block==MULTISCALE_REGION_DEFAULTS['start_block']
    started=threading.Event();release=threading.Event()
    def execute(*args):
        started.set();release.wait(5)
        from core.rewiring.fitting import InitializationCancelled
        raise InitializationCancelled('cancelled')
    with patch('api.routes._fp8_scaled_mm_busy_reason',return_value=None),patch.object(depth_job,'execute',execute):
        job=depth_job.start(manager,value.model_dump())
        assert started.wait(5)
        depth_job.cancel(job['job_id']);release.set();depth_job._thread.join(5)
        assert depth_job.status()['state']=='cancelled'


def test_operator_recipe_defaults_and_validation():
    from api.param_defaults import BLOCK_OPERATOR_DEFAULTS
    value=DepthConversionRequest(model_path='synthetic',output_name='candidate.safetensors',
        replace=[dict(block=2,kind='packed_attention')])
    assert value.replace[0].factor==BLOCK_OPERATOR_DEFAULTS['factor']
    assert value.replace[0].rank==BLOCK_OPERATOR_DEFAULTS['rank']
    for replacement in (dict(block=2,kind='unknown'),dict(block=True,kind='cnn_attention'),
                        dict(block=2,kind='packed_attention',factor=1)):
        with pytest.raises(ValueError):
            DepthConversionRequest(model_path='synthetic',output_name='candidate.safetensors',replace=[replacement])


@pytest.mark.parametrize('method',['linear_fold','none'])
def test_analytical_and_uncompensated_deletion_do_not_require_sgd(method):
    value=DepthConversionRequest(model_path='source',output_name='candidate.safetensors',
        remove=[2],compensation=method,local_updates=0,global_updates=0)
    assert value.compensation==method


@pytest.mark.parametrize('extra',[dict(prompts=['x','x']),dict(prompts=['x','y'],holdout_prompts=2),
    dict(width=513),dict(remove=[2],global_updates=0),dict(precision='fp16'),
    dict(remove=[True]),dict(resume_optimizer='unpaired.pt'),dict(unknown=True)])
def test_invalid_requests_fail_before_execution(extra):
    response=request('POST','/models/depth/convert',json=dict(model_path='synthetic',output_name='new.safetensors',**extra))
    assert response.status_code==422


def test_preview_has_no_cuda_or_mutation(tmp_path):
    model=tiny(aligned=False)
    source=source_file(tmp_path/'source.safetensors',model)
    manager=SimpleNamespace(current_model_info=dict(type='anima',source=str(source['root'])),
        anima_components={'transformer':model},_load_model_lock=threading.RLock())
    before=deepcopy(model.state_dict())
    result=depth_job.preview(manager,dict(model_path=str(source['root']),remove=[2],insert=[]))
    assert result['target_count']==5
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    assert not torch.cuda.is_initialized()


def test_busy_job_cancel_and_gate_release(tmp_path):
    model=tiny(aligned=False)
    source=source_file(tmp_path/'source.safetensors',model)
    manager=SimpleNamespace(current_model_info=dict(type='anima',source=str(source['root'])),
        anima_components={'transformer':model},_load_model_lock=threading.RLock())
    options=DepthConversionRequest(model_path=str(source['root']),output_name='candidate.safetensors',
        remove=[],insert=[dict(before=3,donor=2,count=1)]).model_dump()
    started=threading.Event();release=threading.Event()
    def execute(*args):
        started.set();release.wait(5)
        from core.rewiring.fitting import InitializationCancelled
        if args[-1]():raise InitializationCancelled('cancelled')
        return dict(model_path='private')
    with patch('api.routes._fp8_scaled_mm_busy_reason',return_value=None),patch.object(depth_job,'execute',execute):
        result=depth_job.start(manager,options)
        assert started.wait(5)
        with pytest.raises(Exception,match='already running'):depth_job.start(manager,options)
        depth_job.cancel(result['job_id']);release.set();depth_job._thread.join(5)
        assert depth_job.status()['state']=='cancelled'
        assert model_state_coordinator.snapshot()['mutation'] is None
    with patch('api.routes._fp8_scaled_mm_busy_reason',return_value='training active'):
        with pytest.raises(Exception,match='training active'):depth_job.start(manager,options)


def test_component_replacement_restores_on_failure():
    original=object();student=object()
    native=SimpleNamespace(transformer=original)
    components=dict(transformer=original,ming_native=native)
    with pytest.raises(ValueError):
        with depth_job._using(components,student):
            assert native.transformer is student
            raise ValueError('test')
    assert components['transformer'] is original and native.transformer is original


def test_backend_restart_refuses_active_depth_cleanup():
    from api.routes import restart_backend
    from fastapi import BackgroundTasks,HTTPException
    with patch('api.hybrid_initialization_job.job_is_running',return_value=False),patch.object(depth_job,'status',return_value=dict(state='cancelling')):
        with pytest.raises(HTTPException) as caught:asyncio.run(restart_backend(BackgroundTasks()))
    assert caught.value.status_code==409 and 'depth' in caught.value.detail


@pytest.mark.parametrize('extra',[dict(compensation='unknown'),dict(linear_rank=0),dict(linear_rank=True),
    dict(linear_ridge=0),dict(linear_ridge=-1.),dict(linear_max_delta_norm=0),
    dict(linear_tokens_per_example=15),dict(linear_following='true')])
def test_invalid_analytical_controls_fail_before_worker(extra):
    before=depth_job._thread
    response=request('POST','/models/depth/convert',json=dict(model_path='synthetic',output_name='new.safetensors',remove=[1],**extra))
    assert response.status_code==422 and depth_job._thread is before
