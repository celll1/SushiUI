"""Real ASGI, persistent CPU-worker identity and source-preserving migrations."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import httpx
import pytest
import torch
from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from api import routes,schema_routes,moss_materialization_job as job
from api.param_defaults import MOSS_MATERIALIZATION_DEFAULTS
from database.models import TrainingBase,TrainingRun


@pytest.fixture
def api(tmp_path,monkeypatch):
    engine=create_engine('sqlite:///'+str(tmp_path/'api.db'),connect_args={'check_same_thread':False})
    TrainingBase.metadata.create_all(engine);factory=sessionmaker(bind=engine)
    with factory() as db:
        db.add(TrainingRun(id=1810,run_name='run',training_method='full_finetune',base_model_path=str(tmp_path/'base'),
            output_dir=str(tmp_path/'run'),total_steps=1,status='completed',config_yaml='original'));db.commit()
    def database():
        with factory() as db:yield db
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1');app.include_router(schema_routes.router,prefix='/api/v1')
    app.dependency_overrides[routes.get_training_db]=database
    app.dependency_overrides[routes.get_datasets_db]=database
    monkeypatch.setattr(routes.training_process_manager,'is_live',lambda _:False)
    monkeypatch.setattr(routes.training_process_manager,'get_process',lambda _:None)
    async def request(verb,path,**kwargs):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.request(verb,'/api/v1'+path,**kwargs)
    return request,factory


async def wait(request):
    deadline=time.monotonic()+90
    while time.monotonic()<deadline:
        response=await request('GET','/training/runs/1810/materialize');assert response.status_code==200
        value=response.json()
        if value['process_live'] is False and value['state'] in job.TERMINAL:return value
        await asyncio.sleep(.05)
    raise AssertionError('CPU migration did not reach a verified terminal state')




def prepared_api(root,monkeypatch,sharded=False):
    from moss_image_materialization_test import source,owner,cpu_backend
    from moss_image_control_training_test import dataset,train
    cpu_backend(monkeypatch);source(root,'native');trainer=owner(root,root/'run','prefetch_bf16')
    if sharded:
        import core.models.common.quantized_export as storage
        monkeypatch.setattr(storage,'DEFAULT_EXPORT_SHARD_BYTES',350000)
    train(trainer,dataset(root),total_steps=1,save_every_n_steps=1,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    from api.training_export_job import latest_complete_checkpoint
    return latest_complete_checkpoint(root/'run','run')


@pytest.mark.parametrize('sharded',[False,True])
def test_actual_public_worker_completion_preserves_source_and_rng(tmp_path,api,monkeypatch,sharded):
    request,_=api;source=prepared_api(tmp_path,monkeypatch,sharded);before=hashlib.sha256(source.read_bytes()).hexdigest();rng=torch.get_rng_state().clone()
    async def exercise():
        defaults=await request('GET','/schema/moss-materialization-defaults');assert defaults.json()==MOSS_MATERIALIZATION_DEFAULTS
        started=await request('POST','/training/runs/1810/materialize',json=dict(checkpoint=source.name,cpu_threads=1))
        assert started.status_code==202,started.text
        result=await wait(request);assert result['state']=='completed',result
        assert result['cuda_initialized'] is False
        return result
    result=asyncio.run(exercise());assert Path(result['path']).is_file()
    assert Path(result['path']).is_relative_to(tmp_path/'run'/'exports'/'materialize')
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before and torch.equal(torch.get_rng_state(),rng)
    from core.models.moss_image.loader import load_components
    assert load_components(result['path'],torch_dtype=torch.float32)['provenance']['weight_materialization']['targets']
    assert not torch.cuda.is_initialized()


def test_restart_recovery_cancel_and_mutation_guards(tmp_path,api,monkeypatch):
    request,factory=api;source=prepared_api(tmp_path,monkeypatch);before=hashlib.sha256(source.read_bytes()).hexdigest()
    async def exercise():
        started=await request('POST','/training/runs/1810/materialize',json={});assert started.status_code==202,started.text
        with job._lock:job._processes.clear()
        status=(await request('GET','/training/runs/1810/materialize')).json();assert status['process_live'] is True,status
        requests=[('POST','/training/runs/1810/materialize',{}),('POST','/training/runs/1810/materialize',{}),('POST','/training/runs/1810/start',None),
            ('DELETE','/training/runs/1810',None),('POST','/training/runs/1810/export',{}),
            ('PATCH','/training/runs/1810/config',dict(config_yaml='changed')),('POST','/training/runs/1810/config/reload',None),
            ('PUT','/training/runs/1810',dict(base_model_path=str(tmp_path/'base'),training_method='full_finetune',run_name='run',dataset_configs=[],full_finetune_dequantize_int8_base=True))]
        for verb,path,body in requests:
            response=await request(verb,path,**({} if body is None else dict(json=body)));assert response.status_code==409,(path,response.text)
        assert (await request('POST','/training/runs/1810/materialize/cancel',json=dict(job_id=status['job_id']))).status_code==200
        result=await wait(request);assert result['state']=='cancelled',result
    asyncio.run(exercise());assert hashlib.sha256(source.read_bytes()).hexdigest()==before
    with factory() as db:
        run=db.query(TrainingRun).filter_by(id=1810).one();assert run.config_yaml=='original' and run.status=='completed'


@pytest.mark.parametrize('body',[dict(ridge=.01),dict(calibration_manifest='x'),dict(cpu_threads=True),dict(cpu_threads=0),
    dict(cpu_threads=65),dict(ridge=True,calibration_manifest='x'),dict(checkpoint=''),dict(extra=True)])
def test_invalid_request_is_prelaunch(tmp_path,api,body):
    request,_=api
    result=asyncio.run(request('POST','/training/runs/1810/materialize',json=body))
    assert result.status_code==422,result.text
    assert not (tmp_path/'run'/'exports').exists()


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_non_full_refused(tmp_path,api,method):
    request,factory=api
    with factory() as db:db.query(TrainingRun).filter_by(id=1810).one().training_method=method;db.commit()
    assert asyncio.run(request('POST','/training/runs/1810/materialize',json={})).status_code==400
    assert not (tmp_path/'run'/'exports').exists()


@pytest.mark.parametrize('state',['running','starting','pending','failed'])
def test_busy_training_refused(tmp_path,api,state):
    request,factory=api
    with factory() as db:db.query(TrainingRun).filter_by(id=1810).one().status=state;db.commit()
    assert asyncio.run(request('POST','/training/runs/1810/materialize',json={})).status_code==409
    assert not (tmp_path/'run'/'exports').exists()


def test_pid_reuse_and_access_denial_are_not_completion(tmp_path,monkeypatch):
    base=tmp_path/'exports'/'materialize';folder=base/('a'*32);folder.mkdir(parents=True)
    job.write_status(base/'latest.json',dict(job_id=folder.name))
    import psutil
    value=dict(job_id=folder.name,state='running',pid=os.getpid(),process_created_at=psutil.Process().create_time()+1000)
    job.write_status(folder/'status.json',value)
    assert job.status(tmp_path)['state']=='failed' and not job.busy(tmp_path)
    value['process_created_at']=psutil.Process().create_time();job.write_status(folder/'status.json',value)
    assert job.status(tmp_path)['state']=='running' and job.busy(tmp_path)
    def denied(pid):raise psutil.AccessDenied(pid)
    monkeypatch.setattr(job.psutil,'Process',denied)
    assert job.status(tmp_path)['state']=='unknown' and job.status(tmp_path)['process_live'] is None
    with pytest.raises(RuntimeError):job.require_idle(tmp_path)


def test_schema_and_request_defaults_match_openapi():
    import yaml
    specification=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    assert routes.MossMaterializationRequest().model_dump()==MOSS_MATERIALIZATION_DEFAULTS
    fields=specification['components']['schemas']['MossMaterializationRequest']['properties']
    assert {name:field['default'] for name,field in fields.items()}==MOSS_MATERIALIZATION_DEFAULTS
    for path,methods in [('/training/runs/{run_id}/materialize',['get','post']),('/training/runs/{run_id}/materialize/cancel',['post']),('/schema/moss-materialization-defaults',['get'])]:
        assert set(methods)<=specification['paths'][path].keys()



def test_status_writer_retries_transient_windows_reader_lock(tmp_path,monkeypatch):
    import core.utils.cpu_job_status as document
    target=tmp_path/'status.json';replace=document.os.replace;attempts=[]
    def locked(source,destination):
        attempts.append(1)
        if len(attempts)<4:raise PermissionError('reader still holds the destination')
        replace(source,destination)
    monkeypatch.setattr(document.os,'replace',locked)
    job.write_status(target,dict(state='running'))
    assert len(attempts)==4 and json.loads(target.read_text())['state']=='running'



def test_cpu_worker_bootstrap_never_imports_api_or_models_before_cancel(tmp_path):
    import subprocess,sys,textwrap
    folder=tmp_path/('b'*32);folder.mkdir();(folder/'cancel').touch()
    repo=Path(__file__).resolve().parents[2]
    command=[str(repo/'tools'/'materialize_moss_image.py'),str(tmp_path/'missing.safetensors'),str(folder/'model'),
        '--job-status',str(folder/'status.json'),'--cancel-file',str(folder/'cancel')]
    script=textwrap.dedent(f"""
        import sys,runpy,importlib.abc,json
        class Fence(importlib.abc.MetaPathFinder):
            def find_spec(self,fullname,path=None,target=None):
                if fullname=='api' or fullname.startswith(('api.','torch','core.models')):
                    raise AssertionError('Forbidden pre-cancel import: '+fullname)
        sys.meta_path.insert(0,Fence())
        sys.argv={command!r}
        try:runpy.run_path(sys.argv[0],run_name='__main__')
        except SystemExit as exc:assert exc.code==130,exc.code
        assert 'api' not in sys.modules and 'torch' not in sys.modules
        print('CPU_BOOTSTRAP_OK')
    """)
    result=subprocess.run([sys.executable,'-c',script],cwd=repo,capture_output=True,encoding='utf-8',timeout=30)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert 'CPU_BOOTSTRAP_OK' in result.stdout
    assert json.loads((folder/'status.json').read_text())['state']=='cancelled'



def test_stale_cancel_cannot_stop_newer_job(tmp_path,api):
    request,_=api;root=tmp_path/'run';base=root/'exports'/'materialize';folder=base/('c'*32);folder.mkdir(parents=True)
    import psutil
    job.write_status(base/'latest.json',dict(job_id=folder.name))
    job.write_status(folder/'status.json',dict(job_id=folder.name,state='running',pid=os.getpid(),process_created_at=psutil.Process().create_time()))
    result=asyncio.run(request('POST','/training/runs/1810/materialize/cancel',json=dict(job_id='b'*32)))
    assert result.status_code==409 and not (folder/'cancel').exists()
    assert asyncio.run(request('POST','/training/runs/1810/materialize/cancel',json={})).status_code==422



def test_live_child_keeps_run_locked_after_launcher_exit(tmp_path):
    import psutil
    root=tmp_path.resolve();base=root/'exports'/'materialize';folder=base/('d'*32);folder.mkdir(parents=True)
    job.write_status(base/'latest.json',dict(job_id=folder.name))
    job.write_status(folder/'status.json',dict(job_id=folder.name,state='running',pid=os.getpid(),process_created_at=psutil.Process().create_time()))
    key=(str(root),folder.name)
    job._processes[key]=SimpleNamespace(poll=lambda:0)
    try:
        assert job.status(root)['process_live'] is True and job.status(root)['state']=='running'
        with pytest.raises(RuntimeError):job.require_idle(root)
    finally:job._processes.pop(key,None)



def test_optimized_worker_refuses_initialized_cuda_before_model_import(tmp_path):
    import subprocess,sys,textwrap
    repo=Path(__file__).resolve().parents[2]
    command=[str(repo/'tools'/'materialize_moss_image.py'),str(tmp_path/'missing.safetensors'),str(tmp_path/'output')]
    script=textwrap.dedent(f"""
        import sys,runpy,importlib.abc,torch
        torch.cuda.is_initialized=lambda:True
        class Fence(importlib.abc.MetaPathFinder):
            def find_spec(self,fullname,path=None,target=None):
                if fullname=='api' or fullname.startswith(('api.','core.models')):
                    raise AssertionError('Model/API imported before CUDA rejection')
        sys.meta_path.insert(0,Fence());sys.argv={command!r};caught=False
        try:runpy.run_path(sys.argv[0],run_name='__main__')
        except RuntimeError as exc:
            if str(exc)!='CPU worker initialized CUDA unexpectedly':raise
            caught=True
        if not caught:raise AssertionError('Missing explicit CUDA guard under -O')
        print('OPTIMIZED_CPU_GUARD_OK')
    """)
    result=subprocess.run([sys.executable,'-O','-c',script],cwd=repo,capture_output=True,encoding='utf-8',timeout=30)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert 'OPTIMIZED_CPU_GUARD_OK' in result.stdout and not (tmp_path/'output').exists()



def test_missing_child_identity_is_unknown_even_if_launcher_exits(tmp_path):
    root=tmp_path.resolve();base=root/'exports'/'materialize';folder=base/('e'*32);folder.mkdir(parents=True)
    job.write_status(base/'latest.json',dict(job_id=folder.name));job.write_status(folder/'status.json',dict(job_id=folder.name,state='queued'))
    key=(str(root),folder.name);job._processes[key]=SimpleNamespace(poll=lambda:0)
    try:
        value=job.status(root);assert value['state']=='unknown' and value['process_live'] is None
        with pytest.raises(RuntimeError):job.require_idle(root)
    finally:job._processes.pop(key,None)


def test_post_publication_cancellation_does_not_relabel_a_complete_result(tmp_path,monkeypatch):
    import runpy,sys
    import core.models.moss_image.materialization as conversion
    repo=Path(__file__).resolve().parents[2];folder=tmp_path/('f'*32);folder.mkdir()
    cancel_file=folder/'cancel';target=folder/'model'/'complete.safetensors'
    def completed(*args,**kwargs):
        target.parent.mkdir();target.write_bytes(b'published test result');cancel_file.touch()
        return target,dict(version=1)
    monkeypatch.setattr(conversion,'export_checkpoint',completed)
    monkeypatch.setattr(sys,'argv',[str(repo/'tools'/'materialize_moss_image.py'),str(tmp_path/'source.safetensors'),str(folder/'model'),
        '--job-status',str(folder/'status.json'),'--cancel-file',str(cancel_file)])
    tool=runpy.run_path(str(repo/'tools'/'materialize_moss_image.py'),run_name='materialization_cli_test')
    assert tool['main']()==0
    assert json.loads((folder/'status.json').read_text())['state']=='completed' and target.exists()



def test_native_io_worker_blocks_materialization_before_source_inspection(tmp_path,api):
    from api import moss_native_io_job as native
    import psutil
    request,_=api;root=tmp_path/'run';base=root/'exports'/'native_io';folder=base/('9'*32);folder.mkdir(parents=True)
    native.write_status(base/'latest.json',dict(job_id=folder.name))
    native.write_status(folder/'status.json',dict(job_id=folder.name,state='running',pid=os.getpid(),process_created_at=psutil.Process().create_time()))
    response=asyncio.run(request('POST','/training/runs/1810/materialize',json={}))
    assert response.status_code==409 and not (root/'exports'/'materialize').exists()
