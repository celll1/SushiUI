"""Restart recovery never mistakes an unverified thread for a finished export."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import pytest
import psutil
from core.utils import cpu_job_journal as journal
from moss_offline_job_test_support import isolated_moss_jobs

pytestmark=pytest.mark.usefixtures('isolated_moss_jobs')


def module(kind):
    from api import moss_decoder_rebind_job,moss_decoder_adapter_rebind_job
    return moss_decoder_rebind_job if kind=='decoder' else moss_decoder_adapter_rebind_job


def cold(kind):
    original=module(kind)
    spec=importlib.util.spec_from_file_location('cold_moss_'+kind,original.__file__)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


def request(root,kind):
    return {key:str(root/key) for key in journal.KINDS[kind][1]}


def seed(root,kind,state='running',owner=None):
    job=dict(state=state,phase=state,job_id='a'*32,request=request(root,kind))
    if state=='completed':job.update(path=str(root/'published.safetensors'),report=dict(format='fixture',proof='verified-before-publication'))
    with journal.locked(kind):journal.save(kind,job,replace=True,owner=owner)
    return job


@pytest.mark.parametrize('kind',['decoder','adapter'])
@pytest.mark.parametrize('state',['completed','failed','cancelled'])
def test_terminal_result_recovers_canonical_identity_request_and_report(tmp_path,kind,state):
    expected=seed(tmp_path,kind,state)
    restored=cold(kind)
    value=restored.status()
    assert value==dict(expected,recovered=True)
    value['request']['source_path']='mutated-client-copy'
    assert restored.status()['request']==expected['request']
    assert restored.cancel(expected['job_id'])['state']==state
    with pytest.raises(RuntimeError):restored.cancel('b'*32)


@pytest.mark.parametrize('kind',['decoder','adapter'])
@pytest.mark.parametrize('reason',['missing_thread','dead_pid','reused_pid'])
def test_interrupted_worker_fails_only_after_verified_absence(tmp_path,monkeypatch,kind,reason):
    expected=seed(tmp_path,kind)
    if reason=='dead_pid':
        monkeypatch.setattr(journal.psutil,'Process',lambda pid:(_ for _ in ()).throw(psutil.NoSuchProcess(pid)))
    elif reason=='reused_pid':
        current=psutil.Process(os.getpid()).create_time()
        monkeypatch.setattr(journal.psutil,'Process',lambda pid:SimpleNamespace(create_time=lambda:current+1))
    value=cold(kind).status()
    assert value['state']=='failed' and value['phase']=='interrupted' and value['job_id']==expected['job_id']
    assert value['request']==expected['request'] and value['recovered']
    assert journal.read(kind)['job']['state']=='failed'


@pytest.mark.parametrize('kind',['decoder','adapter'])
@pytest.mark.parametrize('reason',['denied','foreign_live','own_live'])
def test_unverified_or_unowned_live_worker_stays_unknown_and_cannot_be_replaced(tmp_path,monkeypatch,kind,reason):
    expected=seed(tmp_path,kind)
    if reason=='denied':
        monkeypatch.setattr(journal.psutil,'Process',lambda pid:(_ for _ in ()).throw(psutil.AccessDenied(pid)))
    elif reason=='foreign_live':
        value=journal.read(kind);value['owner']['pid']=os.getpid()+12345
        from core.utils.cpu_job_status import write_status
        write_status(journal._paths(kind)[0],value)
        monkeypatch.setattr(journal.psutil,'Process',lambda pid:SimpleNamespace(create_time=lambda:value['owner']['created'],is_running=lambda:True,status=lambda:'running'))
    else:
        monkeypatch.setattr(journal.threading,'enumerate',lambda:[SimpleNamespace(name=journal.KINDS[kind][0]+expected['job_id'],is_alive=lambda:True)])
    restored=cold(kind);before=journal._paths(kind)[0].read_bytes()
    assert restored.status()['state']=='unknown'
    with pytest.raises(RuntimeError):restored.start(request(tmp_path/'new',kind))
    with pytest.raises(RuntimeError):restored.cancel(expected['job_id'])
    assert journal._paths(kind)[0].read_bytes()==before


@pytest.mark.parametrize('kind',['decoder','adapter'])
@pytest.mark.parametrize('corruption',['json','format','request','owner','size','state','error','counter','recovered','duplicate','deep'])
def test_corrupt_journal_blocks_start_without_overwriting_evidence(tmp_path,kind,corruption):
    seed(tmp_path,kind,'completed');path,_=journal._paths(kind);value=json.loads(path.read_text())
    if corruption=='json':path.write_text('{')
    elif corruption=='duplicate':path.write_text(path.read_text().replace('\"format\":', '\"format\": \"duplicate\", \"format\":',1))
    elif corruption=='deep':path.write_text('['*2000+'0'+']'*2000)
    elif corruption=='size':path.write_bytes(b'x'*(4*1024*1024+1))
    else:
        if corruption=='format':value['format']='unknown'
        elif corruption=='request':value['job']['request']['source_path']='relative'
        elif corruption=='owner':value['owner']['created']=float('nan')
        elif corruption=='state':value['job']['state']=[]
        elif corruption=='error':value['job']['error']={'invalid':'React child'}
        elif corruption=='counter':value['job']['current']=True
        else:value['job']['recovered']='yes'
        path.write_text(json.dumps(value))
    before=path.read_bytes();restored=cold(kind)
    assert restored.status()['state']=='unknown'
    with pytest.raises((ValueError,RuntimeError)):restored.start(request(tmp_path/'new',kind))
    assert path.read_bytes()==before


@pytest.mark.parametrize('kind',['decoder','adapter'])
def test_fresh_manager_observes_active_thread_then_persisted_completion(tmp_path,monkeypatch,kind):
    manager=module(kind);entered=threading.Event();release=threading.Event()
    core=__import__('core.models.moss_image.'+('decoder_rebind' if kind=='decoder' else 'decoder_adapter_rebind'),fromlist=['unused'])
    def paths(**options):
        values={key:Path(value) for key,value in options.items()}
        return (*values.values(),None) if kind=='decoder' else values
    # Decoder validate_paths has a fixed source/VAE/destination ordering.
    if kind=='decoder':
        def paths(**options):return Path(options['source_path']),Path(options['vae_path']),Path(options['output_directory']),None
    def export(**options):
        entered.set();assert release.wait(5)
        options['cancel_check']()
        return tmp_path/'published.safetensors',dict(format='fixture')
    monkeypatch.setattr(core,'validate_paths',paths)
    monkeypatch.setattr(core,'export_checkpoint' if kind=='decoder' else 'export_adapter',export)
    queued=manager.start(request(tmp_path,kind));assert entered.wait(5)
    restored=cold(kind)
    try:
        assert restored.status()['state']=='unknown'
        with pytest.raises(RuntimeError):restored.start(request(tmp_path/'new',kind))
    finally:release.set();manager._thread.join(10)
    assert not manager._thread.is_alive()
    result=restored.status();assert result['state']=='completed' and result['job_id']==queued['job_id']
    assert result['report']==dict(format='fixture')


@pytest.mark.parametrize('kind',['decoder','adapter'])
def test_stale_writer_cannot_replace_new_job_identity(tmp_path,kind):
    old=seed(tmp_path,kind,'completed');new=deepcopy(old);new['job_id']='b'*32
    with journal.locked(kind):journal.save(kind,new,replace=True)
    with journal.locked(kind),pytest.raises(RuntimeError):journal.save(kind,old)
    assert journal.read(kind)['job']['job_id']=='b'*32


@pytest.mark.parametrize('kind',['decoder','adapter'])
def test_unreadable_current_journal_drops_old_cached_request_and_output(tmp_path,kind):
    seed(tmp_path,kind,'completed');restored=cold(kind)
    assert restored.status()['state']=='completed'
    path,_=journal._paths(kind);path.write_text('{')
    value=restored.status();assert value['state']=='unknown'
    assert not any(key in value for key in ('request','path','report','job_id'))
    path.unlink()
    assert restored.status()['state']=='unknown'


@pytest.mark.parametrize('kind',['decoder','adapter'])
def test_persist_failure_before_thread_start_preserves_idle_memory(tmp_path,monkeypatch,kind):
    manager=module(kind)
    core=__import__('core.models.moss_image.'+('decoder_rebind' if kind=='decoder' else 'decoder_adapter_rebind'),fromlist=['unused'])
    def paths(**options):
        return (Path(options['source_path']),Path(options['vae_path']),Path(options['output_directory']),None) if kind=='decoder' else {key:Path(value) for key,value in options.items()}
    monkeypatch.setattr(core,'validate_paths',paths)
    with monkeypatch.context() as broken:
        def fail(*args,**kwargs):raise OSError('disk unavailable')
        broken.setattr(journal,'save',fail)
        with pytest.raises(OSError,match='disk unavailable'):manager.start(request(tmp_path,kind))
    assert manager._thread is None and manager.status()=={'state':'idle'}


@pytest.mark.parametrize('kind',['decoder','adapter'])
def test_real_foreign_owner_process_must_exit_before_interruption_is_proven(tmp_path,kind):
    import subprocess,sys
    process=subprocess.Popen([sys.executable,'-c','import sys;sys.stdin.buffer.read(1)'],stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        owner=dict(pid=process.pid,created=psutil.Process(process.pid).create_time(),thread_name=journal.KINDS[kind][0]+'a'*32)
        seed(tmp_path,kind,owner=owner)
        restored=cold(kind);assert process.poll() is None and restored.status()['state']=='unknown'
        process.stdin.close();assert process.wait(timeout=10)==0
        assert restored.status()['state']=='failed'
    finally:
        if process.poll() is None:
            process.stdin.close();process.wait(timeout=10)


@pytest.mark.parametrize('kind',['decoder','adapter'])
def test_public_corrupt_status_is_unknown_and_cancel_is_conflict(tmp_path,kind):
    import asyncio,httpx
    from fastapi import FastAPI
    from api.moss_decoder_rebind_routes import router
    seed(tmp_path,kind);journal._paths(kind)[0].write_text('{')
    app=FastAPI();app.include_router(router,prefix='/api/v1')
    endpoint='/api/v1/models/moss-image/vae-decoder/'+('rebind' if kind=='decoder' else 'rebind-adapter')
    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            result=await client.get(endpoint);assert result.status_code==200 and result.json()['state']=='unknown'
            result=await client.delete(endpoint+'/'+'a'*32);assert result.status_code==409
    asyncio.run(check())


@pytest.mark.parametrize('kind',['decoder','adapter'])
def test_concurrent_managers_accept_only_one_worker(tmp_path,monkeypatch,kind):
    managers=[cold(kind),cold(kind)];release=threading.Event();entered=threading.Event();barrier=threading.Barrier(2);results=[]
    core=__import__('core.models.moss_image.'+('decoder_rebind' if kind=='decoder' else 'decoder_adapter_rebind'),fromlist=['unused'])
    def paths(**options):
        return (Path(options['source_path']),Path(options['vae_path']),Path(options['output_directory']),None) if kind=='decoder' else {key:Path(value) for key,value in options.items()}
    def export(**options):
        entered.set();assert release.wait(10)
        return tmp_path/'published.safetensors',dict(format='fixture')
    monkeypatch.setattr(core,'validate_paths',paths)
    monkeypatch.setattr(core,'export_checkpoint' if kind=='decoder' else 'export_adapter',export)
    def start(index):
        barrier.wait(timeout=5)
        try:results.append(managers[index].start(request(tmp_path/str(index),kind)))
        except RuntimeError as error:results.append(error)
    launchers=[threading.Thread(target=start,args=(index,)) for index in range(2)]
    try:
        for launcher in launchers:launcher.start()
        for launcher in launchers:launcher.join(10);assert not launcher.is_alive()
        assert entered.wait(5) and sum(isinstance(value,dict) for value in results)==1
        assert sum(isinstance(value,RuntimeError) for value in results)==1
        assert sorted(manager.status()['state'] for manager in managers)==['running','unknown']
    finally:
        release.set()
        for launcher in launchers:launcher.join(10)
        for manager in managers:
            if manager._thread is not None:manager._thread.join(10);assert not manager._thread.is_alive()
    assert all(manager.status()['state']=='completed' for manager in managers)


@pytest.mark.parametrize('kind',['decoder','adapter'])
def test_publication_without_terminal_receipt_is_not_inferred_as_complete(tmp_path,kind):
    job=seed(tmp_path,kind)
    destination=Path(job['request']['output_directory']);destination.mkdir()
    artifact=destination/'already-published.safetensors';artifact.write_bytes(b'preserve existing output')
    result=cold(kind).status()
    assert result['state']=='failed' and result['phase']=='interrupted' and 'report' not in result
    assert artifact.read_bytes()==b'preserve existing output'


@pytest.mark.parametrize('kind',['decoder','adapter'])
def test_invalid_result_metadata_does_not_poison_failure_receipt(tmp_path,monkeypatch,kind):
    manager=module(kind)
    core=__import__('core.models.moss_image.'+('decoder_rebind' if kind=='decoder' else 'decoder_adapter_rebind'),fromlist=['unused'])
    def paths(**options):
        return (Path(options['source_path']),Path(options['vae_path']),Path(options['output_directory']),None) if kind=='decoder' else {key:Path(value) for key,value in options.items()}
    monkeypatch.setattr(core,'validate_paths',paths)
    monkeypatch.setattr(core,'export_checkpoint' if kind=='decoder' else 'export_adapter',lambda **kwargs:(tmp_path/'published.safetensors',['invalid report']))
    result=manager.start(request(tmp_path,kind));manager._thread.join(10)
    assert not manager._thread.is_alive()
    recovered=cold(kind).status()
    assert recovered['state']=='failed' and recovered['job_id']==result['job_id'] and 'report' not in recovered
    assert 'report' in recovered['error']
