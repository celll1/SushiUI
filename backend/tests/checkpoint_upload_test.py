"""No-network Hub outbox, retention, retry and public persistence contracts."""
from copy import deepcopy
import hashlib
from itertools import count
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from api.param_defaults import TRAINING_DEFAULTS
from core.training import checkpoint_upload as hub


def owner(tmp_path, **values):
    trainer = SimpleNamespace(output_dir=tmp_path, run_name='example', run_id=185)
    hub.configure(trainer, dict(hf_upload_enabled=True, hf_upload_account='org', **values))
    return trainer


def queue(trainer, step=1, data=b'model'):
    path = trainer.output_dir / f'model_step_{step:06d}.safetensors'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    assert hub.enqueue(trainer, step, [path], spawn=lambda root: None)
    root = trainer.output_dir / '.hf_upload'
    return root, hub._read(root / 'pending.json'), path


def test_missing_account_refuses_upload_but_training_config_survives(tmp_path, capsys):
    trainer = SimpleNamespace(output_dir=tmp_path, run_name='example')
    hub.configure(trainer, dict(hf_upload_enabled=True))
    assert not hub.enqueue(trainer, 1, [])
    assert 'training continues' in capsys.readouterr().out and not (tmp_path / '.hf_upload').exists()
    assert hub.settings({}) == {key: TRAINING_DEFAULTS[key] for key in hub.KEYS}


def test_repository_name_fallback_and_account_are_separate():
    assert hub.repository(hub.settings(dict(hf_upload_account='org')), 'example') == 'org/example'
    with pytest.raises(ValueError): hub.repository(hub.settings(dict(hf_upload_account='org', hf_upload_repo_name='other/name')), 'run')


def test_public_schema_defaults_match_single_owner():
    import yaml
    from api.routes import TrainingRunCreateRequest
    from api.arch_capabilities import TRAINING_FEATURE_PARAMS
    schema=yaml.safe_load((Path(__file__).parents[2]/'openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['TrainingRunCreateRequest']['properties']
    for key in hub.KEYS:
        assert schema[key]['default']==TRAINING_DEFAULTS[key]==TrainingRunCreateRequest.model_fields[key].get_default()
    assert schema['hf_upload_gated']['enum']==['off','auto','manual']
    assert set(TRAINING_FEATURE_PARAMS['hf_checkpoint_upload'])==set(hub.KEYS)


@pytest.mark.parametrize('field,value',[('hf_upload_keep_last',0),('hf_upload_keep_last',True),
    ('hf_upload_max_retries',-1),('hf_upload_retry_cooldown_seconds',0),('hf_upload_gated',False),('hf_upload_private','false')])
def test_invalid_raw_yaml_disables_publication_without_failing_training(tmp_path,field,value):
    trainer=SimpleNamespace(output_dir=tmp_path,run_name='example')
    hub.configure(trainer,dict(hf_upload_enabled=True,hf_upload_account='org',**{field:value}))
    assert not hub.enqueue(trainer,1,[]) and trainer._hf_upload_settings['hf_upload_enabled'] is False


def test_pins_saved_checkpoint_without_copying_before_local_pruning(tmp_path):
    trainer=owner(tmp_path);root,job,path=queue(trainer)
    staged=root/'jobs'/job['id']/path.name
    assert staged.stat().st_ino==path.stat().st_ino
    files=hub._hash_files(root,job)
    assert staged.stat().st_ino==path.stat().st_ino
    assert staged.read_bytes()==b'model' and files[0]['sha256']==hashlib.sha256(b'model').hexdigest()
    path.unlink();assert staged.is_file()


@pytest.mark.parametrize('fail',[False,True])
@pytest.mark.parametrize('kind',['periodic','final','interrupted'])
def test_actual_shared_bundle_notifies_only_after_complete_save(tmp_path,monkeypatch,fail,kind):
    from core.training.base_trainer import BaseTrainer
    launched=[];monkeypatch.setattr(hub,'_spawn',lambda root:launched.append(root))
    class Tiny:
        run_id=None;run_name='example';output_dir=tmp_path
        _save_checkpoint_bundle=BaseTrainer._save_checkpoint_bundle
        _begin_checkpoint_bundle=BaseTrainer._begin_checkpoint_bundle
        _note_checkpoint_bundle_stage=BaseTrainer._note_checkpoint_bundle_stage
        _get_sorted_checkpoints=BaseTrainer._get_sorted_checkpoints
        _record_checkpoint_db_row=lambda *a,**kw:None
        save_optimizer_state=lambda *a,**kw:None
        save_ema_state=lambda *a,**kw:None
        _save_ema_checkpoint=lambda *a,**kw:None
        def save_checkpoint(self,step,epoch):(tmp_path/f'example_step_{step:06d}.safetensors').write_bytes(b'synthetic-model')
        def save_training_state(self,**kw):
            if fail:raise OSError('partial save')
    trainer=Tiny();hub.configure(trainer,dict(hf_upload_enabled=True,hf_upload_account='org'))
    if fail:
        with pytest.raises(OSError):trainer._save_checkpoint_bundle(1,0,0,1,save_kind=kind)
        assert not launched and not (tmp_path/'.hf_upload').exists()
    else:
        trainer._save_checkpoint_bundle(1,0,0,1,save_kind=kind)
        if kind=='interrupted':assert not launched and not (tmp_path/'.hf_upload').exists()
        else:assert len(launched)==1 and hub._read(tmp_path/'.hf_upload/pending.json')['step']==1


def test_pending_latest_only_and_active_is_preserved(tmp_path):
    trainer=owner(tmp_path);root,active,_=queue(trainer,1)
    hub._write(root/'active.json',active);(root/'pending.json').unlink()
    _,old,_=queue(trainer,2);_,latest,_=queue(trainer,3)
    assert not (root/'jobs'/old['id']).exists()
    assert {p.name for p in (root/'jobs').iterdir()}=={active['id'],latest['id']}


def test_unsafe_paths_and_changed_sources_never_publish(tmp_path):
    trainer=owner(tmp_path);root,job,path=queue(trainer)
    path.write_bytes(b'changed')
    with pytest.raises(hub.UploadRefused):hub._hash_files(root,job)
    job['id']='../escape'
    with pytest.raises(hub.UploadRefused):hub._hash_files(root,job)
    assert not hub.enqueue(trainer,2,[tmp_path/'optimizer.pt'],spawn=lambda root:None)


class Remote:
    def __init__(self, failures=()): self.failures=list(failures);self.calls=0
    def publish(self,config,job,files,*,report=None):
        self.calls+=1
        if self.failures:raise self.failures.pop(0)
        return dict(repo=config['repo'],step=job['step'],checkpoints=1,history_compacted=True)


def test_active_and_pending_keep_their_own_repository_settings(tmp_path):
    trainer=owner(tmp_path);root,active,_=queue(trainer,1)
    hub._write(root/'active.json',active);(root/'pending.json').unlink()
    hub.configure(trainer,dict(hf_upload_enabled=True,hf_upload_account='other',hf_upload_keep_last=2))
    queue(trainer,2)
    seen=[]
    class Recorder(Remote):
        def publish(self,config,job,files,*,report=None):
            seen.append((job['step'],config['repo'],config['settings']['hf_upload_keep_last']))
            return super().publish(config,job,files)
    hub.run_worker(root,remote=Recorder(),alive=lambda pid:False)
    assert seen==[(1,'org/example',1),(2,'other/example',2)]


def test_transient_retries_are_bounded_and_network_is_worker_only(tmp_path):
    trainer=owner(tmp_path,hf_upload_retry_cooldown_seconds=1);root,job,_=queue(trainer)
    waits=[];remote=Remote([ConnectionError(),ConnectionError()])
    hub.run_worker(root,remote=remote,sleep=waits.append,alive=lambda pid:False)
    assert waits==[1,2] and remote.calls==3
    assert hub.status(tmp_path)['state']=='completed' and not (root/'active.json').exists()


def test_exhaustion_and_explicit_retry_preserve_latest_job(tmp_path):
    trainer=owner(tmp_path,hf_upload_max_retries=1,hf_upload_retry_cooldown_seconds=1);root,job,_=queue(trainer)
    remote=Remote([ConnectionError(),ConnectionError()]);waits=[]
    hub.run_worker(root,remote=remote,sleep=waits.append,alive=lambda pid:False)
    assert remote.calls==2 and hub.status(tmp_path)['state']=='blocked' and hub.status(tmp_path)['retry_exhausted']
    assert hub._read(root/'active.json')['attempts']==2
    assert hub.retry(tmp_path,spawn=lambda root:None)
    hub.run_worker(root,remote=Remote(),alive=lambda pid:False)
    assert hub.status(tmp_path)['state']=='completed'


def test_auth_failure_does_not_retry_or_lose_snapshot(tmp_path):
    error=RuntimeError('secret must not enter status');error.response=SimpleNamespace(status_code=401)
    root,job,_=queue(owner(tmp_path));remote=Remote([error]);waits=[]
    hub.run_worker(root,remote=remote,sleep=waits.append,alive=lambda pid:False)
    assert remote.calls==1 and not waits and hub.status(tmp_path)['error_code']=='401'
    current=hub._read(root/'active.json')
    assert 'secret' not in json.dumps(hub.status(tmp_path)) and hub._artifact_path(root,current,current['files'][0]['name']).is_file()


def test_explicit_retry_prefers_newest_pending_checkpoint(tmp_path):
    trainer=owner(tmp_path);root,old,_=queue(trainer,1)
    hub.run_worker(root,remote=Remote([hub.UploadRefused('authorization')]),alive=lambda pid:False)
    _,latest,_=queue(trainer,2)
    assert hub.retry(tmp_path,spawn=lambda root:None)
    assert hub._read(root/'active.json')['id']==latest['id']
    hub.run_worker(root,remote=Remote(),alive=lambda pid:False)
    assert hub.status(tmp_path)['step']==2


class Api:
    def __init__(self):
        self.tree={'.gitattributes':b'attrs'};self.sha='0';self.history=[];self.tags=[];self.branches=['main'];self.pulls=[];self.settings=[];self.missing=False;self.fail_after_commit=False;self.private=False;self.gated=False;self.lfs={};self.deleted_lfs=[];self.commit_count=0
    def repo_info(self,*a,**kw):
        if self.missing:
            import httpx
            from huggingface_hub.errors import RepositoryNotFoundError
            raise RepositoryNotFoundError('not found', response=httpx.Response(404,request=httpx.Request('GET','https://huggingface.co/api/models/org/example')))
        return SimpleNamespace(sha=self.sha,private=self.private,gated=self.gated,siblings=[SimpleNamespace(rfilename=name,size=len(data),blob_id=hashlib.sha1(data).hexdigest(),lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith('.safetensors') else None) for name,data in self.tree.items()])
    def list_repo_refs(self,*a,**kw):
        return SimpleNamespace(branches=[SimpleNamespace(name=name) for name in self.branches],tags=self.tags,pull_requests=self.pulls)
    def create_repo(self,*a,**kw):self.missing=False;self.private=kw.get('private',False);self.settings.append(('create',kw))
    def update_repo_settings(self,*a,**kw):self.gated=kw.get('gated',self.gated);self.settings.append(('update',kw))
    def create_commit(self,*a,operations,**kw):
        assert kw['parent_commit']==self.sha
        from huggingface_hub import CommitOperationAdd
        current=dict(self.tree)
        for op in operations:
            if isinstance(op,CommitOperationAdd):current[op.path_in_repo]=op.path_or_fileobj if isinstance(op.path_or_fileobj,bytes) else Path(op.path_or_fileobj).read_bytes()
            else:current.pop(op.path_in_repo)
        for name,data in current.items():
            if name.endswith('.safetensors'):
                oid=hashlib.sha256(data).hexdigest()
                self.lfs[oid]=SimpleNamespace(file_oid=oid,size=len(data),filename=name)
        self.commit_count+=1
        self.tree=current;self.sha=str(int(self.sha)+1);self.history.append(deepcopy(current))
        if self.fail_after_commit:self.fail_after_commit=False;raise ConnectionError('lost response')
    def super_squash_history(self,*a,**kw):self.history=[deepcopy(self.tree)];self.sha=str(int(self.sha)+1)
    def list_repo_commits(self,*a,**kw):return self.history
    def list_lfs_files(self,*a,**kw):return list(self.lfs.values())
    def permanently_delete_lfs_files(self,repo,files,**kw):
        assert kw['rewrite_history'] is False
        for item in files:
            assert not any(hashlib.sha256(data).hexdigest()==item.file_oid for name,data in self.tree.items() if name.endswith('.safetensors'))
            self.deleted_lfs.append(item.file_oid);self.lfs.pop(item.file_oid,None)


class MockHub(hub.HubRemote):
    def _manifest(self,repo,revision):return json.loads(self.api.tree[hub.MANIFEST])


def test_worker_reports_local_bytes_and_publication_phases(tmp_path, monkeypatch):
    data = b'a' * (2 ** 20 + 17)
    root, _, _ = queue(owner(tmp_path, hf_upload_squash_history=True), data=data)
    snapshots = []
    write = hub._write

    def record(path, value):
        write(path, value)
        if path.name == 'status.json':
            snapshots.append(value)

    monkeypatch.setattr(hub, '_write', record)
    monkeypatch.setattr(hub, 'time', SimpleNamespace(monotonic=count().__next__, time=time.time))
    hub.run_worker(root, remote=MockHub(root, api=Api()), alive=lambda pid: False)
    hashing = [item for item in snapshots if item['state'] == 'hashing']
    assert [item['bytes_hashed'] for item in hashing] == [0, 2 ** 20, len(data)]
    assert all(item['bytes_total'] == len(data) for item in hashing)
    publication = [item for item in snapshots if item['state'] == 'uploading']
    assert [item['phase'] for item in publication] == [
        'checking_repository', 'publishing', 'verifying', 'compacting_history', 'reclaiming_storage']
    assert all(item['attempt'] == 1 and 'bytes_hashed' not in item for item in publication)
    final = hub.status(tmp_path, include_queue=True)
    assert final['state'] == 'completed' and 'phase' not in final and 'queued_step' not in final
    assert final['files'][0]['sha256'] == hashlib.sha256(data).hexdigest()
    events = [json.loads(line)['state'] for line in (root / 'events.jsonl').read_text().splitlines()]
    assert events == ['queued', 'hashing', 'uploading', 'completed']


def test_status_keeps_next_upload_visible_across_worker_handoff(tmp_path):
    trainer = owner(tmp_path)
    root, first, _ = queue(trainer, step=1)
    (root / 'pending.json').replace(root / 'active.json')
    _, second, _ = queue(trainer, step=2)
    hub._status(root, 'completed', id=first['id'], step=1)
    assert hub.status(tmp_path, include_queue=True)['queued_step'] == 2
    (root / 'pending.json').replace(root / 'active.json')
    assert hub.status(tmp_path, include_queue=True)['queued_step'] == 2
    hub._status(root, 'hashing', id=second['id'], step=2)
    assert 'queued_step' not in hub.status(tmp_path, include_queue=True)


@pytest.mark.parametrize('keep',[1,2])
def test_keep_count_subdirectories_and_history_reclamation(tmp_path,keep):
    trainer=owner(tmp_path,hf_upload_keep_last=keep);api=Api();root=None
    for step in (1,2,3):
        root,job,path=queue(trainer,step,bytes([step]));files=hub._hash_files(root,job)
        result=MockHub(root,api).publish(hub._read(root/'config.json'),job,files)
        assert result['checkpoints']==min(step,keep) and result['history_compacted'] and len(api.history)==1
        assert result['lfs_reclamation_verified'] and len(api.lfs)==min(step,keep)
        assert len([name for name in api.tree if name.startswith('checkpoints/')])==min(step,keep)
    assert all(name.startswith('checkpoints/step-') for name in api.tree if name.endswith('.safetensors'))


def test_lost_commit_response_is_reconciled_without_duplicate_commit(tmp_path):
    root,job,_=queue(owner(tmp_path));api=Api();api.fail_after_commit=True;remote=MockHub(root,api);config=hub._read(root/'config.json');files=hub._hash_files(root,job)
    with pytest.raises(ConnectionError):remote.publish(config,job,files)
    remote.publish(config,job,files)
    assert len(api.history)==1 and len(json.loads(api.tree[hub.MANIFEST])['checkpoints'])==1


@pytest.mark.parametrize('case',['tag','branch','pr','owner','unmanaged'])
def test_shared_or_unmanaged_repositories_are_never_rewritten(tmp_path,case):
    root,job,_=queue(owner(tmp_path));api=Api();remote=MockHub(root,api)
    if case=='tag':api.tags=['saved']
    elif case=='branch':api.branches.append('other')
    elif case=='pr':api.pulls=['pr/1']
    elif case=='owner':api.tree[hub.MANIFEST]=json.dumps(dict(version=1,owner='other',checkpoints=[])).encode()
    elif case=='unmanaged':api.tree['other.safetensors']=b'keep'
    before=deepcopy(api.tree)
    with pytest.raises(hub.UploadRefused):remote.publish(hub._read(root/'config.json'),job,hub._hash_files(root,job))
    assert api.tree==before and not api.history


def test_visibility_and_gating_only_apply_to_new_repositories(tmp_path):
    root,job,_=queue(owner(tmp_path,hf_upload_private=True,hf_upload_gated='manual'));api=Api();remote=MockHub(root,api);config=hub._read(root/'config.json');files=hub._hash_files(root,job)
    remote.publish(config,job,files);assert not api.settings
    api=Api();api.missing=True;MockHub(root,api).publish(config,job,files)
    assert api.settings[0][1]['private'] is True and api.settings[1][1]['gated']=='manual'


def test_remote_file_hash_is_verified_before_history_compaction(tmp_path):
    root,job,_=queue(owner(tmp_path));api=Api();info=api.repo_info
    def wrong(*a,**kw):
        result=info(*a,**kw)
        if kw.get('files_metadata'):
            for member in result.siblings:
                if member.lfs:member.lfs.sha256='wrong'
        return result
    api.repo_info=wrong
    with pytest.raises(hub.UploadRefused,match='hash_mismatch'):
        MockHub(root,api).publish(hub._read(root/'config.json'),job,hub._hash_files(root,job))
    assert api.sha=='1'


def test_new_repo_gating_failure_is_retried_after_creation(tmp_path):
    root,job,_=queue(owner(tmp_path,hf_upload_gated='manual',hf_upload_retry_cooldown_seconds=1))
    api=Api();api.missing=True;original=api.update_repo_settings;calls=[]
    def update(*a,**kw):
        calls.append(1)
        if len(calls)==1:raise ConnectionError('transient')
        return original(*a,**kw)
    api.update_repo_settings=update
    hub.run_worker(root,remote=MockHub(root,api),sleep=lambda value:None,alive=lambda pid:False)
    assert len(calls)==2 and hub.status(tmp_path)['state']=='completed'
    assert hub._read(root/'last_success.json')['checkpoints']==1


def test_unknown_creation_cannot_publish_before_requested_gating_is_verified(tmp_path):
    root,job,_=queue(owner(tmp_path,hf_upload_gated='manual',hf_upload_retry_cooldown_seconds=1))
    api=Api();api.missing=True;original=api.create_repo
    def lost(*a,**kw):original(*a,**kw);raise ConnectionError('lost creation response')
    api.create_repo=lost
    hub.run_worker(root,remote=MockHub(root,api),sleep=lambda value:None,alive=lambda pid:False)
    assert hub.status(tmp_path)['state']=='blocked' and hub.status(tmp_path)['error_code']=='creation_outcome_settings_unverified'
    assert not api.history and not any(name.endswith('.safetensors') for name in api.tree)
    trainer=owner(tmp_path,hf_upload_gated='manual',hf_upload_retry_cooldown_seconds=1)
    queue(trainer,2);assert hub.retry(tmp_path,spawn=lambda root:None)
    hub.run_worker(root,remote=MockHub(root,api),sleep=lambda value:None,alive=lambda pid:False)
    assert not api.history and hub.status(tmp_path)['error_code']=='creation_outcome_settings_unverified'


def test_disable_prevents_pending_network_work(tmp_path):
    trainer=owner(tmp_path);root,job,_=queue(trainer);remote=Remote()
    hub.configure(trainer,{})
    hub.run_worker(root,remote=remote,alive=lambda pid:False)
    assert remote.calls==0 and hub.status(tmp_path)['state']=='disabled'


def test_real_worker_process_imports_no_torch(tmp_path):
    import os,subprocess,sys
    root,job,_=queue(owner(tmp_path))
    script='''
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from core.training.checkpoint_upload import run_worker
class Remote:
 def publish(self,config,job,files,*,report=None):return dict(repo=config['repo'],step=job['step'],checkpoints=1)
run_worker(Path(sys.argv[2]),remote=Remote(),alive=lambda pid:False)
assert 'torch' not in sys.modules
print('CPU_ONLY_WORKER_COMPLETE')
'''
    python=Path(sys.prefix)/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    result=subprocess.run([str(python),'-c',script,str(Path(__file__).parents[1]),str(root)],capture_output=True,text=True,check=True)
    assert 'CPU_ONLY_WORKER_COMPLETE' in result.stdout and hub.status(tmp_path)['state']=='completed'


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet','vae_decoder'])
def test_create_edit_yaml_defaults_and_presets_roundtrip(method):
    import yaml
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    values=dict(hf_upload_enabled=True,hf_upload_account='org',hf_upload_repo_name='',hf_upload_keep_last=1,
        hf_upload_private=True,hf_upload_gated='manual',hf_upload_max_retries=2,hf_upload_retry_cooldown_seconds=7,hf_upload_squash_history=True)
    request=TrainingRunCreateRequest(run_name='example',base_model_path='base.safetensors',training_method=method,total_steps=2,seed=185,**values)
    generator=getattr(TrainingConfigGenerator,'generate_'+('vae' if method=='vae_decoder' else method)+'_config')
    config=yaml.safe_load(generator(request.model_dump(),run_name='example',base_model_path='base.safetensors',output_dir='synthetic'))
    process=config['config']['process'][0]
    assert {key:process['save'][key] for key in values}==values
    extracted=_extract_request_params_from_yaml(process,method)
    assert {key:extracted[key] for key in values}==values


def published_pair(tmp_path, *, keep=1, first=b'old', second=b'new', squash=True):
    trainer=owner(tmp_path,hf_upload_keep_last=keep,hf_upload_squash_history=squash)
    root,job,_=queue(trainer,1,first);api=Api();remote=MockHub(root,api)
    remote.publish(hub._read(root/'config.json'),job,hub._hash_files(root,job))
    root,job,_=queue(trainer,2,second)
    return root,job,api,remote


def test_unknown_lfs_objects_are_preserved_and_reported(tmp_path):
    root,job,api,remote=published_pair(tmp_path)
    unknown=hashlib.sha256(b'unowned').hexdigest()
    api.lfs[unknown]=SimpleNamespace(file_oid=unknown,size=7,filename='unmanaged.safetensors')
    result=remote.publish(hub._read(root/'config.json'),job,hub._hash_files(root,job))
    assert result['lfs_unmanaged_objects_preserved']==1 and unknown in api.lfs
    assert hashlib.sha256(b'old').hexdigest() not in api.lfs


@pytest.mark.parametrize('keep',[1,2])
def test_shared_oid_is_kept_until_the_last_retained_reference_is_removed(tmp_path,keep):
    root,job,api,remote=published_pair(tmp_path,keep=keep,second=b'old')
    result=remote.publish(hub._read(root/'config.json'),job,hub._hash_files(root,job))
    oid=hashlib.sha256(b'old').hexdigest()
    assert result['lfs_objects_deleted']==0 and oid in api.lfs and not api.deleted_lfs
    trainer=owner(tmp_path,hf_upload_keep_last=1);root,job,_=queue(trainer,3,b'different')
    result=remote.publish(hub._read(root/'config.json'),job,hub._hash_files(root,job))
    assert result['lfs_objects_deleted']==1 and api.deleted_lfs==[oid] and len(api.lfs)==1


@pytest.mark.parametrize('when',['before','after'])
def test_lost_lfs_delete_response_reconciles_durable_journal_without_duplicate_commit(tmp_path,when):
    root,job,api,remote=published_pair(tmp_path);original=api.permanently_delete_lfs_files;calls=[]
    def fail(*a,**kw):
        calls.append(1)
        if when=='after' or len(calls)>1:original(*a,**kw)
        if len(calls)==1:raise ConnectionError('lost cleanup response')
    api.permanently_delete_lfs_files=fail
    config=hub._read(root/'config.json');files=hub._hash_files(root,job)
    with pytest.raises(ConnectionError):remote.publish(config,job,files)
    assert remote._gc_journal(config)['objects']
    result=MockHub(root,api).publish(config,job,files)
    assert result['lfs_reclamation_verified'] and api.commit_count==2 and len(api.lfs)==1
    assert len(calls)==(2 if when=='before' else 1) and not remote._gc_journal(config)['objects']


@pytest.mark.parametrize('race',['head','ref','corrupt','size','missing_api','retained_hash','disabled'])
def test_lfs_cleanup_refuses_unsafe_state_before_deletion(tmp_path,race):
    root,job,api,remote=published_pair(tmp_path)
    config=hub._read(root/'config.json');remote.publish(config,job,hub._hash_files(root,job))
    old=hashlib.sha256(b'old').hexdigest()
    api.lfs[old]=SimpleNamespace(file_oid=old,size=3,filename='old')
    remote._remember_retired(config,{'checkpoints/step-000000000001/old.safetensors':dict(sha256=old,size=3)})
    manifest=remote._manifest(config['repo'],api.sha);head=api.sha
    if race=='head':api.sha=str(int(api.sha)+1)
    elif race=='ref':api.tags=['other']
    elif race=='corrupt':remote._gc_path(config).write_text('{bad')
    elif race=='size':api.lfs[old].size=4
    elif race=='missing_api':api.permanently_delete_lfs_files=None
    elif race=='disabled':(root/'disabled.json').write_text('{}')
    elif race=='retained_hash':
        original=api.repo_info
        def wrong(*a,**kw):
            value=original(*a,**kw)
            for item in value.siblings:
                if item.lfs:item.lfs.sha256='0'*64
            return value
        api.repo_info=wrong
    count=len(api.deleted_lfs)
    with pytest.raises(hub.UploadRefused):remote.reclaim_lfs(config,manifest,head)
    assert len(api.deleted_lfs)==count and old in api.lfs


def test_history_opt_out_does_not_delete_lfs_objects(tmp_path):
    root,job,api,remote=published_pair(tmp_path,squash=False)
    result=remote.publish(hub._read(root/'config.json'),job,hub._hash_files(root,job))
    assert not result['lfs_reclamation_verified'] and len(api.lfs)==2 and not api.deleted_lfs


def test_lfs_still_listed_never_reports_completed_reclamation(tmp_path):
    root,job,api,remote=published_pair(tmp_path)
    api.permanently_delete_lfs_files=lambda *a,**kw:None
    config=hub._read(root/'config.json')
    with pytest.raises(ConnectionError,match='not verified'):remote.publish(config,job,hub._hash_files(root,job))
    assert remote._gc_journal(config)['objects']


def test_ref_created_during_inventory_scan_aborts_delete(tmp_path):
    root,job,api,remote=published_pair(tmp_path);original=api.list_lfs_files
    def changed(*a,**kw):api.tags=['late'];return original(*a,**kw)
    api.list_lfs_files=changed
    with pytest.raises(hub.UploadRefused,match='refs_changed'):
        remote.publish(hub._read(root/'config.json'),job,hub._hash_files(root,job))
    assert not api.deleted_lfs


def test_cleanup_transport_exhaustion_blocks_only_upload_and_keeps_job(tmp_path):
    root,job,api,remote=published_pair(tmp_path)
    config=hub._read(root/'config.json');config['settings'].update(hf_upload_max_retries=1,hf_upload_retry_cooldown_seconds=1)
    job['config']=config;hub._write(root/'pending.json',job);hub._write(root/'config.json',config)
    calls=[]
    def offline(*a,**kw):calls.append(1);raise ConnectionError('offline')
    api.permanently_delete_lfs_files=offline
    waits=[];hub.run_worker(root,remote=remote,sleep=waits.append,alive=lambda pid:False)
    assert len(calls)==2 and waits==[1] and hub.status(tmp_path)['state']=='blocked'
    assert hub._read(root/'active.json')['id']==job['id'] and remote._gc_journal(config)['objects']
    assert len(api.lfs)==2 and not api.deleted_lfs


def test_explicit_cleanup_also_requires_the_history_option(tmp_path):
    root,job,api,remote=published_pair(tmp_path)
    config=hub._read(root/'config.json');manifest=remote._manifest(config['repo'],api.sha)
    config['settings']['hf_upload_squash_history']=False
    with pytest.raises(hub.UploadRefused,match='requires_history_option'):
        remote.reclaim_lfs(config,manifest,api.sha)


@pytest.mark.parametrize('squash', [False, True])
@pytest.mark.parametrize('backup', [b'old', b'new', b'backup'])
def test_backup_files_survive_rollback_uploads_and_retention(tmp_path, squash, backup):
    trainer = owner(tmp_path, hf_upload_squash_history=squash)
    root, job, _ = queue(trainer, 285000, b'old')
    api = Api(); remote = MockHub(root, api)
    remote.publish(hub._read(root / 'config.json'), job, hub._hash_files(root, job))
    preserved = {'backup/baseline.safetensors': backup, 'backup/notes.txt': b'notes', 'README.md': b'card'}
    api.tree.update(preserved)
    backup_oid = hashlib.sha256(backup).hexdigest()
    for step, data in ((250000, b'new'), (255000, b'latest')):
        root, job, _ = queue(trainer, step, data)
        result = remote.publish(hub._read(root / 'config.json'), job, hub._hash_files(root, job))
        assert all(api.tree[name] == value for name, value in preserved.items())
        assert backup_oid in api.lfs and backup_oid not in api.deleted_lfs
        manifest = json.loads(api.tree[hub.MANIFEST])
        assert [record['step'] for record in manifest['checkpoints']] == [step]
        assert not any(name.startswith('backup/') for record in manifest['checkpoints'] for name in (item['name'] for item in record['files']))
        assert result['step'] == step and result['checkpoints'] == 1
        if squash:
            assert len(api.history) == 1
            assert result['lfs_unmanaged_objects_preserved'] == len({backup_oid} - {hashlib.sha256(data).hexdigest()})
            assert set(api.lfs) == {backup_oid, hashlib.sha256(data).hexdigest()}
    assert result['lfs_reclamation_verified'] is squash


@pytest.mark.parametrize('collision', ['file', 'parent', 'child'])
def test_upload_never_overwrites_an_unmanaged_path(tmp_path, collision):
    root, job, api, remote = published_pair(tmp_path)
    target = f'{hub.PREFIX}step-{job["step"]:012d}/' + job['files'][0]['name']
    other = target if collision == 'file' else target.rsplit('/', 1)[0] if collision == 'parent' else target + '/notes'
    api.tree[other] = b'user-file'
    before = deepcopy(api.tree); commits = api.commit_count
    with pytest.raises(hub.UploadRefused, match='unmanaged_repository_path_conflict'):
        remote.publish(hub._read(root / 'config.json'), job, hub._hash_files(root, job))
    assert api.tree == before and api.commit_count == commits and not api.deleted_lfs


@pytest.mark.parametrize('name', ['backup/model.safetensors', 'backup/notes.txt'])
@pytest.mark.parametrize('stage', ['commit', 'squash'])
def test_changed_backup_is_detected_before_lfs_cleanup(tmp_path, name, stage):
    root, job, api, remote = published_pair(tmp_path)
    api.tree[name] = b'original'
    method = 'create_commit' if stage == 'commit' else 'super_squash_history'
    original = getattr(api, method)
    def changed(*args, **kwargs):
        original(*args, **kwargs)
        api.tree[name] = b'modified'
    setattr(api, method, changed)
    with pytest.raises(hub.UploadRefused, match='unmanaged_repository_files_changed'):
        remote.publish(hub._read(root / 'config.json'), job, hub._hash_files(root, job))
    assert not api.deleted_lfs


def test_lost_commit_response_can_resume_with_a_backup(tmp_path):
    root, job, api, remote = published_pair(tmp_path)
    api.tree['backup/model.safetensors'] = b'old'
    api.fail_after_commit = True
    config = hub._read(root / 'config.json'); files = hub._hash_files(root, job)
    with pytest.raises(ConnectionError):
        remote.publish(config, job, files)
    result = MockHub(root, api).publish(config, job, files)
    assert result['lfs_reclamation_verified'] and api.commit_count == 2
    assert api.tree['backup/model.safetensors'] == b'old'
    assert hashlib.sha256(b'old').hexdigest() in api.lfs and not api.deleted_lfs
