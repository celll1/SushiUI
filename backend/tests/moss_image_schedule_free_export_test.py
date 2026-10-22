"""MOSS Schedule-Free evaluation artifacts and resumable-y separation."""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import json
import pytest
import torch
from safetensors.torch import save_file,load_file
from core.models.moss_image import schedule_free as sf
from core.models.moss_image import schedule_free_export as export
from moss_image_schedule_free_test import owner,same,optimizer


def fixture(monkeypatch):
    own,p=owner(monkeypatch)
    own.optimizer_schedule_free=True;own.log_prefix='[CPU SF export]';sf.initialize(own)
    for i in range(4):p.grad=torch.sin(torch.arange(p.numel())+i);own.optimizer.step()
    return own,p


def test_separate_artifacts_contain_independent_x_and_exact_y_with_atomic_retry(tmp_path,monkeypatch):
    from core.models.common.single_file_format import read_metadata
    own,p=fixture(monkeypatch);y=p.detach().clone();state=deepcopy(own.optimizer.state_dict());rng=torch.get_rng_state().clone()
    beta=own.optimizer.param_groups[0]['betas'][0]
    expected=(y.double()-(1-beta)*own.optimizer.state[p]['z'].double())/beta
    source=tmp_path/'run_step_000004.safetensors'
    def write(path):save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    export.save(own,source,write)
    root=tmp_path/'inference'/source.stem
    manifest=json.loads((root/'evaluation.json').read_text())
    evaluation=root/manifest['entry']
    assert torch.equal(load_file(str(source))['weight'],y)
    torch.testing.assert_close(load_file(str(evaluation))['weight'].double(),expected,atol=1e-7,rtol=1e-6)
    assert export.read_record(read_metadata(str(source)))['weight_mode']=='training_y'
    assert export.read_record(read_metadata(str(evaluation)))['weight_mode']=='evaluation_x'
    assert torch.equal(p,y) and torch.equal(rng,torch.get_rng_state());same(state,own.optimizer.state_dict())
    first_pair=manifest['checkpoint_pair']
    export.save(own,source,write)
    current=json.loads((root/'evaluation.json').read_text())
    assert current['checkpoint_pair']!=first_pair
    assert current['checkpoint_pair']==export.read_record(read_metadata(str(source)))['checkpoint_pair']
    assert not hasattr(own,'_moss_sf_checkpoint_pair')
    assert sorted(p.name for p in (tmp_path/'inference').iterdir())==[source.stem]
    export.refuse_resume(read_metadata(str(source)))
    with pytest.raises(ValueError,match='cannot resume'):export.refuse_resume(read_metadata(str(evaluation)))


@pytest.mark.parametrize('stage',['writer','publish'])
def test_failed_evaluation_preserves_old_export_and_restores_training(tmp_path,monkeypatch,stage):
    own,p=fixture(monkeypatch);source=tmp_path/'run_step_000004.safetensors'
    def write(path):save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    export.save(own,source,write)
    root=tmp_path/'inference'/source.stem
    old={p.name:p.read_bytes() for p in root.iterdir()}
    with torch.no_grad():p.add_(.125)
    y=p.detach().clone();rng=torch.get_rng_state().clone()
    successful_write=write;original=Path.replace
    if stage=='writer':
        def write(path):
            if getattr(own,'_moss_sf_export_source',None):raise OSError('export failed')
            save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    else:
        original=Path.replace
        def replace(path,target):
            if path.name.startswith('.sf-eval-pending-'):raise OSError('publish failed')
            return original(path,target)
        monkeypatch.setattr(Path,'replace',replace)
    with pytest.raises(OSError):export.save(own,source,write)
    assert old=={p.name:p.read_bytes() for p in root.iterdir()}
    assert export.published(source) is None
    with pytest.raises(ValueError,match='no complete'):export.evaluation_entry(source)
    assert not hasattr(own,'_moss_sf_checkpoint_pair')
    assert [p.name for p in root.parent.iterdir()]==[source.stem]
    assert torch.equal(p,y) and torch.equal(rng,torch.get_rng_state()) and own.optimizer.train_mode is True
    monkeypatch.setattr(Path,'replace',original)
    export.save(own,source,successful_write)
    assert export.evaluation_entry(source)==root/source.name
    assert not hasattr(own,'_moss_sf_checkpoint_pair')


@pytest.mark.parametrize('raw',['invalid',json.dumps({}),json.dumps(dict(format=export.FORMAT,weight_mode='other',policy={}))])
def test_metadata_cannot_silently_discard_unknown_modes(raw):
    with pytest.raises(ValueError,match='Schedule-Free'):export.read_record({export.KEY:raw})


def test_inactive_save_retains_original_layout_and_metadata(tmp_path):
    own=SimpleNamespace(config={},optimizer=None)
    path=tmp_path/'ordinary.safetensors';calls=[]
    def write(path):calls.append(path);save_file({'x':torch.zeros(1)},str(path),metadata=export.metadata(own))
    export.save(own,path,write)
    assert calls==[path] and not (tmp_path/'inference').exists() and export.metadata(own)=={}


@pytest.mark.parametrize('method',['full','lora','controlnet'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_real_adapter_export_is_evaluation_only_and_usable(tmp_path,monkeypatch,method,profile,*,sharded=False,retention=False):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from core.training.optimizer_factory import OptimizerFactory
    from core.models.common.single_file_format import read_metadata,read_state_dict
    source(tmp_path,profile)
    if sharded:
        from core.models.common import quantized_export
        monkeypatch.setattr(quantized_export,'DEFAULT_EXPORT_SHARD_BYTES',4096)
    original=OptimizerFactory.create_optimizer
    def factory(**kw):
        if kw['optimizer_type']!='adamw8bit_ringbuffer':return original(**kw)
        return optimizer(monkeypatch,kw['params'],betas=kw['betas'],warmup_steps=kw['warmup_steps'],
            stochastic_rounding=kw['stochastic_rounding'])
    monkeypatch.setattr(OptimizerFactory,'create_optimizer',factory)
    own=make_owner(tmp_path,tmp_path/'run',method,extra=dict(optimizer='adamw8bit_ringbuffer'),
        constructor_options=dict(optimizer_schedule_free=True))
    own.setup_optimizer('adamw8bit_ringbuffer','constant',8)
    for group in own.optimizer.param_groups:group['lr']=.01
    for _ in range(4):
        for group in own.optimizer.param_groups:
            for p in group['params']:p.grad=torch.randn_like(p)
        own.optimizer.step()
    from core.training.checkpoint_runtime import parameters
    before={name:p.detach().clone() for name,p in parameters(own).items()};rng=torch.get_rng_state().clone()
    own.save_checkpoint(4,0)
    manifests=list(own.output_dir.glob('inference/*/evaluation.json'));assert len(manifests)==1
    manifest=json.loads(manifests[0].read_text());evaluation=manifests[0].parent/manifest['entry']
    training=own.output_dir/manifest['training_checkpoint']
    if sharded:assert evaluation.name.endswith('.safetensors.index.json') and '.index.json.safetensors' not in evaluation.name
    assert export.published(training)['path']==str(evaluation.parent.resolve())
    assert export.read_record(read_metadata(str(training)))['weight_mode']=='training_y'
    record=export.read_record(read_metadata(str(evaluation)));assert record['weight_mode']=='evaluation_x'
    assert torch.equal(rng,torch.get_rng_state())
    for name,p in parameters(own).items():assert torch.equal(p,before[name])
    left,_=read_state_dict(str(training));right,_=read_state_dict(str(evaluation))
    assert left.keys()==right.keys() and any(not torch.equal(left[k],right[k]) for k in left)
    assert evaluation not in [p for p,_ in own._get_sorted_checkpoints()]
    if method=='full':
        from core.models.moss_image.loader import load_components
        loaded=load_components(evaluation,torch_dtype=torch.float32)
        assert loaded['provenance']['schedule_free']['weight_mode']=='evaluation_x'
        from core.training.base_trainer import BaseTrainer
        with pytest.raises(ValueError,match='cannot resume'):BaseTrainer._load_checkpoint_as_base(own,str(evaluation))
    else:
        with pytest.raises(ValueError,match='cannot resume'):own.load_checkpoint(str(evaluation))
    if retention:own.save_checkpoint(8,0)
    own._cleanup_old_checkpoints(1)
    if retention:
        assert not training.exists() and not manifests[0].parent.exists()
        kept=list(own.output_dir.glob('inference/*/evaluation.json'))
        assert len(kept)==1 and '000008' in kept[0].parent.name
    export.prune(training)
    assert not manifests[0].parent.exists()
    assert not torch.cuda.is_initialized()


def test_full_sharded_index_and_component_sidecars_are_published_together(tmp_path,monkeypatch):
    test_real_adapter_export_is_evaluation_only_and_usable(tmp_path,monkeypatch,'full','native',sharded=True)


@pytest.mark.parametrize('damage',['missing','truncated','extra','manifest'])
def test_incomplete_or_unlisted_bundle_is_never_published(tmp_path,monkeypatch,damage):
    own,p=fixture(monkeypatch);source=tmp_path/'run_step_000004.safetensors'
    def write(path):save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    export.save(own,source,write)
    root=tmp_path/'inference'/source.stem
    assert export.published(source)
    if damage=='missing':(root/source.name).unlink()
    elif damage=='truncated':(root/source.name).write_bytes(b'bad')
    elif damage=='extra':(root/'unlisted-secret.txt').write_text('not part of artifact')
    else:(root/'evaluation.json').write_text('{}')
    assert export.published(source) is None


def test_pruning_uses_only_the_owned_inference_directory(tmp_path,monkeypatch):
    own,p=fixture(monkeypatch);source=tmp_path/'run_step_000004.safetensors'
    def write(path):save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    export.save(own,source,write)
    root=tmp_path/'inference';real=Path.is_symlink
    monkeypatch.setattr(Path,'is_symlink',lambda path:path==root or real(path))
    with pytest.raises(ValueError,match='symlink'):export.prune(source)
    assert (root/source.stem/'evaluation.json').exists()


def test_retention_prunes_inference_bundle_with_its_training_checkpoint(tmp_path,monkeypatch):
    test_real_adapter_export_is_evaluation_only_and_usable(tmp_path,monkeypatch,'lora','native',retention=True)



def test_save_and_prune_preserve_unowned_or_extra_user_files(tmp_path,monkeypatch):
    own,p=fixture(monkeypatch);source=tmp_path/'run_step_000004.safetensors'
    root=tmp_path/'inference'/source.stem;root.mkdir(parents=True)
    private=root/'private.txt';private.write_text('user file')
    def write(path):save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    export.prune(source);assert private.read_text()=='user file'
    with pytest.raises(ValueError,match='unowned'):export.save(own,source,write)
    assert private.read_text()=='user file' and list(root.parent.iterdir())==[root]


def test_quarantined_partial_weights_do_not_get_inference_exports(tmp_path,monkeypatch):
    from core.training.base_trainer import QUARANTINE_ENTRY_MARKER
    own,p=fixture(monkeypatch);source=tmp_path/f'run{QUARANTINE_ENTRY_MARKER}000004.safetensors'
    def write(path):save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    export.save(own,source,write)
    assert source.exists() and not (tmp_path/'inference').exists()


def test_saving_inside_preview_cannot_mislabel_evaluation_weights_as_training(tmp_path,monkeypatch):
    own,p=fixture(monkeypatch);source=tmp_path/'run_step_000004.safetensors';y=p.detach().clone()
    with sf.evaluation(own):
        with pytest.raises(ValueError,match='cannot save training-y'):
            export.save(own,source,lambda path:save_file({'weight':p.detach().clone()},str(path)))
    assert torch.equal(p,y) and not source.exists()



def test_locked_evaluation_cleanup_cannot_abort_training(monkeypatch,capsys):
    from core.training.arch.moss_image import MossImageArchHandler
    def locked(path):raise PermissionError('download holds a file')
    monkeypatch.setattr(export,'prune',locked)
    MossImageArchHandler().prune_checkpoint_companions(SimpleNamespace(log_prefix='[CPU]'),Path('run_step_000004.safetensors'))
    assert 'cleanup deferred' in capsys.readouterr().out


@pytest.mark.parametrize('stage',['publish','backup','restore','persistent'])
def test_windows_export_lock_retry_is_bounded_and_restores_old_bundle(tmp_path,monkeypatch,stage):
    own,p=fixture(monkeypatch);source=tmp_path/'run_step_000004.safetensors'
    def write(path):save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    export.save(own,source,write);root=tmp_path/'inference'/source.stem
    previous={path.name:path.read_bytes() for path in root.iterdir()};y=p.detach().clone();rng=torch.get_rng_state().clone()
    original=Path.replace;attempts=[];delays=[]
    def locked(path,target):
        if stage=='restore' and path.name.startswith('.sf-eval-pending-'):raise OSError('publish failed')
        selected=(path.name.startswith('.sf-eval-pending-') if stage in ('publish','persistent') else
            path.name==source.stem if stage=='backup' else path.name.startswith('.sf-eval-previous-'))
        if selected:
            attempts.append(path.name)
            if stage=='persistent' or len(attempts)<=2:
                error=PermissionError('transient Windows directory lock');error.winerror=5;raise error
        return original(path,target)
    monkeypatch.setattr(Path,'replace',locked);monkeypatch.setattr(export,'sleep',delays.append)
    if stage in ('restore','persistent'):
        with pytest.raises(OSError):export.save(own,source,write)
        assert previous=={path.name:path.read_bytes() for path in root.iterdir()}
    else:export.save(own,source,write)
    assert len(attempts)==(4 if stage=='persistent' else 3)
    assert delays==([.05,.1,.2] if stage=='persistent' else [.05,.1])
    assert [path.name for path in root.parent.iterdir()]==[source.stem]
    assert torch.equal(p,y) and torch.equal(rng,torch.get_rng_state()) and own.optimizer.train_mode is True


@pytest.mark.parametrize('pair',[None,'','A'*32,'a'*31,'g'*32,1,{},[]])
def test_malformed_checkpoint_pair_refuses(pair):
    record=dict(format=export.FORMAT,weight_mode='training_y',policy={},checkpoint_pair=pair)
    with pytest.raises(ValueError,match='contract'):export.read_record({export.KEY:json.dumps(record)})


@pytest.mark.parametrize('member',['training','evaluation','manifest'])
@pytest.mark.parametrize('damage',['missing','different'])
def test_mixed_checkpoint_pairs_are_not_published(tmp_path,monkeypatch,member,damage):
    from core.models.common.single_file_format import read_metadata
    own,p=fixture(monkeypatch);source=tmp_path/'run_step_000004.safetensors'
    def write(path):save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    export.save(own,source,write);root=tmp_path/'inference'/source.stem
    manifest=json.loads((root/'evaluation.json').read_text());path=source if member=='training' else root/source.name
    if member=='manifest':record=manifest
    else:
        metadata=read_metadata(str(path));record=export.read_record(metadata)
    if damage=='missing':record.pop('checkpoint_pair')
    else:record['checkpoint_pair']='0'*32
    if member!='manifest':
        metadata[export.KEY]=json.dumps(record);save_file(load_file(str(path)),str(path),metadata=metadata)
        if member=='evaluation':manifest['files'][path.name]=path.stat().st_size
    (root/'evaluation.json').write_text(json.dumps(manifest))
    assert export.published(source) is None


def test_legacy_unpaired_bundle_remains_readable(tmp_path,monkeypatch):
    from core.models.common.single_file_format import read_metadata
    own,p=fixture(monkeypatch);source=tmp_path/'run_step_000004.safetensors'
    def write(path):save_file({'weight':p.detach().clone()},str(path),metadata=export.metadata(own))
    export.save(own,source,write);root=tmp_path/'inference'/source.stem
    manifest=json.loads((root/'evaluation.json').read_text());manifest.pop('checkpoint_pair')
    for path in (source,root/source.name):
        metadata=read_metadata(str(path));record=export.read_record(metadata);record.pop('checkpoint_pair')
        metadata[export.KEY]=json.dumps(record);save_file(load_file(str(path)),str(path),metadata=metadata)
    manifest['files'][source.name]=(root/source.name).stat().st_size
    (root/'evaluation.json').write_text(json.dumps(manifest))
    assert export.evaluation_entry(source)==root/source.name


@pytest.mark.parametrize('previous',[None,'f'*32])
def test_training_write_failure_restores_pair_scope(tmp_path,monkeypatch,previous):
    own,_=fixture(monkeypatch)
    if previous is not None:own._moss_sf_checkpoint_pair=previous
    def fail(path):raise OSError('training write failed')
    with pytest.raises(OSError):export.save(own,tmp_path/'failed.safetensors',fail)
    assert getattr(own,'_moss_sf_checkpoint_pair',None)==previous
    assert hasattr(own,'_moss_sf_checkpoint_pair')==(previous is not None)
