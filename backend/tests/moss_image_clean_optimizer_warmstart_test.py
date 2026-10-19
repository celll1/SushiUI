"""Clean conversion shares validated moments while resetting IO and run state."""
from copy import deepcopy
from pathlib import Path
import json
import shutil
import pytest
import torch
from core.models.moss_image.native_io_conversion import export_checkpoint,changed_parameter
from core.models.moss_image.loader import load_components
from core.models.moss_image.optimizer_warmstart import FILENAME,apply,contract
from moss_image_optimizer_warmstart_test import source as plain_source,owner
from moss_image_native_io_pixel_residency_test import plan
from moss_image_native_io_api_test import api


def make_clean_seed(root,kind,algorithm):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_loader_test import saved_components
    from moss_image_vae_swap_test import dataset
    from moss_image_control_training_test import train
    if kind in ('legacy','plain'):
        plain,_=plain_source(root,algorithm)
        original=root/'run/run_step_000004.safetensors'
    if kind=='target':
        from moss_image_native_io_target_checkpoint_test import target_checkpoint
        original,_=target_checkpoint(root,2,'target_native','flat',False,True,algorithm=algorithm,updates=4,mnt=2,gas=3)
    elif kind in ('native','plain'):
        if kind=='native':saved_components(root)
        model_path=root/'base' if kind=='native' else plain
        trainer=FullParameterTrainer(model_path=str(model_path),output_dir=str(root/'source-run'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_text_encoder=True,
            train_config=dict(seed=457,bundle_vae=True,optimizer=algorithm,train_text_encoder=True,
                latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu'))
        train(trainer,dataset(root),num_epochs=8,total_steps=4,save_every_n_steps=2,
            multi_noise_timesteps=2,gradient_accumulation_steps=3,optimizer_type=algorithm,text_encoding_mode='onthefly_gpu')
        original=trainer.output_dir/'source-run_step_000004.safetensors'
    manifest,_=plan(root)
    path,report=export_checkpoint(original,root/'clean',output_prediction='sample',optimizer_state='shared',
        calibration_manifest=manifest,ridge=.01)
    seed=path.parent/FILENAME
    assert seed.is_file() and report['optimizer_seed']['records']>0
    loaded=load_components(path,torch_dtype=torch.float32)
    assert loaded['provenance']['clean_codec_io']['optimizer_seed']==report['optimizer_seed']
    assert 'native_codec_io' not in (loaded['provenance'] or {})
    return dict(path=path,seed=seed,algorithm=algorithm,kind=kind,original=original,manifest=manifest)


@pytest.fixture(scope='module',params=[(kind,algorithm) for kind in ('native','legacy','target','plain') for algorithm in ('adamw','adafactor')])
def clean_seed(request,tmp_path_factory):
    kind,algorithm=request.param
    return make_clean_seed(tmp_path_factory.mktemp('clean-seed-'+kind+'-'+algorithm),kind,algorithm)


@pytest.mark.parametrize('dtype',['fp32','fp16','bf16'])
def test_clean_moments_initial_hashes_rng_and_independent_update(clean_seed,tmp_path,monkeypatch,dtype):
    import moss_image_optimizer_warmstart_test as common
    path,seed=clean_seed['path'],clean_seed['seed']
    monkeypatch.setattr(common,'source',lambda *a,**k:(path,seed))
    common.test_exact_named_moments_options_rng_and_fresh_io(tmp_path,clean_seed['algorithm'],False,dtype)
    state=torch.load(seed,map_location='cpu',weights_only=True)
    assert state['contract']['codec']['clean_alignment']['output_prediction']=='sample_v1'
    assert not any(label.startswith('transformer.') and changed_parameter(label[len('transformer.'):]) for label in state['entries'])


def test_clean_new_run_ema_partition_live_qwen_pending_resume_without_seed(clean_seed,tmp_path,monkeypatch):
    import moss_image_optimizer_warmstart_test as common
    from moss_image_control_training_test import train as shared_train
    copied=tmp_path/'seed.pt';shutil.copy2(clean_seed['seed'],copied)
    monkeypatch.setattr(common,'source',lambda *a,**k:(clean_seed['path'],copied))
    def train(trainer,data,*,total=8,resume=None,mnt=2,gas=4,**extra):
        shared_train(trainer,data,resume,num_epochs=12,total_steps=total,save_every_n_steps=2,base_resolutions=[64],
            multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,**extra)
    monkeypatch.setattr(common,'train',train)
    common.test_real_new_run_and_pending_resume_no_longer_needs_seed(tmp_path,clean_seed['algorithm'])


@pytest.mark.parametrize('change',['weights','algorithm','codec','seed_bytes'])
def test_clean_refusals_leave_optimizer_untouched(clean_seed,tmp_path,change):
    from moss_image_native_io_training_test import compare_state
    algorithm=clean_seed['algorithm'];other='adafactor' if algorithm=='adamw' else 'adamw'
    seed=tmp_path/'seed.pt';shutil.copy2(clean_seed['seed'],seed)
    target=owner(clean_seed['path'],tmp_path/'target',seed,other if change=='algorithm' else algorithm)
    target.setup_optimizer(other if change=='algorithm' else algorithm,'constant',6)
    if change=='weights':
        with torch.no_grad():next(p for p in target.transformer.layers[0].parameters() if p.ndim==2).add_(.1)
    elif change=='codec':target.transformer.vae_latent_bridge.declaration['target_identity']='b'*64
    elif change=='seed_bytes':
        with seed.open('ab') as stream:stream.write(b'changed')
    before=deepcopy(target.optimizer.state_dict())
    with pytest.raises(ValueError):apply(target)
    compare_state(before,target.optimizer.state_dict())


@pytest.mark.parametrize('field,value',[('sha256','bad'),('file','../seed.pt'),('records',True)])
def test_clean_receipt_rejects_malformed_seed_binding(clean_seed,field,value):
    from core.models.common.single_file_format import read_metadata
    from core.models.moss_image.clean_io_conversion import KEY,summary
    metadata=read_metadata(str(clean_seed['path']));report=json.loads(metadata[KEY])
    report['optimizer_seed'][field]=value
    with pytest.raises(ValueError):summary({KEY:json.dumps(report)})


@pytest.mark.parametrize('during_write',[False,True])
def test_clean_seed_cancellation_preserves_source_and_owned_outputs(clean_seed,tmp_path,during_write):
    from core.models.moss_image.relora import file_digest
    original=clean_seed['original'];digest=file_digest(original)
    optimizer=original.with_name(original.stem+'_optimizer.pt');optimizer_digest=file_digest(optimizer)
    phases=[];calls=[]
    class Stop(RuntimeError):pass
    def progress(event):
        phases.append(event['phase'])
        if not during_write and event['phase']=='optimizer_capture':raise Stop('cancel-clean-seed')
    def cancel():
        if during_write and phases and phases[-1]=='optimizer_writing':
            calls.append(1)
            if len(calls)>3:raise Stop('cancel-clean-seed')
    destination=tmp_path/'cancelled'
    with pytest.raises(Stop,match='cancel-clean-seed'):
        export_checkpoint(original,destination,output_prediction='sample',optimizer_state='shared',
            calibration_manifest=clean_seed['manifest'],ridge=.01,cancel_check=cancel,progress=progress)
    assert file_digest(original)==digest and file_digest(optimizer)==optimizer_digest
    assert not destination.exists() or not list(destination.iterdir())


@pytest.mark.parametrize('kind',['native','legacy'])
def test_actual_clean_shared_worker_and_public_training(tmp_path,monkeypatch,api,kind):
    import asyncio
    from database.models import TrainingRun
    from moss_image_native_io_api_test import wait
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    source=make_clean_seed(tmp_path/'source',kind,'adamw');original=source['original']
    request,factory=api
    with factory() as db:
        row=db.query(TrainingRun).filter_by(id=1810).one();row.output_dir=str(original.parent)
        row.run_name=original.name.split('_step_')[0];row.base_model_path=str(tmp_path/'source/base');db.commit()
    async def execute():
        response=await request('POST','/training/runs/1810/native-io',json=dict(checkpoint=original.name,
            output_prediction='sample',optimizer_state='shared',calibration_manifest=str(source['manifest']),ridge=.01,cpu_threads=1))
        assert response.status_code==202,response.text
        return await wait(request)
    result=asyncio.run(execute());assert result['state']=='completed',result
    assert result['cuda_initialized'] is False and Path(result['optimizer_seed_path']).is_file()
    loaded=load_components(result['path'],torch_dtype=torch.float32)
    assert loaded['provenance']['clean_codec_io']['optimizer_seed']['records']>0
    folder=tmp_path/'request';folder.mkdir()
    test_public_http_create_edit_and_yaml_preflight(folder,monkeypatch,'full_finetune',model_path_override=result['path'],
        extra_training_options=dict(optimizer='adamw',moss_optimizer_warmstart_path=result['optimizer_seed_path']))
