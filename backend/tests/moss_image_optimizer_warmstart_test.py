"""Named moment warmstart leaves new run state fresh and IO unseeded."""
from copy import deepcopy
from pathlib import Path
import json
import shutil
import pytest
import torch
from core.models.moss_image.optimizer_warmstart import apply,name,ATTR,validate_seed,FILENAME
from core.models.moss_image.native_io_conversion import export_checkpoint,changed_parameter
from core.models.moss_image.loader import load_components
from moss_image_native_io_training_test import train,compare_state


def source(root,algorithm='adamw',hybrid=False):
    from moss_image_training_public_test import package,topology
    from moss_image_vae_swap_test import target_codec,dataset
    from core.training.full_parameter_trainer import FullParameterTrainer
    root.mkdir(parents=True,exist_ok=True);model=package(root);target=target_codec(root,2,1)
    config=dict(seed=17,bundle_vae=True,optimizer=algorithm,gradient_checkpointing=True,vae_swap_channel_policy='legacy',vae_swap_token_policy='target_native',
        vae_swap_source='file:'+str(target),vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,
        train_text_encoder=True,text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',
        multi_noise_timesteps=2,gradient_accumulation_steps=3)
    if hybrid:
        from core.rewiring.hybrid_spec import default_hybrid_spec
        spec=default_hybrid_spec(topology(model,preserve=False),{'main':model.config.dim})
        config.update(dit_rewiring_mode='configure',dit_rewiring_spec=spec,latent_refiner='attach',latent_refiner_width=6)
    owner=FullParameterTrainer(model_path=str(root/'base'),output_dir=str(root/'run'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_text_encoder=True,train_config=config)
    owner.train([dataset(root)],num_epochs=8,total_steps=4,batch_size=1,save_every_n_steps=2,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',
        multi_noise_timesteps=2,gradient_accumulation_steps=3,optimizer_type=algorithm)
    original=root/'run'/'run_step_000004.safetensors'
    path,report=export_checkpoint(original,root/'converted',optimizer_state='shared')
    seed=path.parent/FILENAME
    assert report['optimizer_seed']['discarded_pending_gradients']>0
    return path,seed


def owner(path,folder,seed,algorithm='adamw',dtype='fp32',resume=None,extra=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    config=dict(seed=29,bundle_vae=True,optimizer=algorithm,gradient_checkpointing=True,moss_optimizer_warmstart_path=str(seed),
        latent_refiner='inherit',train_text_encoder=True,text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',
        multi_noise_timesteps=2,gradient_accumulation_steps=3)
    config.update(extra or {})
    return FullParameterTrainer(model_path=str(path),output_dir=str(folder),device='cpu',weight_dtype=dtype,
        training_dtype=dtype,vae_dtype='fp32',mixed_precision=False,train_text_encoder=True,
        resume_from_checkpoint=resume,train_config=config)


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('dtype',['fp32','bf16','fp16'])
def test_exact_named_moments_options_rng_and_fresh_io(tmp_path,algorithm,hybrid,dtype):
    path,seed_path=source(tmp_path/'source',algorithm,hybrid)
    seed=torch.load(seed_path,map_location='cpu',weights_only=True);validate_seed(seed)
    target=owner(path,tmp_path/'target',seed_path,algorithm,dtype)
    target.setup_optimizer(algorithm,'constant',6)
    expected_dtype={'fp32':torch.float32,'bf16':torch.bfloat16,'fp16':torch.float16}[dtype]
    assert any(parameter.dtype==expected_dtype for group in target.optimizer.param_groups for parameter in group['params'])
    rates=[group['lr'] for group in target.optimizer.param_groups];rng=torch.get_rng_state().clone()
    scheduler=deepcopy(target.lr_scheduler.state_dict());weights=deepcopy(target.transformer.state_dict())
    apply(target)
    assert torch.equal(rng,torch.get_rng_state()) and target.lr_scheduler.state_dict()==scheduler
    assert [group['lr'] for group in target.optimizer.param_groups]==rates
    assert all(torch.equal(value,target.transformer.state_dict()[key]) for key,value in weights.items())
    mapping=target._build_ema_param_name_map();kept=fresh=0
    chosen=None
    for group in target.optimizer.param_groups:
        for parameter in group['params']:
            label=name(mapping[id(parameter)]);expected=seed['entries'].get(label);actual=target.optimizer.state.get(parameter)
            if label.startswith('transformer.') and changed_parameter(label[len('transformer.'):]):
                assert not actual;fresh+=1
            elif expected is not None:
                assert actual.keys()==expected['state'].keys();kept+=1
                for key,value in expected['state'].items():
                    if torch.is_tensor(value):assert torch.equal(actual[key],value.to(actual[key])),(label,key)
                    else:assert actual[key]==value
                if chosen is None and parameter.ndim==2:chosen=(parameter,group,expected)
    assert kept==getattr(target.transformer,ATTR)['kept_records'] and fresh>0
    assert getattr(target,'_optimizer_update_step',0)==0
    if algorithm=='adamw' and dtype=='fp32':
        parameter,group,entry=chosen;expected=torch.nn.Parameter(parameter.detach().clone())
        options=entry['options'];reference=torch.optim.AdamW([expected],lr=group['lr'],betas=tuple(options['betas']),
            eps=options['eps'],amsgrad=options['amsgrad'],maximize=options['maximize'],weight_decay=group['weight_decay'])
        reference.state[expected]=deepcopy(entry['state'])
        gradient=torch.full_like(parameter,.0001);parameter.grad=gradient.clone();expected.grad=gradient.clone()
        target.optimizer.step();reference.step()
        torch.testing.assert_close(parameter,expected,atol=1e-7,rtol=1e-7)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_real_new_run_and_pending_resume_no_longer_needs_seed(tmp_path,algorithm):
    from moss_image_codec_partition_test import dataset
    from core.training.checkpoint_runtime import RUNTIME_KEY
    path,seed=source(tmp_path/'source',algorithm,True);data=dataset(tmp_path/'data')
    extra=dict(use_ema=True,ema_decay=.7,ema_update_every=1,dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=2)
    baseline=owner(path,tmp_path/'baseline'/'run',seed,algorithm,extra=extra)
    train(baseline,data,total=6,mnt=2,gas=3,text_encoding_mode='onthefly_gpu',optimizer_type=algorithm)
    payload=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)
    assert payload[RUNTIME_KEY]['gradients'] and payload[RUNTIME_KEY]['recipe']['optimizer_warmstart']['kept_records']>0
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    seed.unlink()
    restored=owner(path,folder,seed,algorithm,resume='latest',extra=extra)
    train(restored,data,total=6,resume='latest',mnt=2,gas=3,text_encoding_mode='onthefly_gpu',optimizer_type=algorithm)
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(baseline,key).state_dict(),getattr(restored,key).state_dict())
    compare_state(baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    compare_state(baseline.ema_shadow,restored.ema_shadow)
    loaded=load_components(folder/'run_step_000006.safetensors',torch_dtype=torch.float32)
    assert loaded['provenance']['optimizer_warmstart']==getattr(restored.transformer,ATTR)


@pytest.mark.parametrize('change',['weights','algorithm','betas'])
def test_refusal_does_not_partially_load_optimizer(tmp_path,change):
    path,seed=source(tmp_path/'source');target=owner(path,tmp_path/'target',seed,'adafactor' if change=='algorithm' else 'adamw')
    target.setup_optimizer('adafactor' if change=='algorithm' else 'adamw','constant',6)
    if change=='weights':
        with torch.no_grad():next(p for p in target.transformer.layers[0].parameters() if p.ndim==2).add_(.1)
    if change=='betas':
        for group in target.optimizer.param_groups:group['betas']=(.8,.99)
    before=deepcopy(target.optimizer.state_dict())
    with pytest.raises(ValueError):apply(target)
    compare_state(before,target.optimizer.state_dict())


@pytest.mark.parametrize('change',['nan','shape','step','unknown','hash'])
def test_seed_content_validation(tmp_path,change):
    _,path=source(tmp_path/'source');seed=torch.load(path,map_location='cpu',weights_only=True)
    record=next(value for value in seed['entries'].values() if len(value['shape'])>=2)
    if change=='nan':record['state']['exp_avg'].fill_(float('nan'))
    elif change=='shape':record['state']['exp_avg']=torch.zeros(1)
    elif change=='step':record['state']['step']=torch.tensor(-1.)
    elif change=='unknown':seed['entries']['projector.fake']=seed['entries'].pop(next(iter(seed['entries'])))
    else:record['hashes']['torch.float32']='bad'
    with pytest.raises(ValueError):validate_seed(seed)


from moss_image_native_io_api_test import api

@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_public_shared_worker_and_training_create_edit_yaml(tmp_path,monkeypatch,api,algorithm):
    import asyncio
    from database.models import TrainingRun
    from moss_image_native_io_api_test import wait
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    original,_=source(tmp_path/'source',algorithm)
    legacy=tmp_path/'source'/'run'/'run_step_000004.safetensors'
    request,factory=api
    with factory() as db:
        row=db.query(TrainingRun).filter_by(id=1810).one();row.output_dir=str(legacy.parent);row.base_model_path=str(tmp_path/'source'/'base');db.commit()
    async def execute():
        response=await request('POST','/training/runs/1810/native-io',json=dict(checkpoint=legacy.name,optimizer_state='shared',cpu_threads=1))
        assert response.status_code==202,response.text
        return await wait(request)
    status=asyncio.run(execute());assert status['state']=='completed',status
    assert status['cuda_initialized'] is False and Path(status['optimizer_seed_path']).is_file()
    loaded=load_components(status['path'],torch_dtype=torch.float32)
    assert loaded['provenance']['native_codec_io']['optimizer_seed']['records']>0
    if algorithm=='adamw':
        folder=tmp_path/'request';folder.mkdir()
        test_public_http_create_edit_and_yaml_preflight(folder,monkeypatch,'full_finetune',
            model_path_override=status['path'],extra_training_options=dict(moss_optimizer_warmstart_path=status['optimizer_seed_path']))


@pytest.mark.parametrize('method',['lora','relora','controlnet','vae_decoder'])
def test_public_wrong_training_method_refuses(method):
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError,match='warmstart requires full_finetune'):
        TrainingRunCreateRequest(base_model_path='not-loaded.safetensors',training_method=method,moss_optimizer_warmstart_path='seed.pt')


@pytest.mark.parametrize('mutation',['corrupt','wrong_codec','wrong_topology'])
def test_file_binding_and_model_contract_refuse_before_mutation(tmp_path,mutation):
    path,seed=source(tmp_path/'source',hybrid=mutation=='wrong_topology')
    target=owner(path,tmp_path/'target',seed);target.setup_optimizer('adamw','constant',6)
    if mutation=='corrupt':
        with seed.open('ab') as handle:handle.write(b'changed')
    elif mutation=='wrong_codec':
        from core.models.components.native_codec_io import ATTR as CODEC_ATTR
        record=dict(getattr(target.transformer,CODEC_ATTR));record['target_identity']='b'*64
        setattr(target.transformer,CODEC_ATTR,record)
    else:target.transformer._residual_unet_spec=dict(target.transformer._residual_unet_spec,preserve_output='gated_teacher_v1')
    before=deepcopy(target.optimizer.state_dict())
    with pytest.raises(ValueError):apply(target)
    compare_state(before,target.optimizer.state_dict())


@pytest.mark.parametrize('during_write',[False,True])
def test_seed_export_cancellation_removes_only_new_outputs(tmp_path,during_write):
    from core.models.moss_image.relora import file_digest
    path,_=source(tmp_path/'source');legacy=tmp_path/'source'/'run'/'run_step_000004.safetensors'
    original=file_digest(legacy);phase=[];calls=[]
    class Stop(RuntimeError):pass
    def progress(event):
        phase.append(event['phase'])
        if not during_write and event['phase']=='optimizer_capture':raise Stop('cancel seed capture')
    def cancel():
        if during_write and phase and phase[-1]=='optimizer_writing':
            calls.append(1)
            if len(calls)>3:raise Stop('cancel seed write')
    destination=tmp_path/'cancelled'
    with pytest.raises(Stop):export_checkpoint(legacy,destination,optimizer_state='shared',progress=progress,cancel_check=cancel)
    assert file_digest(legacy)==original
    assert not destination.exists() or not list(destination.iterdir())


@pytest.mark.parametrize('option',[dict(optimizer='adamw8bit'),dict(blocks_to_swap=1,block_swap_h2d_only=True),dict(optimizer_schedule_free=True)])
def test_warmstart_preflight_rejects_unsupported_ownership(option):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(dict(moss_optimizer_warmstart_path='selected.pt',optimizer='adamw'),**option),method='full_finetune')


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_real_named_refiner_moments_in_parked_schema_are_preserved(tmp_path,algorithm):
    from core.training.local_refiner import PARKED_KEY
    _,_=source(tmp_path/'source',algorithm,True)
    legacy=tmp_path/'source'/'run'/'run_step_000004.safetensors';file=legacy.with_name('run_step_000004_optimizer.pt')
    payload=torch.load(file,map_location='cpu',weights_only=True)
    records={};expected={}
    shapes={'transformer.'+path:list(parameter.shape) for path,parameter in load_components(legacy,torch_dtype=torch.float32)['transformer'].named_parameters()}
    for group,names in zip(payload['param_groups'],payload['_sushi_param_names']):
        keep=[]
        for index,(key,label) in enumerate(zip(group['params'],names)):
            if 'latent_detail_refiner.' in label:
                entry=payload['state'].pop(key,None)
                if entry is None:continue
                shape=shapes[name(label)]
                records[label]=dict(shape=list(shape),optimizer_class=payload['_sushi_opt_class'],
                    group={k:v for k,v in group.items() if k!='params'},state=entry)
                expected[name(label)]=deepcopy(entry)
            else:keep.append(index)
        group['params']=[group['params'][index] for index in keep]
        names[:]=[names[index] for index in keep]
    assert expected
    payload[PARKED_KEY]=dict(version=1,entries=records)
    with file.open('wb') as handle:torch.save(payload,handle)
    path,_=export_checkpoint(legacy,tmp_path/'parked_conversion',optimizer_state='shared')
    seed_path=path.parent/FILENAME;target=owner(path,tmp_path/'target',seed_path,algorithm)
    target.setup_optimizer(algorithm,'constant',6);apply(target)
    mapping=target._build_ema_param_name_map()
    for parameter,entry in target.optimizer.state.items():
        label=name(mapping[id(parameter)])
        if label in expected:compare_state(entry,expected.pop(label))
    assert not expected
