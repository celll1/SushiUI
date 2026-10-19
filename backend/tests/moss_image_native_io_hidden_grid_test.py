"""Preserve-N/D hidden grids become explicit plain-codec Parent contracts."""
import json
import pytest
import torch
from core.models.moss_image.native_io_conversion import convert,export_checkpoint,changed_parameter
from core.models.moss_image.loader import load_components
from core.models.components.parent_grid import ParentGrid


def legacy(root,scale,layout='flat',bundle=True,algorithm='adamw',updates=1,mnt=1,gas=1):
    from moss_image_training_public_test import package,topology
    from moss_image_vae_swap_test import target_codec,dataset
    from core.training.full_parameter_trainer import FullParameterTrainer
    root.mkdir(parents=True,exist_ok=True);model=package(root);channels=1 if scale==2 else 3
    target=target_codec(root,scale,channels)
    cfg=dict(seed=17,bundle_vae=bundle,optimizer=algorithm,vae_swap_channel_policy='legacy',vae_swap_token_policy='preserve_nd',
        vae_swap_source='file:'+str(target),vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    if layout!='flat':
        from core.rewiring.hybrid_spec import default_hybrid_spec
        cfg.update(dit_rewiring_mode='configure',dit_rewiring_spec=default_hybrid_spec(topology(model,preserve=False),{'main':model.config.dim}))
    if layout=='hybrid_refiner':cfg.update(latent_refiner='attach',latent_refiner_width=6)
    owner=FullParameterTrainer(model_path=str(root/'base'),output_dir=str(root/'run'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=cfg)
    assert owner.transformer.vae_latent_bridge.declaration['hidden_grid']==owner.transformer._residual_unet_spec['parent_grid']
    owner.train([dataset(root)],num_epochs=8,total_steps=updates,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',
        optimizer_type=algorithm,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas)
    return owner.output_dir/f'run_step_{updates:06d}.safetensors',owner


def manifest(root):
    from PIL import Image
    Image.new('RGB',(32,32),'red').save(root/'train.png');Image.new('RGB',(32,32),'blue').save(root/'valid.png')
    path=root/'plan.json';path.write_text(json.dumps(dict(version=1,seed=91,width=32,height=32,
        max_sequence_length=12,sigmas=[.3,.7],cases=[dict(image='train.png',prompt='a cat',split='train'),
        dict(image='valid.png',prompt='a dog',split='validation')])),encoding='utf-8')
    return path


@pytest.mark.parametrize('scale',[2,16])
@pytest.mark.parametrize('layout,bundle',[('flat',False),('flat',True),('hybrid',True),('hybrid_refiner',True)])
@pytest.mark.parametrize('calibrated',[False,True])
def test_real_hidden_grid_conversion_reload_and_generation(tmp_path,scale,layout,bundle,calibrated):
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from core.models.moss_image.vae_alignment import latent_geometry
    saved,owner=legacy(tmp_path,scale,layout,bundle)
    teacher=load_components(saved,torch_dtype=torch.float32)['transformer']
    expected={k:v.clone() for k,v in teacher.state_dict().items() if not changed_parameter(k)}
    kwargs=dict(calibration_manifest=manifest(tmp_path),ridge=.01) if calibrated else {}
    output,report=export_checkpoint(saved,tmp_path/'plain',**kwargs)
    old=tmp_path/'shared'/'vae';parked=tmp_path/'parked_original_vae'
    assert old.resolve().is_relative_to(tmp_path.resolve()) and parked.resolve().is_relative_to(tmp_path.resolve())
    old.rename(parked)
    parts=load_components(output,torch_dtype=torch.float32);model=parts['transformer']
    channels=1 if scale==2 else 3
    assert latent_geometry(model)==(channels*4,scale*2)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in expected.items())
    assert model._residual_unet_spec['parent_grid']==teacher._residual_unet_spec['parent_grid']
    assert not hasattr(model,'vae_latent_bridge')
    record=report['structure']['parent_io']['alignment']
    assert record['new_scale']==scale and record['hidden_grid']==model._residual_unet_spec['parent_grid']
    assert parts['provenance']['native_codec_io']['structure']['parent_io']['alignment']==record
    if layout=='hybrid_refiner':assert model.local_refiner_manifest['entries'][0]['spec']['grid']['source_identity']==model.local_refiner_manifest['entries'][0]['spec']['grid']['target_identity']
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='hidden-grid-converted',source_type='checkpoint',source=str(output))
    request=params(width=32,height=32,cfg_scale=3.)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(32,32)
    assert request['moss_image_actual']['provenance']['native_codec_io']['structure']['parent_io']['alignment']==record
    assert not torch.cuda.is_initialized()


def direct():
    from moss_image_native_io_test import source
    from moss_image_native_io_parent_test import parent
    model=parent(source(),2)
    model.vae_latent_bridge.declaration.update(new_scale=16,source_token_stride=16,hidden_grid=ParentGrid(16,32).declaration())
    return model


@pytest.mark.parametrize('kind',['topology','source_stride','target_stride','codec_scale','missing_parent'])
def test_bad_hidden_grid_refuses_before_parameter_mutation(kind):
    model=direct();d=model.vae_latent_bridge.declaration
    if kind=='topology':model._residual_unet_spec=dict(model._residual_unet_spec,parent_grid=ParentGrid(16,48).declaration())
    elif kind=='source_stride':d['source_token_stride']=32
    elif kind=='target_stride':d['hidden_grid']=ParentGrid(16,48).declaration()
    elif kind=='codec_scale':d['new_scale']=8
    else:model._residual_unet_spec=None
    before=dict(model.named_parameters());values={k:v.clone() for k,v in before.items()};config=model._internal_dict
    with pytest.raises(ValueError):convert(model)
    assert model._internal_dict is config
    assert all(dict(model.named_parameters())[k] is v for k,v in before.items())
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in values.items())


@pytest.mark.parametrize('key,value',[('new_scale',8),('old_scale',3),('source_token_stride',32),('hidden_grid',ParentGrid(16,48).declaration())])
def test_hidden_grid_receipt_refuses_physical_stride_drift(key,value):
    from core.models.moss_image.native_io_structure import read
    report=convert(direct())['structure'];report['parent_io']['alignment'][key]=value
    with pytest.raises(ValueError):read(report)


def test_migration_reload_binds_hidden_grid_to_native_codec_scale():
    from core.models.moss_image.native_io_conversion import MIGRATION_KEY,restore_migration
    model=direct();receipt=convert(model)
    receipt.update(source='source.safetensors',optimizer='fresh-run-required')
    model._native_codec_io=dict(model._native_codec_io,scale=8)
    with pytest.raises(ValueError,match='codec scale'):restore_migration(model,{MIGRATION_KEY:json.dumps(receipt)})


@pytest.mark.parametrize('scale',[2,16])
@pytest.mark.parametrize('phase',['readout_fit','validation_fitted'])
def test_real_hidden_grid_calibration_cancel_restores_and_retries(tmp_path,scale,phase):
    from core.models.moss_image.native_io_calibration import calibrate,prepare_cases,prediction
    from core.rewiring.parent_grid import _calls
    saved,_=legacy(tmp_path,scale,'hybrid_refiner');parts=load_components(saved,torch_dtype=torch.float32);model=parts['transformer']
    training,validation,_=prepare_cases(parts,manifest(tmp_path))
    parameters=dict(model.named_parameters());weights={k:v.clone() for k,v in model.state_dict().items()}
    config=model._internal_dict;topology=model._residual_unet_spec;spec=model.latent_detail_refiner.spec;manifest_before=model.local_refiner_manifest
    def stop(event):
        if event['phase']==phase:raise RuntimeError('cancel hidden-grid fit')
    with pytest.raises(RuntimeError,match='cancel hidden-grid fit'):calibrate(model,training,validation,ridge=.01,progress=stop)
    assert not _calls.get()
    assert model._internal_dict is config and model._residual_unet_spec is topology
    assert model.latent_detail_refiner.spec is spec and model.local_refiner_manifest is manifest_before
    assert all(dict(model.named_parameters())[k] is v for k,v in parameters.items())
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in weights.items())
    assert torch.isfinite(prediction(model,validation[0])).all()
    receipt=calibrate(model,training,validation,ridge=.01)
    assert receipt['structure']['parent_io']['alignment']['new_scale']==scale and not _calls.get()


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_hidden_grid_seeded_new_run_pending_resume_without_seed(tmp_path,algorithm):
    import shutil
    from core.models.moss_image.optimizer_warmstart import FILENAME,ATTR
    from moss_image_optimizer_warmstart_test import owner
    from moss_image_native_io_training_test import train,compare_state
    from moss_image_codec_partition_test import dataset
    from core.training.checkpoint_runtime import RUNTIME_KEY
    saved,_=legacy(tmp_path/'source',16,'hybrid_refiner',algorithm=algorithm,updates=4,mnt=2,gas=3)
    output,report=export_checkpoint(saved,tmp_path/'plain',optimizer_state='shared')
    seed=output.parent/FILENAME;payload=torch.load(seed,map_location='cpu',weights_only=True)
    assert payload['discarded_pending_gradients']>0
    assert not any(k.startswith('transformer.parent_token_io.features.') for k in payload['entries'])
    data=dataset(tmp_path/'data');extra=dict(use_ema=True,ema_decay=.7,ema_update_every=1)
    baseline=owner(output,tmp_path/'baseline'/'run',seed,algorithm,extra=extra)
    train(baseline,data,total=6,mnt=2,gas=3,text_encoding_mode='onthefly_gpu',optimizer_type=algorithm)
    runtime=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert runtime['gradients'] and runtime['recipe']['optimizer_warmstart']['kept_records']>0
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    seed.unlink()
    restored=owner(output,folder,seed,algorithm,resume='latest',extra=extra)
    train(restored,data,total=6,resume='latest',mnt=2,gas=3,text_encoding_mode='onthefly_gpu',optimizer_type=algorithm)
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(baseline,key).state_dict(),getattr(restored,key).state_dict())
    compare_state(baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    compare_state(baseline.ema_shadow,restored.ema_shadow)
    result=load_components(folder/'run_step_000006.safetensors',torch_dtype=torch.float32)
    assert result['provenance']['optimizer_warmstart']==getattr(restored.transformer,ATTR)
    assert result['provenance']['native_codec_io']['structure']['parent_io']['alignment']['new_scale']==16
    assert not torch.cuda.is_initialized()


from moss_image_native_io_api_test import api

@pytest.mark.parametrize('scale,calibrated',[(2,False),(16,True)])
def test_public_actual_hidden_grid_cpu_worker(tmp_path,api,scale,calibrated):
    import asyncio
    from database.models import TrainingRun
    from moss_image_native_io_api_test import wait
    saved,_=legacy(tmp_path,scale,'hybrid_refiner');request,factory=api
    with factory() as db:
        row=db.query(TrainingRun).filter_by(id=1810).one();row.output_dir=str(saved.parent);db.commit()
    body=dict(checkpoint=saved.name,cpu_threads=1)
    if calibrated:body.update(calibration_manifest=str(manifest(tmp_path)),ridge=.01)
    async def execute():
        response=await request('POST','/training/runs/1810/native-io',json=body)
        assert response.status_code==202,response.text
        return await wait(request)
    result=asyncio.run(execute());assert result['state']=='completed',result
    assert result['cuda_initialized'] is False
    parts=load_components(result['path'],torch_dtype=torch.float32)
    assert parts['provenance']['native_codec_io']['structure']['parent_io']['alignment']['new_scale']==scale


def test_public_hidden_grid_mismatch_refused_without_worker(tmp_path,api):
    import asyncio
    from database.models import TrainingRun
    from safetensors import safe_open
    from safetensors.torch import save_file
    from core.models.components.spatial_swap import META_KEY
    from api.moss_native_io_job import status
    saved,_=legacy(tmp_path,16);request,factory=api
    with safe_open(str(saved),framework='pt',device='cpu') as handle:
        metadata=handle.metadata();state={key:handle.get_tensor(key) for key in handle.keys()}
    alignment=json.loads(metadata[META_KEY]);alignment['hidden_grid']=ParentGrid(16,64).declaration();metadata[META_KEY]=json.dumps(alignment)
    save_file(state,str(saved),metadata=metadata)
    with factory() as db:
        row=db.query(TrainingRun).filter_by(id=1810).one();row.output_dir=str(saved.parent);db.commit()
    response=asyncio.run(request('POST','/training/runs/1810/native-io',json=dict(checkpoint=saved.name,cpu_threads=1)))
    assert response.status_code==400,response.text
    assert status(saved.parent)['state']=='idle'
