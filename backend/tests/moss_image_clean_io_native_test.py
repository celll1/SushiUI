"""Native/plain clean-head calibration preserves codec coordinates and rollback."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pytest
import torch
from safetensors.torch import save_file
from moss_image_native_io_api_test import api
from core.models.components import native_codec_io as native
from core.models.components.target_channel_io import predicts_clean
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.clean_io_conversion import calibrate
from core.models.moss_image.native_io_calibration import capture,prediction,rows


def source(plain):
    torch.manual_seed(404)
    model=MOSSImageTransformer(dim=32,ffn_dim=64,freq_dim=8,latent_channels=8,num_heads=2,
        num_layers=2,rope_base=10000.,text_dim=16).eval()
    record=dict(version=1,channels=2,scale=8,ndim=4,norm='batchnorm',norm_pack=2,
        input_channels=3,source='native-test-codec',target_identity='a'*16)
    if plain:native.install(model,record)
    return model,record


def cases(model,seed,count=2):
    rng=torch.Generator().manual_seed(seed)
    return [dict(state=torch.randn(2,model.config.latent_channels,4,6,generator=rng),
        timestep=torch.tensor([0.,750.]),text=torch.randn(2,5,model.config.text_dim,generator=rng),
        mask=torch.tensor([[1,1,1,1,1],[1,1,0,0,0]])) for _ in range(count)]


@pytest.mark.parametrize('plain',[False,True])
@pytest.mark.parametrize('summary',[False,True])
def test_native_fit_matches_independent_double_normal_equations(plain,summary):
    model,record=source(plain)
    if summary:
        from core.models.moss_image.partition_global import MossPartitionGlobalAdapter
        model.moss_partition_global_adapter=MossPartitionGlobalAdapter(8,32,4,2).eval()
        with torch.no_grad():model.moss_partition_global_adapter.out.weight.normal_(std=.1)
    before=dict(model.named_parameters());values={k:v.clone() for k,v in model.state_dict().items()}
    training,validation=cases(model,405),cases(model,406,1)
    features=[];targets=[]
    with torch.no_grad(),capture(model) as tap:
        for item in training:
            tap['case']=item;tap['readout'].clear()
            velocity=prediction(model,item);sigma=item['timestep']/1000
            clean=item['state']-sigma[:,None,None,None]*velocity
            for i,h in enumerate(tap['readout']):
                features.append(torch.cat((h,sigma[i]*h),-1).double().reshape(-1,64))
                targets.append(rows(clean[i:i+1]).double().reshape(-1,8))
        item=validation[0];velocity=prediction(model,item)
        held=item['state']-item['timestep'][:,None,None,None]/1000*velocity
    x,y=torch.cat(features),torch.cat(targets)
    coefficient=torch.linalg.solve(x.T@x+.01*x.square().sum(0).mean()*torch.eye(64,dtype=torch.float64),x.T@y).T
    rng=torch.get_rng_state().clone()
    report=calibrate(model,training,validation,ridge=.01,native_record=None if plain else record)
    torch.testing.assert_close(model.final_linear_video.weight,coefficient[:,:32].float(),rtol=0,atol=0)
    torch.testing.assert_close(model.vae_latent_bridge.output_time,coefficient[:,32:].float(),rtol=0,atol=0)
    assert predicts_clean(model) and native.declaration(model) is None and model.vae_latent_bridge.ready
    assert torch.equal(rng,torch.get_rng_state())
    actual=model(item['state'],item['timestep'],item['text'],item['mask'],return_clean_prediction=True).sample
    assert report['calibration']['clean_mse']==pytest.approx(float((actual.detach().double()-held.double()).square().mean()))
    for name,value in before.items():
        assert dict(model.named_parameters())[name] is value
        if name!='final_linear_video.weight':assert torch.equal(model.state_dict()[name],values[name])
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


@pytest.mark.parametrize('plain',[False,True])
@pytest.mark.parametrize('phase',['teacher_capture','readout_fit','validation_fitted'])
def test_native_cancel_restores_exact_parameters_and_declarations(plain,phase):
    model,record=source(plain);model._moss_codec_artifact_identity='cached'
    before=dict(model.named_parameters());state=deepcopy(model.state_dict());declaration=native.declaration(model)
    def stop(value):
        if value['phase']==phase:raise RuntimeError('cancel-native-clean')
    with pytest.raises(RuntimeError,match='cancel-native-clean'):
        calibrate(model,cases(model,407),cases(model,408,1),ridge=.01,progress=stop,native_record=record)
    assert getattr(model,'vae_latent_bridge',None) is None and native.declaration(model)==declaration
    assert model._moss_codec_artifact_identity=='cached'
    assert all(dict(model.named_parameters())[k] is v for k,v in before.items())
    assert all(torch.equal(model.state_dict()[k],v) for k,v in state.items())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def native_checkpoint(tmp_path,bundled):
    from moss_image_loader_test import saved_components
    from core.models.moss_image.codec_artifact import native_metadata
    parts=saved_components(tmp_path);model=parts['transformer'];path=tmp_path/'native.safetensors'
    metadata=dict(model_type='moss_image',moss_image_config=json.dumps(dict(model.config)))
    state=dict(model.state_dict())
    if bundled:
        metadata.update(native_metadata(parts['vae']))
        state.update({'vae.'+k:v for k,v in parts['vae'].state_dict().items()})
    save_file(state,str(path),metadata=metadata)
    path.with_name(path.name+'.components.json').write_text(json.dumps(dict(format='moss-components-v2',
        **{k:parts['component_paths'][k] for k in ('vae','tokenizer','text_encoder')})),encoding='utf-8')
    return path,parts


@pytest.mark.parametrize('bundled',[False,True])
def test_native_public_export_restores_codec_and_generates(tmp_path,bundled):
    from moss_image_native_io_pixel_residency_test import plan
    from core.models.moss_image.native_io_conversion import export_checkpoint
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_images
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    source,parts=native_checkpoint(tmp_path,bundled);digest=hashlib.sha256(source.read_bytes()).hexdigest()
    manifest,_=plan(tmp_path)
    output,report=export_checkpoint(source,tmp_path/'clean',calibration_manifest=manifest,ridge=.01,output_prediction='sample')
    loaded=load_components(output,torch_dtype=torch.float32);model=loaded['transformer']
    assert predicts_clean(model) and model.vae_latent_bridge.ready
    assert model.config.latent_channels==8 and report['channels']==2 and report['scale']==8
    assert loaded['provenance']['clean_codec_io']['calibration']['rows']>0
    pixels=torch.randn(1,3,32,32)
    torch.testing.assert_close(encode_images(parts['vae'],pixels,sample=False),encode_images(loaded['vae'],pixels,sample=False),rtol=1e-6,atol=1e-6)
    for name,value in parts['transformer'].state_dict().items():
        if name!='final_linear_video.weight':assert torch.equal(model.state_dict()[name],value)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(loaded,model_id='native-clean',source_type='checkpoint',source=str(output))
    images,_,_=manager.generate_txt2img(params(width=32,height=32,cfg_scale=1.))
    assert images[0].size==(32,32) and hashlib.sha256(source.read_bytes()).hexdigest()==digest


@pytest.mark.parametrize('layout',['flat','hybrid'])
def test_plain_checkpoint_clean_export_full_pending_resume(tmp_path,layout):
    import shutil
    from moss_image_native_io_target_checkpoint_test import target_checkpoint
    from moss_image_native_io_pixel_residency_test import plan
    from core.models.moss_image.native_io_conversion import export_checkpoint
    from core.models.moss_image.loader import load_components
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_vae_swap_test import dataset
    source,_=target_checkpoint(tmp_path,2,'target_native' if layout=='flat' else 'preserve_nd',layout,False,True,updates=1)
    plain,_=export_checkpoint(source,tmp_path/'plain')
    manifest,_=plan(tmp_path)
    clean,report=export_checkpoint(plain,tmp_path/'clean',calibration_manifest=manifest,ridge=.01,output_prediction='sample')
    assert report['source_native_io_migration']['version']==1
    parts=load_components(clean,torch_dtype=torch.float32)
    assert predicts_clean(parts['transformer']) and parts['declared_vae'] is not None
    base=dict(model_path=str(clean),device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=91,bundle_vae=True,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    options=dict(num_epochs=6,total_steps=4,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',
        multi_noise_timesteps=2,gradient_accumulation_steps=2)
    data=dataset(tmp_path);full=FullParameterTrainer(output_dir=str(tmp_path/'full'),**base)
    full.train([data],**options)
    folder=tmp_path/'learn';folder.mkdir()
    for file in full.output_dir.glob('*step_000001*'):
        if file.is_dir():shutil.copytree(file,folder/file.name)
        else:shutil.copy2(file,folder/file.name)
    resumed=FullParameterTrainer(output_dir=str(folder),resume_from_checkpoint='latest',**base)
    resumed.train([data],**dict(options,resume_from_checkpoint='latest'))
    for name,value in resumed.transformer.state_dict().items():torch.testing.assert_close(value,full.transformer.state_dict()[name],rtol=0,atol=0)
    assert predicts_clean(load_components(folder/'learn_step_000004.safetensors',torch_dtype=torch.float32)['transformer'])


@pytest.mark.parametrize('bundled',[False,True])
def test_native_clean_full_training_resave(tmp_path,bundled):
    from moss_image_native_io_pixel_residency_test import plan
    from core.models.moss_image.native_io_conversion import export_checkpoint
    from core.models.moss_image.loader import load_components
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_vae_swap_test import dataset
    source,_=native_checkpoint(tmp_path,bundled);manifest,_=plan(tmp_path)
    clean,_=export_checkpoint(source,tmp_path/'clean',calibration_manifest=manifest,ridge=.01,output_prediction='sample')
    full=FullParameterTrainer(model_path=str(clean),output_dir=str(tmp_path/'full'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=91,bundle_vae=True,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    full.train([dataset(tmp_path)],num_epochs=2,total_steps=1,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    restored=load_components(tmp_path/'full/full_step_000001.safetensors',torch_dtype=torch.float32)
    assert predicts_clean(restored['transformer']) and restored['transformer'].vae_latent_bridge.ready


@pytest.mark.parametrize('kind',['native','plain'])
def test_actual_public_native_clean_worker(tmp_path,api,kind):
    import asyncio
    import shutil
    from moss_image_native_io_api_test import wait
    from moss_image_native_io_pixel_residency_test import plan
    from core.models.moss_image.native_io_conversion import export_checkpoint
    from core.models.moss_image.loader import load_components
    if kind=='native':source,_=native_checkpoint(tmp_path,True)
    else:
        from moss_image_native_io_target_checkpoint_test import target_checkpoint
        original,_=target_checkpoint(tmp_path,2,'target_native','flat',False,True,updates=1)
        source,_=export_checkpoint(original,tmp_path/'plain')
    folder=tmp_path/'run';folder.mkdir(exist_ok=True);selected=folder/'run_step_000002.safetensors'
    shutil.copy2(source,selected)
    shutil.copy2(source.with_name(source.name+'.components.json'),selected.with_name(selected.name+'.components.json'))
    (folder/'run_step_000002_state.json').write_text('{}',encoding='utf-8')
    torch.save({},folder/'run_step_000002_optimizer.pt')
    manifest,_=plan(tmp_path);digest=hashlib.sha256(selected.read_bytes()).hexdigest();request,_=api
    async def exercise():
        response=await request('POST','/training/runs/1810/native-io',json=dict(checkpoint=selected.name,
            output_prediction='sample',calibration_manifest=str(manifest),ridge=.01))
        assert response.status_code==202,response.text
        result=await wait(request);assert result['state']=='completed',result
        return result
    result=asyncio.run(exercise())
    assert predicts_clean(load_components(result['path'],torch_dtype=torch.float32)['transformer'])
    assert hashlib.sha256(selected.read_bytes()).hexdigest()==digest
    assert not list(Path(result['path']).parent.parent.glob('.moss-native-io-*'))


@pytest.mark.parametrize('mutation',['training','grad','precision','geometry','identity'])
def test_native_preflight_refuses_without_mutation(mutation):
    model,record=source(True)
    if mutation=='training':model.train()
    elif mutation=='grad':model.video_embedder.weight.grad=torch.ones_like(model.video_embedder.weight)
    elif mutation=='precision':model.to(dtype=torch.bfloat16)
    elif mutation=='geometry':record=dict(record,channels=3)
    else:record=dict(record,target_identity='b'*16)
    state=deepcopy(model.state_dict());parameters=dict(model.named_parameters());decl=native.declaration(model)
    with pytest.raises(ValueError):calibrate(model,cases(model,411),cases(model,412,1),ridge=.01,native_record=record)
    assert native.declaration(model)==decl and getattr(model,'vae_latent_bridge',None) is None
    assert all(dict(model.named_parameters())[k] is v for k,v in parameters.items())
    assert all(torch.equal(model.state_dict()[k],v) for k,v in state.items())


@pytest.mark.parametrize('key,value',[('source_identity','b'*16),('target_identity','b'*16),
    ('old_channels',3),('old_scale',16),('output_prediction',None)])
def test_native_bundle_rejects_changed_clean_coordinates(tmp_path,key,value):
    from core.models.moss_image.codec_artifact import native_metadata,validate_clean_alignment
    from core.models.common.vae_source import read_vae_declaration,latent_space_hash
    from moss_image_loader_test import saved_components
    parts=saved_components(tmp_path);codec=read_vae_declaration(native_metadata(parts['vae']))
    record=dict(version=1,channels=2,scale=8,ndim=4,norm='batchnorm',norm_pack=2,input_channels=3,
        source=parts['component_paths']['vae'],target_identity=latent_space_hash(codec['hash'],codec['config']))
    alignment=dict(native.identity_declaration(record),channel_io='target_channels_v1',output_prediction='sample_v1')
    validate_clean_alignment(codec,alignment)
    with pytest.raises(ValueError):validate_clean_alignment(codec,dict(alignment,**{key:value}))
