"""Real clean-head package restoration, generation, training and CPU worker."""
from copy import deepcopy
import asyncio
import hashlib
import json
from pathlib import Path
import pytest
import torch
from core.models.moss_image.native_io_conversion import export_checkpoint
from core.models.moss_image.loader import load_components
from core.models.components.target_channel_io import predicts_clean
from moss_image_native_io_target_checkpoint_test import target_checkpoint
from moss_image_native_io_pixel_residency_test import plan
from moss_image_native_io_api_test import api,wait


def converted(root,*,layout='flat',scale=2):
    source,_=target_checkpoint(root,scale,'target_native' if layout=='flat' else 'preserve_nd',layout,False,True,updates=1)
    manifest,_=plan(root)
    if scale==16 or layout!='flat':
        document=json.loads(manifest.read_text(encoding='utf-8'));document.update(width=128,height=128)
        manifest.write_text(json.dumps(document),encoding='utf-8')
    output,report=export_checkpoint(source,root/'clean',calibration_manifest=manifest,ridge=.01,output_prediction='sample')
    return source,output,report


def test_real_clean_checkpoint_restore_generation_metadata_and_full_resume(tmp_path,monkeypatch):
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_vae_swap_test import dataset
    source,path,report=converted(tmp_path)
    parts=load_components(path,torch_dtype=torch.float32);model=parts['transformer']
    assert predicts_clean(model) and model.vae_latent_bridge.ready
    assert parts['provenance']['clean_codec_io']['calibration']['clean_mse']==report['calibration']['clean_mse']
    assert not hasattr(model.vae_latent_bridge,'output_noise')
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='clean',source_type='checkpoint',source=str(path))
    request=params(width=32,height=32,cfg_scale=1.)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(32,32)
    assert request['moss_image_actual']['provenance']['clean_codec_io']['output_prediction']=='sample_v1'
    assert request['moss_image_actual']['codec_layout']['output_prediction']=='sample_v1'
    from utils import image_utils
    from PIL import Image
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    name=image_utils.save_image_with_metadata(images[0],request,model_info=manager.current_model_info,output_filename='clean.png')
    with Image.open(tmp_path/name) as saved:assert json.loads(saved.info['moss_image_actual'])['codec_layout']['loss_target']=='sample'
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    base=dict(model_path=str(path),device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=91,bundle_vae=True,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    options=dict(num_epochs=6,total_steps=4,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',
        multi_noise_timesteps=2,gradient_accumulation_steps=2)
    data=dataset(tmp_path)
    import shutil
    full=FullParameterTrainer(output_dir=str(tmp_path/'full'),**base)
    assert full.arch.prediction_target=='sample'
    full.train([data],**options)
    folder=tmp_path/'learn';folder.mkdir()
    for file in full.output_dir.glob('*step_000001*'):
        if file.is_dir():shutil.copytree(file,folder/file.name)
        else:shutil.copy2(file,folder/file.name)
    resumed=FullParameterTrainer(output_dir=str(folder),resume_from_checkpoint='latest',**base)
    resumed.train([data],**dict(options,resume_from_checkpoint='latest'))
    for name,value in resumed.transformer.state_dict().items():torch.testing.assert_close(value,full.transformer.state_dict()[name],rtol=0,atol=0)
    restored=load_components(folder/'learn_step_000004.safetensors',torch_dtype=torch.float32)
    assert restored['provenance']['clean_codec_io']==parts['provenance']['clean_codec_io']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==source_hash


@pytest.mark.parametrize('scale',[2,16])
def test_parent_clean_phase_calibration_preserves_unet_structure(tmp_path,scale):
    source,_=target_checkpoint(tmp_path,scale,'preserve_nd','hybrid',False,True,updates=1)
    original=load_components(source,torch_dtype=torch.float32)['transformer'];spec=deepcopy(original._residual_unet_spec)
    manifest,_=plan(tmp_path);value=json.loads(manifest.read_text(encoding='utf-8'));value.update(width=128,height=128)
    manifest.write_text(json.dumps(value),encoding='utf-8')
    path,report=export_checkpoint(source,tmp_path/'clean',calibration_manifest=manifest,ridge=.01,output_prediction='sample')
    model=load_components(path,torch_dtype=torch.float32)['transformer']
    assert model._residual_unet_spec==spec and predicts_clean(model)
    assert report['calibration']['rows']>0 and report['calibration']['clean_mse']>=0
    from core.models.moss_image.native_io_calibration import capture
    from core.models.moss_image.native_io_parent import regression_rows
    channels=model.vae_latent_bridge.channels;grid=128//(scale*2);generator=torch.Generator().manual_seed(113)
    states=torch.randn(1,channels*4,grid,grid,generator=generator);text=torch.randn(1,5,model.config.text_dim,generator=generator)
    item=dict(state=states,timestep=torch.tensor([300.]),text=text,mask=None)
    with torch.no_grad(),capture(model) as tapped:
        tapped['case']=item
        actual=model(states,item['timestep'],text,return_clean_prediction=True).sample
        design,_=regression_rows(model.parent_token_io,tapped['readout'][0],tapped['parent_head'][0],torch.zeros_like(states))
        base=model.final_linear_video.weight.reshape(channels,4,model.config.dim).flatten(1)
        time=model.vae_latent_bridge.output_time.reshape(channels,4,model.config.dim).flatten(1)
        expected=torch.einsum('bnpi,ci->bnpc',design,base+.3*time).transpose(2,3).flatten(2).transpose(1,2).reshape_as(states)
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)

    for name,value in original.state_dict().items():
        if not name.startswith(('final_linear_video.','vae_latent_bridge.')):torch.testing.assert_close(model.state_dict()[name],value,rtol=0,atol=0)

    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(load_components(path,torch_dtype=torch.float32),model_id='parent-clean',source_type='checkpoint',source=str(path))
    images,_,_=manager.generate_txt2img(params(width=128,height=128,cfg_scale=1.,steps=2))
    assert images[0].size==(128,128)


def test_public_cpu_worker_clean_job_and_default_contract(tmp_path,api):
    request,_=api
    source,_=target_checkpoint(tmp_path,2,'target_native','flat',False,True,updates=1)
    manifest,_=plan(tmp_path);before=hashlib.sha256(source.read_bytes()).hexdigest()
    async def exercise():
        response=await request('POST','/training/runs/1810/native-io',json=dict(output_prediction='sample',calibration_manifest=str(manifest),ridge=.01))
        assert response.status_code==202,response.text
        result=await wait(request);assert result['state']=='completed',result
        assert result['cuda_initialized'] is False
        return result
    result=asyncio.run(exercise())
    assert predicts_clean(load_components(result['path'],torch_dtype=torch.float32)['transformer'])
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before
    assert not list(Path(result['path']).parent.parent.glob('.moss-native-io-*'))


@pytest.mark.parametrize('body',[dict(output_prediction='epsilon'),dict(output_prediction='sample'),
    dict(output_prediction='sample',calibration_manifest='x',ridge=.01,optimizer_state='unsupported')])
def test_public_clean_request_refusals_before_worker(tmp_path,api,body):
    request,_=api
    async def exercise():
        response=await request('POST','/training/runs/1810/native-io',json=body)
        assert response.status_code==422,response.text
    asyncio.run(exercise())
