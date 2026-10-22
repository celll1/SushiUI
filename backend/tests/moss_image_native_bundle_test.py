"""Native Full codec embedding, original-free restoration and continuation."""
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from core.training.full_parameter_trainer import FullParameterTrainer
from core.models.moss_image.loader import load_components
from moss_image_training_public_test import package
from moss_image_vae_swap_test import dataset


def trainer_options(tmp_path):
    return dict(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=47,bundle_vae=True,text_encoding_mode='swap_onthefly',latent_encoding_mode='swap_onthefly'))


@pytest.mark.parametrize('sharded',[False,True])
def test_native_bundle_train_generate_and_resume_without_external_codec(tmp_path,monkeypatch,sharded):
    if sharded:
        from core.models.common import quantized_export
        monkeypatch.setattr(quantized_export,'DEFAULT_EXPORT_SHARD_BYTES',32768)
    package(tmp_path)
    options=trainer_options(tmp_path)
    trainer=FullParameterTrainer(**options)
    with torch.no_grad():
        trainer.vae.bn.running_mean.copy_(torch.linspace(-.3,.3,trainer.vae.bn.running_mean.numel(),device=trainer.vae.bn.running_mean.device))
        trainer.vae.bn.running_var.fill_(1.7)
    data=dataset(tmp_path)
    values=dict(num_epochs=3,total_steps=1,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=1,sample_prompts=[{'positive':'a cat'}],sample_width=32,sample_height=32,
        sample_steps=2,sample_guidance_scale=1.,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    trainer.train([data],**values)
    saved=trainer.output_dir/('run_step_000001.safetensors.index.json' if sharded else 'run_step_000001.safetensors')
    if sharded:assert saved.name.endswith('.index.json')
    else:assert saved.suffix=='.safetensors'
    from core.models.common.single_file_format import read_metadata
    metadata=read_metadata(str(saved))
    assert metadata['component.vae.identity_native']=='1' and metadata['component.vae.embedded']=='1'
    original=tmp_path/'shared'/'vae'
    assert original.resolve().is_relative_to(tmp_path.resolve())
    original.rename(tmp_path/'parked_native_vae')
    restored=load_components(saved,torch_dtype=torch.float32)
    assert restored['declared_vae'] is None and not hasattr(restored['transformer'],'vae_latent_bridge')
    for key,value in trainer.vae.state_dict().items():
        assert value.dtype==restored['vae'].state_dict()[key].dtype
        assert torch.equal(value.cpu(),restored['vae'].state_dict()[key].cpu())
    with pytest.raises(ValueError,match='cannot be overridden'):load_components(saved,vae_path=str(tmp_path/'parked_native_vae'))
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device=str(trainer.device)
    manager._install_moss_image(restored,model_id='native-bundle',source_type='checkpoint',source=str(saved))
    request=params(width=32,height=32,cfg_scale=1.)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(32,32) and request['moss_image_actual']['codec']['identity_native'] is True
    assert manager.base_latent_identity().vae_hash==restored['codec_identity'].latent_hash
    from core.models.moss_image.training_options import preflight_training
    for bundled in (None,False):
        with pytest.raises(ValueError,match='requires bundle_vae=true'):
            preflight_training(dict(model_path=str(saved),bundle_vae=bundled),method='full_finetune')
    resumed=FullParameterTrainer(resume_from_checkpoint='latest',**options)
    for key,value in trainer.vae.state_dict().items():assert torch.equal(value.cpu(),resumed.vae.state_dict()[key].cpu())
    resumed.train([data],**dict(values,total_steps=2,resume_from_checkpoint='latest'))
    assert resumed._optimizer_update_step==2
    from core.training.lora_trainer import LoRATrainer
    owner=LoRATrainer(model_path=str(saved),output_dir=str(tmp_path/'lora'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,lora_rank=2,lora_alpha=2,
        train_config=dict(text_encoding_mode='swap_onthefly',latent_encoding_mode='swap_onthefly'))
    owner.train([data],**dict(values,sample_every_n_steps=0))
    assert owner._optimizer_update_step==1
    assert owner.vae_identity.latent_hash==restored['codec_identity'].latent_hash
    artifact=owner.output_dir/'lora_step_000001.safetensors'
    with safe_open(str(artifact),framework='pt',device='cpu') as handle:
        assert handle.metadata()['sushi.base.latent_channels']==str(restored['vae'].config.latent_channels)
    request=params(width=32,height=32,cfg_scale=1.);request['loras']=[dict(path=str(artifact),strength=1.)]
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(32,32)


@pytest.fixture
def native_artifact(tmp_path):
    package(tmp_path)
    trainer=FullParameterTrainer(**trainer_options(tmp_path))
    path=trainer.adapter.save_checkpoint(0,0,tmp_path/'native.safetensors')
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    return path,load_file(str(path)),metadata


@pytest.mark.parametrize('mutation',['hash','weight','missing_weight','missing_payload','missing_declaration','norm','channels','class'])
def test_native_bundle_refuses_corruption(native_artifact,tmp_path,mutation):
    source,state,metadata=native_artifact
    if mutation=='hash':metadata['component.vae.hash']='f'*16
    elif mutation=='weight':state['vae.encoder.conv_in.weight'].add_(.01)
    elif mutation=='missing_weight':state.pop('vae.decoder.conv_out.weight')
    elif mutation=='missing_payload':state={key:value for key,value in state.items() if not key.startswith('vae.')}
    elif mutation=='missing_declaration':metadata={key:value for key,value in metadata.items() if not key.startswith('component.vae.')}
    elif mutation=='norm':metadata['component.vae.norm']='identity'
    elif mutation=='channels':metadata['component.vae.channels']='3'
    else:metadata['component.vae.class']='AutoencoderKL'
    broken=tmp_path/'broken.safetensors';save_file(state,str(broken),metadata=metadata)
    broken.with_name(broken.name+'.components.json').write_bytes(source.with_name(source.name+'.components.json').read_bytes())
    with pytest.raises((ValueError,RuntimeError)):load_components(broken,torch_dtype=torch.float32)
