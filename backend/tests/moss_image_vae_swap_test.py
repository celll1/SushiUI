"""Actual paired MOSS Full codec migration, trained artifacts and strict restoration."""
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from PIL import Image
from diffusers import AutoencoderKL
from safetensors import safe_open
from core.training.full_parameter_trainer import FullParameterTrainer
from core.models.moss_image.loader import load_components
from core.models.moss_image.conditioning import encode_images,decode_latents
from core.models.moss_image.vae_alignment import latent_geometry
from core.models.components.latent_adapter import NormalizedImageVAE
from moss_image_training_public_test import package,topology


def target_codec(tmp_path,scale,channels):
    stages=scale.bit_length()
    codec=AutoencoderKL(in_channels=3,out_channels=3,latent_channels=channels,
        block_out_channels=(8,)*stages,down_block_types=('DownEncoderBlock2D',)*stages,
        up_block_types=('UpDecoderBlock2D',)*stages,norm_num_groups=4,layers_per_block=1,
        scaling_factor=1.7,shift_factor=.23)
    folder=tmp_path/'target_vae';codec.save_pretrained(folder)
    return folder


def dataset(tmp_path):
    items=[]
    for index in range(2):
        path=tmp_path/f'image{index}.png';Image.new('RGB',(48,32),(90+index*60,70,140)).save(path)
        items.append(dict(image_path=str(path),caption='a cat',width=48,height=32))
    return SimpleNamespace(unique_id='moss-swap',dataset_root=tmp_path,items=items,reload_for_epoch=lambda **kwargs:None)


@pytest.mark.parametrize('scale,channels',[(2,1),(16,3)])
@pytest.mark.parametrize('bundle',[True,False])
def test_full_swap_train_save_restore_and_resume(tmp_path,scale,channels,bundle,packed=False):
    base=package(tmp_path)
    if packed:
        import json
        from safetensors.torch import save_file
        from core.models.moss_image.model import MOSSImageTransformer
        from core.models.moss_image.residual_unet import native_config
        from core.models.moss_image.conversion import convert_shard
        config=dict(native_config(base),dim=256,ffn_dim=256,num_heads=4)
        base=MOSSImageTransformer(**config)
        source=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        save_file(base.state_dict(),str(source))
        source.with_name('config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
        converted=tmp_path/'packed.safetensors'
        convert_shard(source,converted,config,expected_keys=base.state_dict(),provenance={'test':True})
        source.write_bytes(converted.read_bytes())
    spec=topology(base,preserve=False)
    target=target_codec(tmp_path,scale,channels)
    data=dataset(tmp_path)
    options=dict(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=17,bundle_vae=bundle,full_finetune_dequantize_int8_base=packed,vae_swap_source='file:'+str(target),
            vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,
            dit_rewiring_mode='configure',dit_rewiring_spec=spec,
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    if packed:
        import copy
        denied=copy.deepcopy(options);denied['train_config']['full_finetune_dequantize_int8_base']=False
        with pytest.raises(ValueError,match='full_finetune_dequantize_int8_base'):FullParameterTrainer(**denied)
    trainer=FullParameterTrainer(**options)
    assert not packed or trainer.moss_full_dequantized_from_int8
    assert isinstance(trainer.vae,NormalizedImageVAE)
    assert not trainer.transformer.vae_latent_bridge.ready
    assert latent_geometry(trainer.transformer)==(channels*4,scale*2)
    values=dict(num_epochs=3,total_steps=1,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=1,sample_prompts=[{'positive':'a cat'}],sample_width=64,sample_height=32,
        sample_steps=2,sample_guidance_scale=1.,enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    trainer.train([data],**values)
    assert trainer.transformer.vae_latent_bridge.ready and not hasattr(trainer,'_moss_vae_calibration_source')
    assert list((trainer.output_dir/'samples').glob('*.webp'))
    checkpoint=trainer.output_dir/'run_step_000001.safetensors'
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:
        assert handle.metadata()['component.vae.embedded']==('1' if bundle else '0')
        assert any(key.startswith('vae.') for key in handle.keys()) is bundle
    # Embedded/locator targets must not depend on the old native codec directory.
    native=tmp_path/'shared'/'vae'
    assert native.resolve().is_relative_to(tmp_path.resolve())
    native.rename(tmp_path/'parked_native_vae')
    loaded=load_components(checkpoint,torch_dtype=torch.float32)
    assert isinstance(loaded['vae'],NormalizedImageVAE)
    from core.model_loader import ModelLoader
    assert ModelLoader.detect_model_type(str(checkpoint))=='moss_image'
    assert all(torch.equal(value.cpu(),loaded['vae'].inner.state_dict()[key].cpu()) for key,value in trainer.vae.inner.state_dict().items())
    assert loaded['transformer']._residual_unet_spec==trainer.transformer._residual_unet_spec
    device=next(trainer.transformer.parameters()).device
    x=torch.randn(1,channels*4,32//(scale*2),64//(scale*2),device=device)
    text=torch.randn(1,5,256,device=device);time=torch.tensor([400.],device=device)
    expected=trainer.transformer.eval()(x,time,text).sample
    loaded['transformer'].to(device).eval()
    torch.testing.assert_close(loaded['transformer'](x,time,text).sample,expected,atol=2e-6,rtol=2e-6)
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device=str(device)
    manager._install_moss_image(loaded,model_id='saved-swap',source_type='checkpoint',source=str(checkpoint))
    request=params(width=64,height=32,cfg_scale=1.)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(64,32) and request['moss_image_actual']['codec']['latent_channels']==channels
    resumed=FullParameterTrainer(resume_from_checkpoint='latest',**options)
    assert not hasattr(resumed,'_moss_vae_calibration_source')
    assert resumed.transformer._residual_unet_spec==trainer.transformer._residual_unet_spec
    for key,value in trainer.transformer.parent_token_io.state_dict().items():
        assert torch.equal(value.cpu(),resumed.transformer.parent_token_io.state_dict()[key].cpu())
    resumed.train([data],**dict(values,total_steps=2,resume_from_checkpoint='latest'))
    assert resumed._optimizer_update_step==2
    assert not packed or resumed.moss_full_dequantized_from_int8


def test_swap_mnt_pending_gradient_continuation(tmp_path,monkeypatch):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',2,4,8,2,swap=True)


def test_swap_public_http_and_yaml(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',vae_scale=16)


@pytest.fixture
def trained_swap(tmp_path):
    test_full_swap_train_save_restore_and_resume(tmp_path,16,3,True)
    return tmp_path/'run'/'run_step_000002.safetensors'


@pytest.mark.parametrize('method',['lora','controlnet','relora'])
def test_inherited_codec_adapter_training_and_generation(trained_swap,tmp_path,method,decompose=False,crop_options=None):
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.vae_alignment import codec_contract
    data=dataset(tmp_path)
    for item in data.items:item['reference_images']=[item['image_path']]
    options=dict(model_path=str(trained_swap),output_dir=str(tmp_path/'adapter_run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=17,bucket_strategy='resize',controlnet_type='lllite',
            text_encoding_mode='swap_onthefly',latent_encoding_mode='swap_onthefly'))
    options['train_config'].update(crop_options or {})
    if method=='controlnet':owner=ControlNetTrainer(**options,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    elif method=='relora':owner=ReLoRATrainer(**options,lora_rank=2,lora_alpha=2,relora_merge_every=1,restart_warmup_steps=0)
    else:owner=LoRATrainer(**options,lora_rank=2,lora_alpha=2,weight_decompose=decompose)
    metrics=[]
    crop_active=bool(crop_options and crop_options.get('crop_decode_loss_enable') and crop_options.get('crop_decode_loss_weight',0)>0)
    if crop_active:
        native_metric=owner.log_extra_metric
        def metric(name,value):
            metrics.append(name)
            return native_metric(name,value)
        owner.log_extra_metric=metric
    owner.train([data],num_epochs=1,total_steps=1,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=0,sample_prompts=[],enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode='swap_onthefly',latent_encoding_mode='swap_onthefly',**(crop_options or {}))
    if crop_active:assert 'crop_decode_loss' in metrics and 'crop_decode_grad_norm_ratio' in metrics
    artifact=next(owner.output_dir.glob('*step_000001.safetensors'))
    if method=='controlnet':
        control=MossImageControl.load(artifact,owner.transformer.config,topology=owner.transformer._residual_unet_spec,
            codec_geometry=codec_contract(owner.transformer))
        with pytest.raises(ValueError,match='identity'):
            MossImageControl.load(artifact,owner.transformer.config,topology=owner.transformer._residual_unet_spec)
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    components=load_components(trained_swap,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device=str(owner.device)
    manager._install_moss_image(components,model_id='swapped',source_type='checkpoint',source=str(trained_swap))
    request=params(width=64,height=32,cfg_scale=1.)
    if method=='controlnet':
        config=dict(model_path=str(artifact),strength=1.,start_step=0,end_step=1000,is_lllite=True)
        request.update(controlnets=[config],controlnet_images=[dict(config,image=Image.new('RGB',(64,32)))])
    else:request['loras']=[dict(path=str(artifact),strength=1.)]
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(64,32) and manager.base_latent_identity().latent_channels==3
    if method=='controlnet':assert request['moss_image_actual']['controls'][0]['format']=='moss-image-control-codec-v1'


@pytest.mark.parametrize('mutation',['missing_bridge','not_ready','nonfinite','missing_codec','missing_parent'])
def test_saved_codec_refuses_corrupt_structural_state(trained_swap,tmp_path,mutation):
    from safetensors.torch import load_file,save_file
    from core.models.moss_image.model import load_transformer
    values=load_file(str(trained_swap))
    with safe_open(str(trained_swap),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    if mutation=='missing_bridge':values.pop('vae_latent_bridge.input_halo' if 'vae_latent_bridge.input_halo' in values else 'vae_latent_bridge.input.projection.weight')
    elif mutation=='not_ready':values['vae_latent_bridge.calibrated' if 'vae_latent_bridge.calibrated' in values else 'vae_latent_bridge.input.calibrated'].fill_(False)
    elif mutation=='nonfinite':values['vae_latent_bridge.output_halo' if 'vae_latent_bridge.output_halo' in values else 'vae_latent_bridge.output.projection.weight'].fill_(float('nan'))
    elif mutation=='missing_codec':metadata={key:value for key,value in metadata.items() if not key.startswith('component.vae.')}
    else:values.pop('parent_token_io.features.fine_input.weight')
    broken=tmp_path/'broken.safetensors';save_file(values,str(broken),metadata=metadata)
    with pytest.raises((ValueError,RuntimeError)):load_transformer(broken,dtype=torch.float32)


def test_packed_base_materializes_before_swap_and_preserves_provenance(tmp_path):
    test_full_swap_train_save_restore_and_resume(tmp_path,16,3,True,packed=True)


def test_locator_codec_weight_drift_is_refused(tmp_path):
    from safetensors.torch import load_file,save_file
    test_full_swap_train_save_restore_and_resume(tmp_path,2,1,False)
    path=tmp_path/'target_vae'/'diffusion_pytorch_model.safetensors'
    values=load_file(str(path));values[next(iter(values))].add_(.01)
    save_file(values,str(path))
    with pytest.raises(ValueError,match='different latent space'):
        load_components(tmp_path/'run'/'run_step_000002.safetensors',torch_dtype=torch.float32)
