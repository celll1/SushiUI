"""Standalone MOSS codec training must never load DiT or Qwen."""
import json
from pathlib import Path

import pytest
import torch
from diffusers import AutoencoderKLFlux2
from core.models.moss_image.vae_training import load_training_vae
from core.training.vae.vae_config import resolve_vae_training_config, VaeConfigError
from core.training.vae.vae_trainer import VaeTrainer
from moss_image_loader_test import saved_components


def trainer(root, source, **options):
    cfg=resolve_vae_training_config({'vae':dict(dict(dtype='fp32',lpips_weight=0,pattern_weight=0,
        l_invented_weight=0,ycbcr_dc_weight=0,num_workers=0),**options),
        'train':dict(steps=4,lr=.001,optimizer='adamw')},base_model_path=str(source))
    owner=VaeTrainer(cfg,output_dir=str(root),run_name='codec')
    owner.load_base_vae();owner.select_trainable();owner.build_optimizer();owner.build_losses()
    return owner


def deny_backbones(monkeypatch):
    def denied(*args,**kwargs):raise AssertionError('VAE training loaded a backbone')
    monkeypatch.setattr('core.models.moss_image.loader.load_transformer',denied)
    monkeypatch.setattr('core.models.moss_image.loader.load_text_encoder',denied)


def update(owner,pixels):
    owner.optimizer.zero_grad(set_to_none=True)
    loss,_=owner._train_micro_step(pixels,1)
    owner.optimizer.step();owner.lr_scheduler.step();owner.global_step+=1
    return loss


@pytest.mark.parametrize('source_kind',['package','transformer','embedded','sharded','locator'])
def test_raw_codec_source_without_backbones(tmp_path,monkeypatch,source_kind):
    parts=saved_components(tmp_path)
    expected=parts['vae'].state_dict()
    source=tmp_path/'base'
    if source_kind=='transformer':source=source/'transformer'
    elif source_kind in ('embedded','sharded','locator'):
        from core.models.moss_image.codec_artifact import native_metadata
        from core.models.common.quantized_export import ShardWriter
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(dict(parts['transformer'].config)))
        if source_kind!='locator':metadata.update(native_metadata(parts['vae']))
        source=tmp_path/'full.safetensors'
        writer=ShardWriter(str(source),metadata,8192 if source_kind=='sharded' else 2**30)
        for key,value in parts['transformer'].state_dict().items():writer.add(key,value)
        if source_kind!='locator':
            for key,value in expected.items():writer.add('vae.'+key,value)
        source=Path(writer.close())
        if source_kind=='locator':
            source.with_name(source.name+'.components.json').write_text(json.dumps(dict(
                format='moss-components-v1',text_encoder='missing-text',vae='shared/vae')),encoding='utf-8')
    deny_backbones(monkeypatch)
    owner=trainer(tmp_path/'run',source)
    assert type(owner.vae).__name__=='AutoencoderKLFlux2'
    assert owner._base_vae_identity['format']=='moss_model'
    for key,value in expected.items():torch.testing.assert_close(owner.vae.state_dict()[key],value,rtol=0,atol=0)
    assert not torch.cuda.is_initialized()


def test_decoder_update_resume_export_and_native_generation(tmp_path,monkeypatch):
    saved_components(tmp_path)
    owner=trainer(tmp_path/'run',tmp_path/'base')
    original={key:value.clone() for key,value in owner.vae.state_dict().items()}
    pixels=torch.rand(1,3,32,32)*2-1
    with torch.no_grad():
        expected=owner.loss_bank(owner.vae.decode(owner.vae.encode(pixels).latent_dist.mode()).sample,pixels,None)[0].item()
    assert update(owner,pixels)==pytest.approx(expected)
    assert any(not torch.equal(value,owner.vae.state_dict()[key]) for key,value in original.items() if key.startswith('decoder.'))
    for key,value in original.items():
        if key.startswith(('encoder.','quant_conv.','bn.')):torch.testing.assert_close(owner.vae.state_dict()[key],value,rtol=0,atol=0)
    checkpoint=owner.save_checkpoint(1)
    resumed=trainer(tmp_path/'resumed',tmp_path/'base')
    resumed.load_checkpoint(checkpoint)
    assert resumed.global_step==1
    assert update(resumed,pixels)==pytest.approx(update(owner,pixels),abs=0)
    for key,value in owner.vae.state_dict().items():torch.testing.assert_close(resumed.vae.state_dict()[key],value,rtol=0,atol=0)
    export=owner.save_diffusers_vae(2)
    loaded=AutoencoderKLFlux2.from_pretrained(export,local_files_only=True)
    for key,value in owner.vae.state_dict().items():torch.testing.assert_close(loaded.state_dict()[key],value,rtol=0,atol=0)
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import decode_latents
    restored=load_components(tmp_path/'base',vae_path=export,torch_dtype=torch.float32)
    with torch.no_grad():rgb=decode_latents(restored['vae'],torch.randn(1,8,2,2))
    assert rgb.shape==(1,3,32,32) and torch.isfinite(rgb).all()
    info=json.loads((export/'sushi_vae_training.json').read_text(encoding='utf-8'))
    assert info['encoder_trained'] is False and info['base_vae']['vae_class']=='AutoencoderKLFlux2'
    assert not torch.cuda.is_initialized()


def test_incompatible_bare_export_refused_before_updates(tmp_path):
    saved_components(tmp_path)
    with pytest.raises(VaeConfigError,match='Bare LDM export'):
        trainer(tmp_path/'run',tmp_path/'base',export_bare_ldm=True)


@pytest.mark.parametrize('embedded',[True,False])
def test_saved_swapped_rgb_codec_is_the_training_target(tmp_path,monkeypatch,embedded):
    from diffusers import AutoencoderKL
    from safetensors.torch import save_file
    from core.models.common.single_file_format import build_component_metadata
    from core.models.common.vae_source import resolve_vae_source
    parts=saved_components(tmp_path)
    codec=AutoencoderKL(in_channels=3,out_channels=3,block_out_channels=(8,8),
        down_block_types=('DownEncoderBlock2D',)*2,up_block_types=('UpDecoderBlock2D',)*2,
        layers_per_block=1,latent_channels=4,norm_num_groups=8)
    directory=tmp_path/'replacement';codec.save_pretrained(directory)
    facts=resolve_vae_source('file:'+str(directory),arch='moss_image',download=False)
    metadata=build_component_metadata(vae_type='custom',vae_channels=4,vae_embedded=embedded,
        vae_prefix='vae.' if embedded else None,vae_class='AutoencoderKL',vae_config=dict(codec.config),
        vae_scale_factor=2,vae_scale_temporal=1,vae_norm='shift_scale',vae_norm_pack=1,
        vae_hash=facts.content_hash,vae_locator='path:'+str(directory),
        vae_struct_native=False,vae_identity_native=False)
    metadata['model_type']='moss_image'
    state=dict(parts['transformer'].state_dict())
    if embedded:state.update({'vae.'+key:value for key,value in codec.state_dict().items()})
    source=tmp_path/'swapped.safetensors';save_file(state,str(source),metadata=metadata)
    deny_backbones(monkeypatch)
    owner=trainer(tmp_path/'run',source)
    assert type(owner.vae).__name__=='AutoencoderKL'
    for key,value in codec.state_dict().items():torch.testing.assert_close(owner.vae.state_dict()[key],value,rtol=0,atol=0)
    assert update(owner,torch.rand(1,3,32,32)*2-1)>0
    if not embedded:
        with torch.no_grad():codec.decoder.conv_out.bias.add_(1)
        codec.save_pretrained(directory)
        with pytest.raises(ValueError,match='different latent space'):
            load_training_vae(source)


def test_public_create_read_edit_and_worker_vae_config(tmp_path,monkeypatch,model_path_override=None):
    import asyncio
    import httpx
    import yaml
    from fastapi import FastAPI
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from api import routes
    from database.models import DatasetBase,TrainingBase,Dataset,TrainingRun
    from core.training import training_utils
    from core.training.train_runner import _prepare_training_process_config
    if model_path_override is None:saved_components(tmp_path)
    engine=create_engine('sqlite:///'+str(tmp_path/'test.db'),connect_args={'check_same_thread':False})
    DatasetBase.metadata.create_all(engine);TrainingBase.metadata.create_all(engine)
    factory=sessionmaker(bind=engine)
    with factory() as db:
        db.add(Dataset(id=1,name='moss-vae',path=str(tmp_path),total_items=2));db.commit()
    def database():
        with factory() as db:yield db
    monkeypatch.setattr(training_utils,'get_training_base_dir',lambda:str(tmp_path/'runs'))
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    app.dependency_overrides[routes.get_training_db]=database
    app.dependency_overrides[routes.get_datasets_db]=database
    async def request(verb,path,**kwargs):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.request(verb,path,**kwargs)
    body=dict(base_model_path=str(model_path_override or tmp_path/'base'),training_method='vae_decoder',dataset_configs=[{'dataset_id':1}],
        run_name='moss-codec',total_steps=2,epochs=None,
        vae_config=dict(vae_source='model',dtype='fp32',lpips_weight=0,num_workers=0))
    response=asyncio.run(request('POST','/api/v1/training/runs',json=body))
    assert response.status_code==201,response.text
    run_id=response.json()['id']
    with factory() as db:
        row=db.query(TrainingRun).filter_by(id=run_id).one()
        process,_,_,method=_prepare_training_process_config(yaml.safe_load(row.config_yaml),body['base_model_path'])
    assert method=='vae_decoder'
    cfg=resolve_vae_training_config(process,base_model_path=body['base_model_path'])
    assert cfg['vae_path']==body['base_model_path'] and cfg['train_encoder'] is False
    response=asyncio.run(request('GET',f'/api/v1/training/runs/{run_id}/params'))
    assert response.status_code==200,response.text
    assert response.json()['vae_config']['vae_source']=='model'
    body['vae_config']['decoder_blocks']='conv_out'
    response=asyncio.run(request('PUT',f'/api/v1/training/runs/{run_id}',json=body))
    assert response.status_code==200,response.text
    response=asyncio.run(request('GET',f'/api/v1/training/runs/{run_id}/params'))
    assert response.json()['vae_config']['decoder_blocks']=='conv_out'
    body['vae_config'].update(train_encoder=True)
    response=asyncio.run(request('PUT',f'/api/v1/training/runs/{run_id}',json=body))
    assert response.status_code in (400,422) and 'acknowledge_latent_space_break' in response.text
    response=asyncio.run(request('GET',f'/api/v1/training/runs/{run_id}/params'))
    assert response.json()['vae_config']['train_encoder'] is False
    body['run_name']='invalid-encoder'
    response=asyncio.run(request('POST','/api/v1/training/runs',json=body))
    assert response.status_code==400 and 'acknowledge_latent_space_break' in response.text
    with factory() as db:assert db.query(TrainingRun).count()==1
    engine.dispose()


@pytest.mark.parametrize('decoder_blocks',['all','up_blocks','mid_block','conv_out'])
def test_native_decoder_scope_and_frozen_complement(tmp_path,decoder_blocks):
    saved_components(tmp_path)
    owner=trainer(tmp_path/'run',tmp_path/'base',decoder_blocks=decoder_blocks)
    before=owner._compute_frozen_fingerprint()
    assert update(owner,torch.rand(1,3,32,32)*2-1)>0
    assert owner._compute_frozen_fingerprint()==before
    assert any(parameter.grad is not None for parameter in owner.trainable_params)
    assert all(parameter.grad is None for parameter in owner.vae.encoder.parameters())


def test_actual_pixel_loop_accumulation_ema_validation_and_stop(tmp_path,monkeypatch):
    from PIL import Image
    saved_components(tmp_path)
    paths=[]
    for index in range(3):
        path=tmp_path/f'image{index}.png';Image.new('RGB',(40+index*8,48),(40*index,80,120)).save(path)
        paths.append({'image_path':str(path)})
    cfg=resolve_vae_training_config({'vae':dict(dtype='fp32',resolution=64,validation_resolution=64,
        validation_num_images=1,validation_every=1,lpips_weight=0,num_workers=0,ema_enabled=True,
        crop_scale_policy='mixed',crop_scale_max_downscale=2),
        'train':dict(steps=2,gradient_accumulation_steps=2,optimizer='adamw',lr=.001),
        'save':dict(save_every=1)},base_model_path=str(tmp_path/'base'))
    owner=VaeTrainer(cfg,output_dir=str(tmp_path/'loop'),run_name='pixels')
    deny_backbones(monkeypatch)
    assert owner.train(paths) is False
    assert owner.global_step==2 and owner._ema_updates==2 and owner._last_val_step==2
    assert (owner.output_dir/'pixels_vae/config.json').is_file()
    assert (owner.output_dir/'pixels_vae_noema/config.json').is_file()
    stopped=VaeTrainer(dict(cfg),output_dir=str(tmp_path/'stopped'),run_name='stopped')
    stopped.output_dir.mkdir();(stopped.output_dir/'.stop_training').touch()
    assert stopped.train(paths) is True and stopped.global_step==0
    assert not (stopped.output_dir/'stopped_vae').exists()
    assert not torch.cuda.is_initialized()



def test_encoder_opt_in_requires_both_gates_and_marks_export(tmp_path):
    saved_components(tmp_path)
    with pytest.raises(VaeConfigError,match='acknowledge_latent_space_break'):
        trainer(tmp_path/'denied',tmp_path/'base',train_encoder=True)
    owner=trainer(tmp_path/'run',tmp_path/'base',train_encoder=True,acknowledge_latent_space_break=True,
        train_decoder=True,decoder_blocks='conv_out',encoder_blocks='conv_out',kl_weight=.01)
    before=owner.vae.encoder.conv_out.weight.detach().clone()
    assert update(owner,torch.rand(1,3,32,32)*2-1)>0
    assert not torch.equal(before,owner.vae.encoder.conv_out.weight)
    assert owner.vae.decoder.conv_out.weight.grad is not None
    export=owner.save_diffusers_vae(1)
    assert export.name.endswith('_vae_encoder_trained')
    assert json.loads((export/'sushi_vae_training.json').read_text(encoding='utf-8'))['encoder_trained'] is True


def test_declared_non_rgb_or_5d_codec_refused_before_loading(tmp_path,monkeypatch):
    from dataclasses import replace
    from core.models.common.vae_source import resolve_vae_source
    saved_components(tmp_path)
    resolved=resolve_vae_source('file:'+str(tmp_path/'shared/vae'),download=False)
    source=tmp_path/'marker.safetensors';source.touch()
    monkeypatch.setattr('core.models.moss_image.vae_training.read_metadata',lambda path:{})
    for unsupported in (replace(resolved,ndim=5),replace(resolved,config=dict(resolved.config,in_channels=2,out_channels=2))):
        monkeypatch.setattr('core.models.moss_image.vae_training.load_declared_latent_io',lambda *a,**kw:unsupported)
        with pytest.raises(ValueError,match='VAE image training'):load_training_vae(source)
