"""Plain MOSS native IO has channel-outer seeds and bound codec restoration."""
import json
from copy import deepcopy
import pytest
import torch
from core.models.components import native_codec_io as native
from core.models.moss_image.native_io_conversion import convert, changed_parameter
from core.models.moss_image.vae_alignment import latent_geometry, codec_contract, codec_source_identity
from moss_image_target_channel_io_test import make_model


def source(old=3,new=5,gaussian=False):
    model,_,_=make_model(old,new,gaussian)
    model.vae_latent_bridge.declaration['target_identity']='a'*64
    return model


@pytest.mark.parametrize('old,new,gaussian',[(3,5,False),(5,3,False),(4,4,False),(3,5,True),(4,4,True)])
@pytest.mark.parametrize('summary',[False,True])
def test_channel_outer_central_seed_and_shared_parameters(old,new,gaussian,summary):
    model=source(old,new,gaussian)
    if summary:
        from core.models.moss_image.partition_global import MossPartitionGlobalAdapter
        model.moss_partition_global_adapter=MossPartitionGlobalAdapter(model.config.latent_channels,model.config.dim,4,2).eval()
    width=model.config.latent_channels//4
    prior=deepcopy(model);params=dict(model.named_parameters());rng=torch.get_rng_state().clone()
    report=convert(model)
    assert torch.equal(torch.get_rng_state(),rng)
    assert report['initialization']=='central-seed-approximate'
    assert latent_geometry(model)==(new*4,16)
    assert codec_contract(model)['target_identity']=='a'*64
    assert codec_source_identity(model)!=codec_source_identity(prior)
    assert not hasattr(model,'vae_latent_bridge')
    assert model.config.latent_channels==new*4
    assert all(dict(model.named_parameters())[key] is value for key,value in params.items() if not changed_parameter(key))
    # Independent per-phase composition avoids reproducing the converter einsums.
    a,b=prior.vae_latent_bridge.input.projection,prior.vae_latent_bridge.output.projection
    x=torch.randn(2,new,4);mapped=torch.stack([x[:, :, phase]@a.weight[:, :, 1,1].T+a.bias for phase in range(4)],-1)
    expected=prior.video_embedder(mapped.flatten(1))
    torch.testing.assert_close(model.video_embedder(x.flatten(1)),expected,atol=1e-6,rtol=1e-5)
    h=torch.randn(2,model.config.dim);old_head=prior.final_linear_video(h).reshape(2,width,4)
    expected=torch.stack([old_head[:,:,phase]@b.weight[:,:,1,1].T for phase in range(4)],-1).flatten(1)
    torch.testing.assert_close(model.final_linear_video(h),expected,atol=1e-6,rtol=1e-5)
    if summary:
        coords=torch.randn(2,2);x=torch.randn(2,new,4)
        for name in ('key','value','query'):
            old_layer=getattr(prior.moss_partition_global_adapter,name)
            raw=torch.stack([x[:,:,phase]@a.weight[:,:,1,1].T for phase in range(4)],-1)
            expected=old_layer(torch.cat((raw.flatten(1),coords),1))
            actual=getattr(model.moss_partition_global_adapter,name)(torch.cat((x.flatten(1),coords),1))
            torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
    states=torch.randn(1,new*4,4,6,requires_grad=True);text=torch.randn(1,5,16)
    model(states,torch.tensor([500.]),text).sample.square().mean().backward()
    assert states.grad is not None and torch.isfinite(states.grad).all()
    assert model.video_embedder.weight.grad.abs().sum()>0
    assert model.final_linear_video.weight.grad.abs().sum()>0


@pytest.mark.parametrize('change',['training','grad','refiner','topology','parent','uncalibrated','identity','exposure','grid','quantized','nonfinite'])
def test_refusals_preserve_source(change):
    model=source()
    if change=='training':model.train()
    elif change=='grad':model.video_embedder.weight.grad=torch.zeros_like(model.video_embedder.weight)
    elif change=='refiner':model.latent_detail_refiner=torch.nn.Identity()
    elif change=='topology':model._residual_unet_spec={'method':'residual'}
    elif change=='parent':model.parent_token_io=torch.nn.Identity()
    elif change=='uncalibrated':model.vae_latent_bridge.input._ready=False
    elif change=='identity':model.vae_latent_bridge.declaration.pop('target_identity')
    elif change=='exposure':model.vae_latent_bridge.declaration.update(noise_policy='exposure')
    elif change=='grid':model.vae_latent_bridge.declaration['grid_transport']={'invalid':True}
    elif change=='quantized':model.video_embedder=torch.nn.Identity()
    elif change=='nonfinite':
        with torch.no_grad():model.video_embedder.weight[0,0]=float('nan')
    before={name:value.clone() for name,value in model.state_dict().items()};params=dict(model.named_parameters());config=dict(model.config)
    with pytest.raises((ValueError,TypeError,KeyError)):convert(model)
    assert dict(model.config)==config
    assert all(dict(model.named_parameters())[key] is value for key,value in params.items())
    for name,value in model.state_dict().items():torch.testing.assert_close(value,before[name],equal_nan=True)


@pytest.mark.parametrize('key,value',[('ndim',4.),('ndim',True),('input_channels',3.),('channels',True),('scale',0),('target_identity','A'*64)])
def test_native_contract_rejects_invalid_geometry(key,value):
    model=source();convert(model);record=dict(native.declaration(model));record[key]=value
    with pytest.raises(ValueError):native.validate(record)


def test_geometry_is_checked_again_after_model_resize():
    model=source();convert(model)
    model.register_to_config(latent_channels=12)
    with pytest.raises(ValueError):native.metadata(model)
    with pytest.raises(ValueError):latent_geometry(model)


def test_metadata_cannot_hide_a_bridge():
    model=source();convert(model);metadata=native.metadata(model)
    metadata['component.vae.alignment']='{}'
    with pytest.raises(ValueError):native.read(metadata)


@pytest.mark.parametrize('scale,channels',[(2,1),(16,3)])
@pytest.mark.parametrize('bundle',[False,True])
@pytest.mark.parametrize('layout',['flat','residual','hybrid'])
def test_real_codec_native_save_generation_training_and_resume(tmp_path,monkeypatch,scale,channels,bundle,layout):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_images,decode_latents
    from moss_image_training_public_test import package
    from moss_image_vae_swap_test import target_codec,dataset
    base_model=package(tmp_path)
    quantized=layout=='flat' and bundle and scale==16
    if quantized:
        from core.models.moss_image.model import MOSSImageTransformer
        from core.models.moss_image.residual_unet import native_config
        from safetensors.torch import save_file
        config=dict(native_config(base_model),dim=256,ffn_dim=256,num_heads=4)
        base_model=MOSSImageTransformer(**config)
        root=tmp_path/'base'/'transformer'
        (root/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')),encoding='utf-8')
        save_file(base_model.state_dict(),str(root/'diffusion_pytorch_model.safetensors'))
    target=target_codec(tmp_path,scale,channels);data=dataset(tmp_path)
    base=dict(device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False)
    owner=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'source'),**base,
        train_config=dict(seed=17,bundle_vae=bundle,vae_swap_channel_policy='legacy',vae_swap_token_policy='target_native',vae_swap_source='file:'+str(target),
            vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    options=dict(num_epochs=3,total_steps=1,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    owner.train([data],**options)
    owner.transformer.zero_grad(set_to_none=True);owner.transformer.eval();convert(owner.transformer)
    if layout!='flat':
        from moss_image_training_public_test import topology
        from core.models.moss_image.residual_unet import restore_topology
        spec=topology(owner.transformer,preserve=False)
        if layout=='hybrid':
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,{'main':owner.transformer.config.dim})
        restore_topology(owner.transformer,spec)
    migrated=owner.adapter.write_checkpoint(0,0,tmp_path/'native.safetensors')
    loaded=load_components(migrated,torch_dtype=torch.float32)
    assert native.declaration(loaded['transformer'])['scale']==scale
    assert latent_geometry(loaded['transformer'])==(channels*4,scale*2)
    assert not hasattr(loaded['transformer'],'vae_latent_bridge')
    pixels=torch.randn(1,3,32,64);latents=encode_images(loaded['vae'],pixels,sample=False)
    assert latents.shape==(1,channels*4,32//(scale*2),64//(scale*2))
    assert decode_latents(loaded['vae'],latents).shape==pixels.shape
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(loaded,model_id='native-io',source_type='checkpoint',source=str(migrated))
    size=64 if layout!='flat' else 32
    request=params(width=64,height=size,cfg_scale=1.)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(64,size)
    assert request['moss_image_actual']['codec_layout']==dict(format='plain_native_v1',vae_channels=channels,
        backbone_channels=channels,packed_channels=channels*4,vae_scale_factor=scale,dit_pixel_stride=scale*2)
    from utils import image_utils
    from PIL import Image
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    name=image_utils.save_image_with_metadata(images[0],request,model_info=manager.current_model_info,output_filename='native.png')
    with Image.open(tmp_path/name) as saved:
        assert json.loads(saved.info['moss_image_actual'])['codec_layout']==request['moss_image_actual']['codec_layout']
    config=dict(seed=18,bundle_vae=bundle,vae_swap_io_lr_factor=3.,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    path=tmp_path/'native_run'
    trainer=FullParameterTrainer(model_path=str(migrated),output_dir=str(path),train_config=config,**base)
    options=dict(options,base_resolutions=[64] if layout!='flat' else [32])
    trainer.train([data],**options)
    groups=dict(zip(trainer._configured_group_names,trainer._configured_group_lrs))
    assert groups['moss_codec_io']==float(trainer.unet_lr)*3
    assert 'moss_codec_bridge' not in groups
    resumed=FullParameterTrainer(model_path=str(migrated),output_dir=str(path),train_config=config,resume_from_checkpoint='latest',**base)
    resumed.train([data],**dict(options,total_steps=2,resume_from_checkpoint='latest'))
    uninterrupted=FullParameterTrainer(model_path=str(migrated),output_dir=str(tmp_path/'uninterrupted'),train_config=config,**base)
    uninterrupted.train([data],**dict(options,total_steps=2))
    for name,value in uninterrupted.transformer.state_dict().items():
        assert torch.equal(value.cpu(),resumed.transformer.state_dict()[name].cpu()),name
    assert resumed._optimizer_update_step==2
    assert not hasattr(resumed.transformer,'vae_latent_bridge')
    restored=load_components(path/'native_run_step_000002.safetensors',torch_dtype=torch.float32)
    assert native.declaration(restored['transformer'])==native.declaration(resumed.transformer)
    for name,value in resumed.transformer.state_dict().items():
        assert torch.equal(value.cpu(),restored['transformer'].state_dict()[name].cpu()),name
    if layout=='flat':
        import hashlib
        from core.models.moss_image.native_io_conversion import export_checkpoint
        old=tmp_path/'source'/'source_step_000001.safetensors'
        before=hashlib.sha256(old.read_bytes()).hexdigest()
        offline,report=export_checkpoint(old,tmp_path/'offline_native')
        assert hashlib.sha256(old.read_bytes()).hexdigest()==before
        offline_parts=load_components(offline,torch_dtype=torch.float32)
        for name,value in loaded['transformer'].state_dict().items():
            assert torch.equal(value,offline_parts['transformer'].state_dict()[name]),name
        with pytest.raises(ValueError):export_checkpoint(old,tmp_path/'offline_native')
        if scale==2 and not bundle:
            from safetensors import safe_open
            from safetensors.torch import save_file
            with safe_open(str(migrated),framework='pt',device='cpu') as handle:
                saved=handle.metadata();state={key:handle.get_tensor(key) for key in handle.keys()}
            import shutil
            for key,value in [('target_identity','b'*64),('scale',4),('norm_pack',2)]:
                bad=dict(saved);record=json.loads(bad[native.META_KEY]);record[key]=value
                bad[native.META_KEY]=json.dumps(record)
                altered=tmp_path/(key+'.safetensors');save_file(state,str(altered),metadata=bad)
                shutil.copyfile(migrated.with_name(migrated.name+'.components.json'),altered.with_name(altered.name+'.components.json'))
                with pytest.raises(ValueError):load_components(altered,torch_dtype=torch.float32)
        if quantized:
            from core.training.moss_full_export import export_moss_full_checkpoint
            packed=export_moss_full_checkpoint(migrated,tmp_path)
            packed_parts=load_components(packed,torch_dtype=torch.float32)
            from core.adapters import count_quantized_linears
            assert count_quantized_linears(packed_parts['transformer'])>0
            assert native.declaration(packed_parts['transformer'])==native.declaration(loaded['transformer'])
            packed_legacy=export_moss_full_checkpoint(old,old.parent)
            from_packed,_=export_checkpoint(packed_legacy,tmp_path/'packed_source_native')
            packed_migrated=load_components(from_packed,torch_dtype=torch.float32)
            assert count_quantized_linears(packed_migrated['transformer'])>0
            assert native.declaration(packed_migrated['transformer'])==native.declaration(loaded['transformer'])
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('gaussian',[False,True])
def test_target_channel_grid_transition_rebinds_saved_identity(gaussian):
    from core.models.moss_image.target_channel_io import fuse,MossTargetChannelIO
    from core.rewiring.transition import _rebind_alignment
    model=source(3,5,gaussian);fuse(model,model.vae_latent_bridge)
    pair=model.vae_latent_bridge;before={name:p for name,p in pair.named_parameters()}
    changed=dict(pair.declaration,source_token_stride=16)
    _rebind_alignment(model,changed)
    restored=MossTargetChannelIO(changed,pair.hidden,pair.patch)
    restored.load_state_dict(pair.state_dict(),strict=True)
    assert restored.ready and pair.declaration==changed
    assert all(dict(pair.named_parameters())[name] is value for name,value in before.items())
    state={key:value.clone() for key,value in pair.state_dict().items()}
    with pytest.raises(ValueError):_rebind_alignment(model,dict(changed,new_scale=4))
    assert pair.declaration==changed
    assert all(torch.equal(state[name],value) for name,value in pair.state_dict().items())
