"""Actual target-channel Full checkpoints migrate with codecs and learned summaries."""
import json
import pytest
import torch
from core.models.moss_image.loader import load_components
from core.models.moss_image.native_io_conversion import export_checkpoint,changed_parameter


def target_checkpoint(root,scale,policy='preserve_nd',layout='flat',summary=False,bundle=True,algorithm='adamw',updates=2,mnt=1,gas=1,wide=False):
    from moss_image_training_public_test import package,topology
    from moss_image_vae_swap_test import target_codec
    from moss_image_codec_partition_test import dataset
    from core.training.full_parameter_trainer import FullParameterTrainer
    root.mkdir(parents=True,exist_ok=True);model=package(root)
    if wide:
        from core.models.moss_image.model import MOSSImageTransformer
        from core.models.moss_image.residual_unet import native_config
        from safetensors.torch import save_file
        model=MOSSImageTransformer(**dict(native_config(model),dim=256,ffn_dim=256,num_heads=4))
        directory=root/'base'/'transformer'
        (directory/'config.json').write_text(json.dumps(dict(native_config(model),_class_name='MOSSImageTransformer')),encoding='utf-8')
        save_file(model.state_dict(),str(directory/'diffusion_pytorch_model.safetensors'))
    if summary:
        from core.models.moss_image.partition_global import NAME,MossPartitionGlobalAdapter,metadata_for
        from safetensors.torch import save_file
        model.add_module(NAME,MossPartitionGlobalAdapter(model.config.latent_channels,model.config.dim,4,3))
        save_file(model.state_dict(),str(root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),metadata=metadata_for(model))
    codec=target_codec(root,scale,1 if scale==2 else 3)
    cfg=dict(seed=71,bundle_vae=bundle,optimizer=algorithm,vae_swap_channel_policy='auto' if layout=='flat' else 'target',
        vae_swap_token_policy=policy,vae_swap_source='file:'+str(codec),vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    if layout!='flat':
        from core.rewiring.hybrid_spec import default_hybrid_spec
        cfg.update(dit_rewiring_mode='configure',dit_rewiring_spec=default_hybrid_spec(topology(model,preserve=False),{'main':model.config.dim}))
    if layout=='hybrid_refiner':cfg.update(latent_refiner='attach',latent_refiner_width=6)
    if summary:cfg.update(dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        dit_partition_global_adapter_enabled=True,dit_partition_global_rank=4,dit_partition_global_tokens=3)
    owner=FullParameterTrainer(model_path=str(root/'base'),output_dir=str(root/'run'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=cfg)
    owner.train([dataset(root)],num_epochs=8,total_steps=updates,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[128 if summary or layout!='flat' and scale==16 else 64],
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',optimizer_type=algorithm,
        multi_noise_timesteps=mnt,gradient_accumulation_steps=gas)
    assert owner.transformer.vae_latent_bridge.declaration['channel_io']=='target_channels_v1'
    if summary:assert owner.transformer.moss_partition_global_adapter.channel_io=='target_channels_v1'
    return owner.output_dir/f'run_step_{updates:06d}.safetensors',owner


@pytest.mark.parametrize('scale',[2,16])
@pytest.mark.parametrize('policy',['target_native','preserve_nd'])
@pytest.mark.parametrize('layout,summary,bundle',[('flat',False,False),('hybrid_refiner',False,True),('hybrid_refiner',True,True)])
@pytest.mark.parametrize('calibrated',[False,True])
def test_target_checkpoint_codec_structure_summary_reload_generation(tmp_path,scale,policy,layout,summary,bundle,calibrated):
    from moss_image_native_io_hidden_grid_test import manifest
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from core.models.moss_image.vae_alignment import latent_geometry
    saved,_=target_checkpoint(tmp_path,scale,policy,layout,summary,bundle)
    teacher=load_components(saved,torch_dtype=torch.float32)['transformer']
    before={k:v.clone() for k,v in teacher.state_dict().items() if not changed_parameter(k)}
    kwargs={}
    if calibrated:
        plan=manifest(tmp_path);data=json.loads(plan.read_text(encoding='utf-8'));data.update(width=128,height=128)
        plan.write_text(json.dumps(data),encoding='utf-8');kwargs=dict(calibration_manifest=plan,ridge=.01)
    output,report=export_checkpoint(saved,tmp_path/'plain',**kwargs)
    original=tmp_path/'shared'/'vae';parked=tmp_path/'parked_native_vae'
    assert original.resolve().is_relative_to(tmp_path.resolve()) and parked.resolve().is_relative_to(tmp_path.resolve())
    original.rename(parked)
    parts=load_components(output,torch_dtype=torch.float32);model=parts['transformer']
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    assert latent_geometry(model)==((1 if scale==2 else 3)*4,scale*2)
    assert report['source_channel_io']=='target_channels_v1' and not hasattr(model,'vae_latent_bridge')
    assert getattr(model,'_residual_unet_spec',None)==getattr(teacher,'_residual_unet_spec',None)
    if policy=='preserve_nd':
        assert report['structure']['parent_io']['format']=='moss-native-parent-retain-v1'
        for k,v in teacher.parent_token_io.state_dict().items():assert torch.equal(v,model.parent_token_io.state_dict()[k])
    if summary:
        adapter=model.moss_partition_global_adapter
        assert adapter.projection_bias and adapter.channel_io is None and not hasattr(adapter,'input_noise')
        assert torch.equal(adapter.out.weight,teacher.moss_partition_global_adapter.out.weight)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='target-plain',source_type='checkpoint',source=str(output))
    request=params(width=64,height=64,cfg_scale=3.)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(64,64) and request['moss_image_actual']['provenance']['native_codec_io']['source_channel_io']=='target_channels_v1'
    assert not torch.cuda.is_initialized()
