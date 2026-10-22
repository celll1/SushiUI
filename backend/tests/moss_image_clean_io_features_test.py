"""Clean models retain normal samplers, dtype, refiner and adapter operation paths."""
from types import SimpleNamespace
import pytest
import torch
from moss_image_clean_io_test import clean_model
from moss_image_native_io_calibration_test import cases
from moss_image_clean_io_checkpoint_test import converted
from core.models.moss_image.loader import load_components
from core.models.moss_image.sampling import SAMPLERS


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_clean_runtime_dtypes_are_finite_and_restore_time_coefficients(dtype):
    model,_=clean_model(True);model.to(dtype=dtype)
    item=cases(model,103,1)[0];state=item['state'];times=item['timestep'];text=item['text'].to(dtype)
    clean=model(state,times,text,item['mask'],return_clean_prediction=True).sample
    velocity=model(state,times,text,item['mask']).sample
    assert torch.isfinite(clean).all() and torch.isfinite(velocity).all()
    torch.testing.assert_close(velocity,(state-clean)/(times[:,None,None,None]/1000),rtol=2e-3,atol=2e-3)
    pair=type(model.vae_latent_bridge)(model.vae_latent_bridge.declaration,model.config.dim).to(dtype=dtype)
    pair.load_state_dict(model.vae_latent_bridge.state_dict(),strict=True)
    assert pair.ready and pair.output_time.dtype==dtype
    torch.testing.assert_close(pair.output_time,model.vae_latent_bridge.output_time,rtol=0,atol=0)


@pytest.fixture(scope='module')
def artifact(tmp_path_factory):
    root=tmp_path_factory.mktemp('moss-clean-features');_,path,_=converted(root)
    return root,path


@pytest.mark.parametrize('sampler',SAMPLERS)
def test_clean_package_uses_shared_native_flow_samplers(artifact,sampler):
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    _,path=artifact;parts=load_components(path,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='clean',source_type='checkpoint',source=str(path))
    request=params(width=32,height=32,cfg_scale=2.,sampler=sampler,steps=4)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(32,32)
    assert request['moss_image_actual']['provenance']['clean_codec_io']['output_prediction']=='sample_v1'


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_fresh_clean_refiner_uses_x0_port_and_roundtrips(artifact,tmp_path,mode):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_vae_swap_test import dataset
    _,path=artifact
    def owner_for(source,folder,train_mode,request):
        return FullParameterTrainer(model_path=str(source),output_dir=str(folder),device='cpu',weight_dtype='fp32',training_dtype='fp32',
            vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=109,bundle_vae=True,latent_refiner=request,latent_refiner_width=6,
            latent_refiner_training_mode=train_mode,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    if mode=='base_only':
        warm=owner_for(path,tmp_path/'warm','joint','attach')
        warm.train([dataset(tmp_path)],num_epochs=2,total_steps=1,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
        path=warm.output_dir/'warm_step_000001.safetensors'
    owner=owner_for(path,tmp_path/'run',mode,'inherit' if mode=='base_only' else 'attach')
    assert owner.transformer.latent_detail_refiner.spec.prediction.kind=='x0'
    owner.train([dataset(tmp_path)],num_epochs=2,total_steps=1,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    parts=load_components(owner.output_dir/'run_step_000001.safetensors',torch_dtype=torch.float32)
    assert parts['transformer'].latent_detail_refiner.spec.prediction.kind=='x0'
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='clean-refiner',source_type='checkpoint',source=str(owner.output_dir/'run_step_000001.safetensors'))
    images,_,_=manager.generate_txt2img(params(width=32,height=32,cfg_scale=1.))
    assert images[0].size==(32,32)


def test_clean_time_head_uses_native_io_learning_rate_factor(artifact,tmp_path):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.vae_alignment import optimizer_groups
    _,path=artifact
    owner=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'lr'),device='cpu',weight_dtype='fp32',training_dtype='fp32',
        vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=113,bundle_vae=True,vae_swap_io_lr_factor=2.,vae_swap_bridge_lr_factor=3.,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    groups=optimizer_groups(owner,list(owner.transformer.parameters()),.01)
    expected={id(owner.transformer.final_linear_video.weight),id(owner.transformer.vae_latent_bridge.output_time)}
    owners={group['name']:group for group in groups}
    assert expected<={id(p) for p in owners['moss_codec_io']['params']}
    assert owners['moss_codec_io']['lr']==pytest.approx(.02) and owners['moss_codec_bridge']['lr']==pytest.approx(.03)


def test_control_artifact_rejects_a_velocity_head_with_the_same_codec(artifact,tmp_path):
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.vae_alignment import codec_contract
    _,path=artifact;model=load_components(path,torch_dtype=torch.float32)['transformer']
    contract=codec_contract(model);assert contract['output_prediction']=='sample_v1'
    control=MossImageControl(model.config,rank=2,conditioning_channels=4,codec_geometry=contract)
    destination=tmp_path/'control.safetensors';control.save(destination)
    velocity={k:v for k,v in contract.items() if k!='output_prediction'}
    with pytest.raises(ValueError,match='codec identity mismatch'):MossImageControl.load(destination,model.config,codec_geometry=velocity)
    assert MossImageControl.load(destination,model.config,codec_geometry=contract).codec_geometry==contract
