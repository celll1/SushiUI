"""Clean loss reaches inherited adapters and Control with exact pending resume."""
from copy import deepcopy
import shutil
import pytest
import torch
from PIL import Image
from core.models.moss_image.loader import load_components
from core.models.moss_image.vae_alignment import latent_geometry,codec_contract
from moss_image_clean_io_features_test import artifact


@pytest.mark.parametrize('method,algorithm,dora',[('lora','lora',False),('relora','lora',False),('controlnet','lora',False),
    ('lora','loha',False),('lora','lokr',False),('lora','lora',True)])
def test_clean_adapters_control_pending_resume_reload_unload_and_generation(artifact,tmp_path,method,algorithm,dora):
    from moss_image_codec_partition_test import training_owner,dataset
    from moss_image_control_training_test import train
    from moss_image_native_io_training_test import compare_state
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.control import MossImageControl
    _,path=artifact;data=dataset(tmp_path/'data')
    cfg=dict(max_sequence_length=32,multi_noise_timesteps=2,gradient_accumulation_steps=4,dit_partition_training_enabled=True,dit_partition_fixed_count=2,
        dit_partition_global_adapter_enabled=False,adapter_algorithm=algorithm,weight_decompose=dora)
    total,checkpoint=(12,10) if method=='relora' else (8,2)
    args=dict(num_epochs=12,total_steps=total,save_every_n_steps=2,base_resolutions=[64],multi_noise_timesteps=2,gradient_accumulation_steps=4)
    baseline=training_owner(path,tmp_path/'baseline'/'run',method,extra=cfg)
    original_head=baseline.transformer.vae_latent_bridge.output_time.detach().clone()
    train(baseline,data,**args)
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'*step_{checkpoint:06d}*'):
        if file.is_dir():shutil.copytree(file,folder/file.name)
        else:shutil.copy2(file,folder/file.name)
    restored=training_owner(path,folder,method,resume='latest',extra=cfg)
    train(restored,data,'latest',**args)
    for name in ['transformer','text_encoder','vae']+(['controlnet'] if method=='controlnet' else []):
        compare_state(getattr(baseline,name).state_dict(),getattr(restored,name).state_dict())
    compare_state(baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    torch.testing.assert_close(baseline.transformer.vae_latent_bridge.output_time,original_head,rtol=0,atol=0)
    if method=='relora':assert baseline._moss_relora_history
    pattern=f'*lllite_step_{total:06d}.safetensors' if method=='controlnet' else f'*step_{total:06d}.safetensors'
    adapter_path=next(baseline.output_dir.glob(pattern))
    parts=load_components(path,torch_dtype=torch.float32);model=parts['transformer'].eval();original=deepcopy(model.state_dict())
    session=make_session(lambda value:value,lambda *args:None);port=component(model);control=None
    if method=='controlnet':control=MossImageControl.load(adapter_path,model.config,topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model)).eval()
    else:load_session(session,[dict(path=str(adapter_path),strength=1.)],model,port)
    channels,stride=latent_geometry(model);generator=torch.Generator().manual_seed(111)
    states=torch.randn(1,channels,64//stride,64//stride,generator=generator);pixels=torch.rand(1,3,64,64,generator=generator)
    with torch.no_grad():
        text,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        expected=baseline.transformer.eval()(states,torch.tensor([400.]),text,mask,**(dict(control=baseline.controlnet,control_images=pixels) if method=='controlnet' else {})).sample
        actual=model(states,torch.tensor([400.]),text,mask,**(dict(control=control,control_images=pixels) if method=='controlnet' else {})).sample
    torch.testing.assert_close(actual,expected,atol=4e-4,rtol=1e-3)
    session.unload([port]);compare_state(original,model.state_dict())
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(load_components(path,torch_dtype=torch.float32),model_id='clean-adapter',source_type='checkpoint',source=str(path))
    request=params(width=64,height=64,cfg_scale=1.)
    if method=='controlnet':
        selection=dict(model_path=str(adapter_path),strength=1.,start_step=0,end_step=1000,is_lllite=True)
        request.update(controlnets=[selection],controlnet_images=[dict(selection,image=Image.new('RGB',(64,64)))])
    else:request['loras']=[dict(path=str(adapter_path),strength=1.)]
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(64,64) and request['moss_image_actual']['provenance']['clean_codec_io']['output_prediction']=='sample_v1'


def test_clean_convrot_export_preserves_time_head_and_generation(tmp_path):
    from moss_image_native_io_target_checkpoint_test import target_checkpoint
    from moss_image_native_io_pixel_residency_test import plan
    from core.models.moss_image.native_io_conversion import export_checkpoint
    from core.training.moss_full_export import export_moss_full_checkpoint
    from core.adapters import count_quantized_linears
    source,_=target_checkpoint(tmp_path,2,'target_native','flat',False,True,updates=1,wide=True)
    manifest,_=plan(tmp_path)
    clean,_=export_checkpoint(source,tmp_path/'clean',output_prediction='sample',calibration_manifest=manifest,ridge=.01)
    original=load_components(clean,torch_dtype=torch.float32)['transformer'].vae_latent_bridge.output_time.detach().clone()
    packed=export_moss_full_checkpoint(clean,clean.parent)
    parts=load_components(packed,torch_dtype=torch.float32)
    assert count_quantized_linears(parts['transformer'])>0
    torch.testing.assert_close(parts['transformer'].vae_latent_bridge.output_time,original,rtol=0,atol=0)
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='clean-packed',source_type='checkpoint',source=str(packed))
    images,_,_=manager.generate_txt2img(params(width=32,height=32,cfg_scale=1.))
    assert images[0].size==(32,32)
