"""Calibrated codec crop geometry and REPA target-pixel continuation."""
import numpy as np
from PIL import Image
import pytest
import torch
from moss_image_crop_augmentation_test import dataset,CROP_CURRICULUM,PRIORITY


def calibrated_source(root,profile,scale,channels):
    from moss_image_training_public_test import package
    from moss_image_local_refiner_grid_test import topology
    from moss_image_vae_swap_test import target_codec
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    model=package(root);target=target_codec(root,scale,channels)
    spec=topology(model,profile)
    options=dict(vae_swap_source='file:'+str(target),bundle_vae=True,
        vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128,
        dit_rewiring_mode='configure' if spec else 'inherit',dit_rewiring_spec=spec)
    owner=make_owner(root,root/'prepared'/'run','full',extra=options)
    train(owner,dataset(root),total_steps=1,num_epochs=1,save_every_n_steps=1,
        base_resolutions=[128],latent_encoding_mode='onthefly_gpu',text_encoding_mode='onthefly_gpu')
    assert owner.transformer.vae_latent_bridge.ready
    path=owner.output_dir/'run_step_000001.safetensors';assert path.is_file()
    return path


def teacher_pixel_oracle(monkeypatch):
    from core.training.base_trainer import BaseTrainer
    native=BaseTrainer._get_repa_pixels_for_item;records=[]
    def observe(owner,item,region,*args,**kwargs):
        spec=item.get('_crop_spec')
        result=native(owner,item,region,*args,**kwargs)
        if spec is not None:
            x,y,w,h=spec.crop_box
            assert region==(x,y,x+w,y+h) and kwargs.get('bucketed_image') is not None
            with Image.open(item['image_path']) as image:
                pixels=image.convert('RGB').crop((x,y,x+w,y+h)).resize((spec.bucket_w,spec.bucket_h),Image.Resampling.LANCZOS)
                pixels=pixels.resize((owner.repa_size,owner.repa_size),Image.Resampling.BICUBIC)
            truth=torch.from_numpy(np.asarray(pixels,dtype=np.float32)/255).permute(2,0,1)[None]*2-1
            torch.testing.assert_close(result,truth,atol=0,rtol=0)
            records.append((owner,item['image_path'],spec.crop_box,(spec.bucket_w,spec.bucket_h),result.clone()))
        return result
    monkeypatch.setattr(BaseTrainer,'_get_repa_pixels_for_item',observe)
    return records


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('profile,scale,channels',[('native',2,1),('parent_hybrid',16,3)])
def test_codec_curriculum_crop_repa_and_pending_continuation(tmp_path,monkeypatch,method,profile,scale,channels):
    from moss_image_crop_augmentation_test import test_actual_crop_pixels_epoch_rollover_and_pending_continuation
    source=calibrated_source(tmp_path,profile,scale,channels);records=teacher_pixel_oracle(monkeypatch)
    test_actual_crop_pixels_epoch_rollover_and_pending_continuation(tmp_path,monkeypatch,method,profile,
        inherited_source=source,repa=True,curriculum=CROP_CURRICULUM,resume_step=2)
    baseline=records[0][0]
    original=[row for row in records if row[0] is baseline]
    replay=[row for row in records if row[0] is not baseline]
    assert len(original)==5 and len(replay)==4
    for a,b in zip(original[1:],replay):
        assert a[1:4]==b[1:4];torch.testing.assert_close(a[4],b[4],atol=0,rtol=0)
    assert_generation_codec_metadata(baseline,method,source,scale,channels)
    assert not torch.cuda.is_initialized()

DECODE=dict(crop_decode_loss_enable=True,crop_decode_loss_weight=.1,crop_decode_loss_metric='mse',
    crop_decode_loss_margin_cells=1,crop_decode_loss_out_cells=4,crop_decode_loss_snr_range='')

@pytest.mark.parametrize('method,profile,scale,channels,step,conditioning,priority',[
    ('relora','parent_hybrid',16,3,8,None,False),
    ('controlnet','parent_hybrid',16,3,8,'outpaint',False),
    ('full','native',2,1,8,None,False),
    ('lora','parent_hybrid',16,3,2,None,True),
])
def test_codec_crop_repa_decode_loss_mixed_objectives_and_pending_continuation(tmp_path,monkeypatch,method,profile,scale,channels,step,conditioning,priority):
    from moss_image_crop_augmentation_test import test_actual_crop_pixels_epoch_rollover_and_pending_continuation
    source=calibrated_source(tmp_path,profile,scale,channels);records=teacher_pixel_oracle(monkeypatch)
    test_actual_crop_pixels_epoch_rollover_and_pending_continuation(tmp_path,monkeypatch,method,profile,
        inherited_source=source,repa=True,curriculum=CROP_CURRICULUM,resume_step=step,conditioning=conditioning,
        priority=PRIORITY if priority else None,decode_options=DECODE)
    assert records and not torch.cuda.is_initialized()
    assert_generation_codec_metadata(records[0][0],method,source,scale,channels)


def assert_generation_codec_metadata(owner,method,source,scale,channels):
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    artifact=next(owner.output_dir.glob('*step_000018.safetensors' if owner.config.get('priority_training') else '*step_000010.safetensors'))
    base=artifact if method=='full' else source
    components=load_components(base,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(components,model_id='codec-crop',source_type='checkpoint',source=str(base))
    request=params(width=128,height=128,cfg_scale=1.)
    if method=='controlnet':
        control=dict(model_path=str(artifact),strength=1.,start_step=0,end_step=1000,is_lllite=True)
        image=Image.new('RGB',(128,128))
        if getattr(owner,'_is_outpaint_mode',False):
            from core.utils.crop_mask_condition import build_crop_mask_condition
            image,_=build_crop_mask_condition(np.array(image),(16,16,112,112),(128,128))
            control['required_conditioning_mode']='outpaint'
        request.update(controlnets=[control],controlnet_images=[dict(control,image=image)])
    elif method!='full':request['loras']=[dict(path=str(artifact),strength=1.)]
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(128,128)
    metadata=request['moss_image_actual']['codec']
    assert metadata['latent_channels']==channels and metadata['scale_factor']==scale
    assert manager.current_model_info['packed_latent_channels']==channels*4
    assert manager.current_model_info['latent_pixel_stride']==scale*2
    assert metadata['latent_hash']==owner.vae_identity.latent_hash
    assert not torch.cuda.is_initialized()

@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_inherited_codec_crop_repa_decode_curriculum_and_priority(tmp_path,monkeypatch,method):
    from moss_image_crop_augmentation_test import OPTIONS
    from moss_image_repa_test import OPTIONS as REPA
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    source=calibrated_source(tmp_path,'parent_hybrid',16,3)
    api_root=tmp_path/'api';api_root.mkdir()
    options=dict(OPTIONS,**CROP_CURRICULUM,**REPA,**DECODE,priority_training=PRIORITY,gradient_accumulation_steps=3)
    test_public_http_create_edit_and_yaml_preflight(api_root,monkeypatch,method,
        model_path_override=str(source),extra_training_options=options)

