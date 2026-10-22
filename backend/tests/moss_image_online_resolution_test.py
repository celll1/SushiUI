"""Ordinary pixel geometry and durable online concept continuation."""
import numpy as np
from PIL import Image
import pytest
import torch
from moss_image_online_concept_test import test_actual_online_concept_pending_resume as run_combined


def fit_pixels(image,width,height,strategy):
    image=image.convert('RGB')
    if strategy=='random_crop':
        import random
        rng=random.Random();rng.setstate(random.getstate())
        if image.width<width or image.height<height:
            scale=max(width/image.width,height/image.height)
            image=image.resize((int(image.width*scale),int(image.height*scale)),Image.Resampling.LANCZOS)
        left=rng.randint(0,image.width-width) if image.width>width else 0
        top=rng.randint(0,image.height-height) if image.height>height else 0
        return image.crop((left,top,left+width,top+height))
    if strategy=='crop':
        scale=max(width/image.width,height/image.height)
        nw,nh=int(image.width*scale),int(image.height*scale)
        image=image.resize((nw,nh),Image.Resampling.LANCZOS)
        left,top=(nw-width)//2,(nh-height)//2
        return image.crop((left,top,left+width,top+height))
    return image.resize((width,height),Image.Resampling.LANCZOS)


def trace_regular_encoding(monkeypatch):
    from core.training.base_trainer import BaseTrainer
    from core.training.ops import moss_image_ops as ops
    from core.models.moss_image import control_outpaint
    from core.models.moss_image import dynamic_crop,control_conditions
    encode=BaseTrainer.encode_image;records=[];condition=control_outpaint.training_condition
    pixels_by_latent={};select=dynamic_crop.select;provider_image=control_conditions.ConditionProvider.image
    def key(tensor):return (tuple(tensor.shape),tensor.detach().cpu().float().numpy().tobytes())
    def selected(owner,item,width,height,buffer):
        select(owner,item,width,height,buffer)
        if not dynamic_crop.active(owner):return
        from core.training.sample_occurrence import source_identity
        latent=buffer[source_identity(item)][0] if buffer is not None and source_identity(item) in buffer else owner._test_last_latent
        owner._test_expected_crop=pixels_by_latent[key(latent)].copy()
        from core.models.moss_image.control_crop import aligned_image
        with Image.open(item['image_path']) as image:
            np.testing.assert_array_equal(np.asarray(aligned_image(image,item,width,height)),np.asarray(owner._test_expected_crop))
    monkeypatch.setattr(dynamic_crop,'select',selected)
    def generated(provider,item,width,height,epoch):
        result=provider_image(provider,item,width,height,epoch)
        if dynamic_crop.active(provider.trainer) and result is not None:
            np.testing.assert_array_equal(np.asarray(result),np.asarray(provider.trainer._test_expected_crop))
        return result
    monkeypatch.setattr(control_conditions.ConditionProvider,'image',generated)
    def aligned_condition(owner,item,width,height,epoch):
        result=condition(owner,item,width,height,epoch)
        with Image.open(item['image_path']) as image:
            pixels=(owner._test_expected_crop if dynamic_crop.active(owner) else fit_pixels(image,width,height,owner.config.get('bucket_strategy','resize')))
        expected=control_outpaint.build_condition(owner,pixels,width,height,epoch,item.get('_moss_online_identity',str(item['image_path'])))
        for actual,truth in zip(result,expected):torch.testing.assert_close(actual,truth,atol=0,rtol=0)
        return result
    monkeypatch.setattr(control_outpaint,'training_condition',aligned_condition)
    def observe(owner,image,*args,**kwargs):
        assert kwargs.get('crop_box') is None
        width,height=kwargs['target_width'],kwargs['target_height']
        pixels=fit_pixels(image,width,height,kwargs.get('bucket_strategy','crop'))
        expected=torch.from_numpy(np.asarray(pixels,dtype=np.float32)/255*2-1).permute(2,0,1)
        native=ops.vae_encode
        def check(trainer,tensor,**options):
            if trainer is owner:
                actual=tensor[0] if tensor.ndim==4 else tensor
                torch.testing.assert_close(actual,expected,atol=1e-7,rtol=0)
            return native(trainer,tensor,**options)
        with monkeypatch.context() as local:
            local.setattr(ops,'vae_encode',check);result=encode(owner,image,*args,**kwargs)
        owner._test_last_latent=result
        pixels_by_latent[key(result)]=pixels.copy()
        records.append((owner,None,tuple(result.shape),result.detach().clone(),str(getattr(image,'filename',''))))
        return result
    monkeypatch.setattr(BaseTrainer,'encode_image',observe)
    return records


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('mode',['max','random','none'])
@pytest.mark.parametrize('curriculum',[False,True])
def test_actual_regular_online_concepts_and_moved_pending_resume(tmp_path,monkeypatch,method,mode,curriculum):
    run_combined(tmp_path,monkeypatch,method,curriculum,regular_mode=mode)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('text_mode',['onthefly_gpu','swap_onthefly','cpu_prefetch','pre_encoded_cache'])
def test_owned_latent_windows_and_text_modes_after_move(tmp_path,monkeypatch,method,text_mode):
    run_combined(tmp_path,monkeypatch,method,True,regular_mode='random',latent_mode='swap_onthefly',
        text_mode=text_mode,plain=text_mode=='pre_encoded_cache',checkpoint='window')


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_epoch_totals_and_late_regular_resume(tmp_path,monkeypatch,method):
    run_combined(tmp_path,monkeypatch,method,True,regular_mode='none',epoch_based=True,checkpoint='late')


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_drawn_seed_and_uniform_regular_exposures(tmp_path,monkeypatch,method):
    run_combined(tmp_path,monkeypatch,method,True,regular_mode='random',randomized=True,seed=-1)


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_regular_online_concept_create_edit_yaml(tmp_path,monkeypatch,method):
    from api.param_defaults import TRAINING_DEFAULTS as D
    from moss_image_concept_training_test import concept
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight as public
    options=dict(concept_batch_order=dict(D['concept_batch_order'],**concept(True)),danbooru_aug_enable=True,
        danbooru_aug_queries='cat',danbooru_aug_injection_interval=2,crop_augment_enable=False,
        enable_bucketing=False,latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu',
        res_curriculum_enable=True,res_curriculum_warmup_steps=9,res_curriculum_warmup_scale=.5)
    if method=='controlnet':options['conditioning_mode']='outpaint'
    public(tmp_path,monkeypatch,method,extra_training_options=options)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_center_crop_target_and_control_pixels(tmp_path,monkeypatch,method):
    run_combined(tmp_path,monkeypatch,method,True,regular_mode='random',pixel_strategy='crop')


def test_generated_center_crop_online_conditions(tmp_path,monkeypatch):
    run_combined(tmp_path,monkeypatch,'controlnet',True,regular_mode='random',pixel_strategy='crop',control_preprocess=True)


def test_regular_real_collector_thread(tmp_path,monkeypatch):
    run_combined(tmp_path,monkeypatch,'lora',True,regular_mode='none',real_worker=True)
