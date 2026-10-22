"""Teacher pixels must follow actual MOSS Control latent encoding."""
import numpy as np
from PIL import Image
import pytest
import torch
from moss_image_ordinary_control_fit_test import test_actual_ordinary_crop_and_priority_pending_resume as run_control


def teacher_oracle(monkeypatch):
    from core.training.base_trainer import BaseTrainer
    from core.models.moss_image.dynamic_crop import active
    from moss_image_online_resolution_test import fit_pixels
    from core.models.moss_image import control_crop
    view=control_crop.repa_view
    def capture_size(owner,item,width,height,captured=None):
        owner._test_repa_target_size=(width,height)
        return view(owner,item,width,height,captured)
    monkeypatch.setattr(control_crop,'repa_view',capture_size)
    native=BaseTrainer._get_repa_pixels_for_item;records=[]
    def observed(owner,item,region,*args,**kwargs):
        assert region is not None and kwargs.get('bucketed_image') is not None
        result=native(owner,item,region,*args,**kwargs)
        if active(owner):pixels=owner._test_expected_crop.copy()
        else:
            with Image.open(item['image_path']) as source:
                pixels=fit_pixels(source,*owner._test_repa_target_size,owner.config['bucket_strategy'])
        pixels=pixels.resize((owner.repa_size,owner.repa_size),Image.Resampling.BICUBIC)
        expected=torch.from_numpy(np.asarray(pixels,dtype=np.float32)/255).permute(2,0,1)[None]*2-1
        torch.testing.assert_close(result,expected,atol=0,rtol=0)
        records.append((owner,item['image_path'],region,owner._test_repa_target_size,result.detach().clone()));return result
    monkeypatch.setattr(BaseTrainer,'_get_repa_pixels_for_item',observed)
    return records


@pytest.mark.parametrize('strategy,mode',[('random_crop','onthefly_gpu'),('random_crop','swap_onthefly'),('resize','pre_encoded_cache'),('crop','pre_encoded_cache')])
@pytest.mark.parametrize('conditioning',['paired','generated','outpaint'])
def test_actual_control_repa_pixels_and_pending_resume(tmp_path,monkeypatch,strategy,mode,conditioning):
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:tmp_path/'cache')
    run_control(tmp_path,monkeypatch,strategy,mode,conditioning,True,repa=True)


def test_legacy_control_teacher_transport_refuses_before_update(tmp_path,monkeypatch):
    run_control(tmp_path,monkeypatch,'random_crop','swap_onthefly','outpaint',True,repa=True,damage='repa_transport')


def test_public_recorded_random_repa_worker(tmp_path,monkeypatch):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch as worker
    from moss_image_repa_test import OPTIONS,stub_teacher
    stub_teacher(monkeypatch)
    worker(tmp_path,monkeypatch,'controlnet',True,'priority',pixel_strategy='random_crop',
        latent_mode='swap_onthefly',extra_options=OPTIONS)


@pytest.mark.parametrize('changes,mode,strategy,expected',[
    ({},'swap_onthefly','random_crop',True),
    ({'is_moss_image':False},'swap_onthefly','random_crop',False),
    ({'use_condition_images':False},'swap_onthefly','random_crop',False),
    ({'config':dict(bucket_strategy='random_crop',crop_augment_enable=True)},'swap_onthefly','random_crop',False),
    ({},'onthefly_gpu','random_crop',False),({},'pre_encoded_cache','random_crop',False),
    ({},'swap_onthefly','resize',False)])
def test_recorded_exception_is_scoped(changes,mode,strategy,expected):
    from types import SimpleNamespace
    from core.models.moss_image.control_crop import recorded_repa
    owner=SimpleNamespace(**dict(dict(is_moss_image=True,use_condition_images=True,config=dict(bucket_strategy='random_crop')),**changes))
    assert recorded_repa(owner,mode,strategy)==expected


@pytest.mark.parametrize('captured',[False,True])
def test_upscaled_window_keeps_exact_pixels_and_original_region(tmp_path,captured):
    from types import SimpleNamespace
    from core.models.moss_image.control_crop import repa_view
    from core.models.moss_image.dynamic_crop import FORMAT
    y,x=np.mgrid[:24,:40];source=Image.fromarray(np.stack((x*6,y*10,(x+y)*4),-1).astype(np.uint8))
    path=tmp_path/'source.png';source.save(path)
    expected=source.resize((106,64),Image.Resampling.LANCZOS).crop((17,0,81,64))
    owner=SimpleNamespace(is_moss_image=True,use_condition_images=True,config=dict(bucket_strategy='random_crop'))
    item=dict(image_path=str(path),_moss_regular_geometry=dict(policy=FORMAT,source_size=[40,24],resized_size=[106,64],box=[17,0,64,64]))
    actual=repa_view(owner,item,64,64,expected if captured else None)
    np.testing.assert_array_equal(actual,expected)
    assert owner._last_source_region==(6,0,31,24)
    if captured:assert actual is expected


@pytest.mark.parametrize('damage',['missing','target','captured'])
def test_invalid_teacher_geometry_refuses(damage):
    from types import SimpleNamespace
    from core.models.moss_image.control_crop import repa_view
    from core.models.moss_image.dynamic_crop import FORMAT
    owner=SimpleNamespace(is_moss_image=True,use_condition_images=True,config=dict(bucket_strategy='random_crop'))
    item=dict(image_path='missing',_moss_regular_geometry=dict(policy=FORMAT,source_size=[160,96],resized_size=[160,96],box=[17,13,64,64]))
    if damage=='missing':item.pop('_moss_regular_geometry')
    elif damage=='target':item['_moss_regular_geometry']['box'][2]=32
    pixels=Image.new('RGB',(32,64) if damage=='captured' else (64,64))
    with pytest.raises(ValueError):repa_view(owner,item,64,64,pixels)
