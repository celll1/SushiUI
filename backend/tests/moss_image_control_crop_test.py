"""Independent Control crop pixels, detector order, cache identity and outpaint."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
from PIL import Image
import pytest
import torch
from core.training.crop_planner import CropSpec
from core.models.moss_image.control_crop import aligned_image
from core.models.moss_image import control_conditions as conditions


def fixture(root):
    y,x=np.mgrid[:96,:128]
    pixels=np.stack((x*2,y*2,(x+y)%256),-1).astype(np.uint8)
    path=root/'source.png';Image.fromarray(pixels).save(path)
    spec=CropSpec(False,(16,24,80,48),64,32,(96,128,24,16,32,64))
    item=dict(image_path=str(path),reference_images=[str(path)],_crop_spec=spec)
    expected=Image.fromarray(pixels).crop((16,24,96,72)).resize((64,32),Image.Resampling.LANCZOS)
    return item,expected


@pytest.mark.parametrize('paired_scale',[1,2])
def test_paired_conditions_use_original_canvas_coordinates(tmp_path,paired_scale):
    item,expected=fixture(tmp_path)
    if paired_scale!=1:
        with Image.open(item['image_path']) as image:
            image.resize((256,192),Image.Resampling.NEAREST).save(tmp_path/'paired.png')
        item['reference_images']=[str(tmp_path/'paired.png')]
        with Image.open(item['reference_images'][0]) as image:
            expected=image.resize((64,32),Image.Resampling.LANCZOS,box=(32,48,192,144))
    owner=SimpleNamespace(output_dir=tmp_path,run_seed=17,condition_preprocessors=[],condition_cache_mode='on_the_fly')
    actual=conditions.condition_tensor(owner,item,64,32,0)
    torch.testing.assert_close(actual,torch.from_numpy(np.array(expected,dtype=np.float32)/255).permute(2,0,1)[None],atol=0,rtol=0)


@pytest.mark.parametrize('mode',['on_the_fly','pre_generate'])
def test_detector_receives_cropped_pixels_and_cache_binds_box(tmp_path,monkeypatch,mode):
    item,expected=fixture(tmp_path);item['reference_images']=[];calls=[]
    class Detector:
        def to(self,device):assert device=='cpu'
        def __call__(self,image,**kwargs):calls.append(image.copy());return image
    monkeypatch.setattr(conditions,'_load_processor',lambda name:Detector())
    owner=SimpleNamespace(output_dir=tmp_path,run_seed=17,condition_preprocessors=['canny'],condition_cache_mode=mode)
    provider=conditions.provider(owner)
    first=provider.image(item,64,32,0);again=provider.image(item,64,32,0)
    np.testing.assert_array_equal(first,expected);np.testing.assert_array_equal(first,again)
    assert len(calls)==(1 if mode=='pre_generate' else 2)
    old=provider.recipe(item,64,32,0)
    item['_crop_spec']=replace(item['_crop_spec'],crop_box=(24,16,80,48))
    changed=provider.image(item,64,32,0)
    assert provider.recipe(item,64,32,0)!=old
    assert not np.array_equal(changed,first)
    if mode=='pre_generate':assert len(list(provider.cache.glob('*.png')))==2
    assert not torch.cuda.is_initialized()


def test_outpaint_known_pixels_and_loss_maps_follow_target_crop(tmp_path):
    from core.models.moss_image.control_outpaint import training_condition,build_condition
    item,expected=fixture(tmp_path)
    owner=SimpleNamespace(config={},run_seed=17,transformer=SimpleNamespace(config=SimpleNamespace(latent_channels=128)))
    actual,maps=training_condition(owner,item,64,32,3)
    oracle,oracle_maps=build_condition(owner,expected,64,32,3,item['image_path'])
    torch.testing.assert_close(actual,oracle,atol=0,rtol=0)
    torch.testing.assert_close(maps,oracle_maps,atol=0,rtol=0)
    assert maps.shape==(1,2,4,8)


def test_invalid_box_refuses_instead_of_padded_condition(tmp_path):
    item,_=fixture(tmp_path);item['_crop_spec']=replace(item['_crop_spec'],crop_box=(100,10,80,48))
    with Image.open(item['image_path']) as image:
        with pytest.raises(ValueError,match='original source'):aligned_image(image,item,64,32)
