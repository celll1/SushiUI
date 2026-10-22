"""Independent dynamic-pixel geometry, condition cache and runtime boundaries."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
import torch
from core.models.moss_image import dynamic_crop as dynamic
from core.models.moss_image.control_crop import aligned_image


def record(upscale=False):
    return dict(policy=dynamic.FORMAT,source_size=[40,24] if upscale else [160,96],
        resized_size=[106,64] if upscale else [160,96],box=[17,0 if upscale else 13,64,64])


@pytest.mark.parametrize('upscale',[False,True])
@pytest.mark.parametrize('map_size',[(40,24),(160,96),(70,70)])
def test_paired_map_uses_actual_resized_canvas(upscale,map_size):
    value=record(upscale);y,x=np.mgrid[:map_size[1],:map_size[0]]
    image=Image.fromarray(np.stack((x%256,y%256,(x+y)%256),-1).astype(np.uint8))
    expected=image.resize(tuple(value['resized_size']),Image.Resampling.LANCZOS)
    left,top,w,h=value['box'];expected=expected.crop((left,top,left+w,top+h))
    actual=aligned_image(image,dict(_moss_regular_geometry=value),64,64)
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize('damage',['missing','bool','negative','outside','canvas','policy','target'])
def test_malformed_geometry_refuses(damage):
    value=record()
    if damage=='missing':value.pop('source_size')
    elif damage=='bool':value['box'][0]=True
    elif damage=='negative':value['box'][0]=-1
    elif damage=='outside':value['box'][0]=159
    elif damage=='canvas':value['resized_size']=[200,100]
    elif damage=='policy':value['policy']='old'
    else:value['box'][2]=32
    with pytest.raises(ValueError):aligned_image(Image.new('RGB',(160,96)),dict(_moss_regular_geometry=value),64,64)


def owner():
    return SimpleNamespace(is_moss_image=True,use_condition_images=True,config=dict(bucket_strategy='random_crop'),
        _get_original_size_for_item=lambda item:(160,96))


@pytest.mark.parametrize('damage',['missing_proof','missing_buffer','missing_key','extra_key','mode'])
def test_saved_buffer_requires_matching_geometry(damage):
    trainer=owner();values={'source':record()};buffer={'source':(torch.zeros(1,128,4,4),'caption')}
    proof=dict(format=dynamic.FORMAT,buffer=values)
    if damage=='missing_proof':proof=None
    elif damage=='missing_buffer':proof.pop('buffer')
    elif damage=='missing_key':proof['buffer']={}
    elif damage=='extra_key':proof['buffer']['extra']=record()
    else:proof['buffer']=None
    with pytest.raises(ValueError):
        dynamic.queue(trainer,proof);dynamic.restore(trainer,buffer)


def test_buffer_geometry_is_owned_and_survives_restore():
    trainer=owner();item=dict(image_path='moved/source',_sample_identity='source')
    buffer={'source':(torch.zeros(1,128,4,4),'caption')}
    trainer._moss_last_pixel_fit=record();dynamic.remember(trainer,item)
    trainer._runtime_latent_swap_buffer=buffer;proof=dynamic.snapshot(trainer)
    trainer._moss_last_pixel_fit['box'][0]=3
    dynamic.select(trainer,item,64,64,buffer)
    assert item['_moss_regular_geometry']['box'][0]==17
    restored=owner();dynamic.queue(restored,proof);dynamic.restore(restored,buffer)
    dynamic.select(restored,item,64,64,buffer)
    assert item['_moss_regular_geometry']==record()
    proof['buffer']['source']['box'][0]=5
    assert restored._moss_latent_pixel_fits['source']['box'][0]==17
    with pytest.raises(ValueError):dynamic.select(restored,item,128,64,buffer)


@pytest.mark.parametrize('mode',['on_the_fly','pre_generate'])
def test_generated_cache_follows_each_draw(tmp_path,monkeypatch,mode):
    from core.models.moss_image import control_conditions as conditions
    from moss_image_control_crop_test import fixture
    item,_=fixture(tmp_path);item.pop('_crop_spec');item['reference_images']=[]
    item['_moss_regular_geometry']=dict(policy=dynamic.FORMAT,source_size=[128,96],resized_size=[128,96],box=[17,13,64,64])
    calls=[]
    class Processor:
        def to(self,device):assert device=='cpu'
        def __call__(self,image,**kwargs):calls.append(image.copy());return image
    monkeypatch.setattr(conditions,'_load_processor',lambda name:Processor())
    trainer=owner();trainer.output_dir=tmp_path;trainer.run_seed=17
    trainer.condition_preprocessors=['canny'];trainer.condition_cache_mode=mode
    provider=conditions.provider(trainer)
    first=provider.image(item,64,64,0);again=provider.image(item,64,64,0)
    with Image.open(item['image_path']) as source:expected=source.crop((17,13,81,77))
    np.testing.assert_array_equal(first,expected);np.testing.assert_array_equal(again,expected)
    item['_moss_regular_geometry']['box'][0]=25
    changed=provider.image(item,64,64,0)
    assert not np.array_equal(changed,first)
    assert len(calls)==(2 if mode=='pre_generate' else 3)
    if mode=='pre_generate':assert len(list(provider.cache.glob('*.png')))==2
    conditions.prepare_epoch(trainer,[[(item,None)]],0)
    assert len(calls)==(2 if mode=='pre_generate' else 3)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('size',[(40,24),(160,96)])
def test_encoder_records_exact_draw_without_changing_rng(size):
    import random
    from core.training.base_trainer import BaseTrainer
    y,x=np.mgrid[:size[1],:size[0]]
    image=Image.fromarray(np.stack((x%256,y%256,(x+y)%256),-1).astype(np.uint8))
    trainer=SimpleNamespace(is_moss_image=True,is_minit2i=True,is_sensenova=False,
        arch=SimpleNamespace(vae_encode=lambda owner,tensor,**kwargs:tensor))
    state=random.getstate()
    try:
        random.seed(19);rng=random.Random(19);canvas=image
        if size[0]<64 or size[1]<64:
            scale=max(64/size[0],64/size[1]);canvas=image.resize((int(size[0]*scale),int(size[1]*scale)),Image.Resampling.LANCZOS)
        left=rng.randint(0,canvas.width-64) if canvas.width>64 else 0
        top=rng.randint(0,canvas.height-64) if canvas.height>64 else 0
        expected=canvas.crop((left,top,left+64,top+64))
        tensor=BaseTrainer.encode_image(trainer,image,target_width=64,target_height=64,bucket_strategy='random_crop')
        pixels=torch.from_numpy(np.asarray(expected,dtype=np.float32)/255*2-1).permute(2,0,1)[None]
        torch.testing.assert_close(tensor,pixels,atol=0,rtol=0)
        assert trainer._moss_last_pixel_fit==dict(policy=dynamic.FORMAT,source_size=list(size),resized_size=list(canvas.size),box=[left,top,64,64])
        assert random.getstate()==rng.getstate()
    finally:random.setstate(state)
