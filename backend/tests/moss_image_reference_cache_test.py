"""Frozen reference caches execute the native Qwen path and bind every input."""
from copy import deepcopy
from pathlib import Path
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file,save_file
import moss_image_reference_training_test as live
from core.models.moss_image import reference_training as refs,reference_cache as cache


def fixture(root):
    live.equipped(root);data=live.dataset(root)
    trainer=live.owner(root,root/'run',text_encoding_mode='pre_encoded_cache')
    refs.configure(trainer,[data],True)
    return trainer,data,{data.unique_id:root/'cache'}


def test_content_order_caption_null_and_frozen_identity_keys(tmp_path,monkeypatch):
    trainer,data,dirs=fixture(tmp_path);calls=[];original=refs.encode_item
    def observe(*args,**kwargs):calls.append(kwargs.get('cfg_null'));return original(*args,**kwargs)
    monkeypatch.setattr(refs,'encode_item',observe)
    cache.generate(trainer,[data],dirs)
    assert len(calls)==4
    item=data.items[0];caption=item['caption']
    expected=original(trainer,item,data.unique_id,caption,requires_grad=False)
    actual=cache.load_item(trainer,item,data.unique_id,caption,dirs)
    for value,truth in zip(actual,expected):torch.testing.assert_close(value,truth,atol=0,rtol=0)
    assert len(calls)==4 and not actual[0].requires_grad
    empty=cache.load_item(trainer,item,data.unique_id,'',dirs)
    null=cache.load_item(trainer,item,data.unique_id,'',dirs,cfg_null=True)
    assert empty[0].shape!=null[0].shape and calls[-1] is False
    cache.load_item(trainer,item,data.unique_id,'a new caption',dirs)
    before=len(calls);trainer._text_conditioner_cache_signature+=':changed'
    cache.load_item(trainer,item,data.unique_id,caption,dirs)
    assert len(calls)==before+1
    assert len(list((dirs[data.unique_id]/'native_references_v1').glob('*.safetensors')))==7
    item['reference_images']=data.items[1]['reference_images']
    with pytest.raises(ValueError,match='pairing'):cache.load_item(trainer,item,data.unique_id,caption,dirs)


@pytest.mark.parametrize('damage',['truncate','finite','nan','mask','recipe'])
def test_corrupt_cache_rebuilds_before_consumption(tmp_path,damage):
    trainer,data,dirs=fixture(tmp_path);item=data.items[0]
    original=cache.load_item(trainer,item,data.unique_id,'a cat',dirs)
    recipe=cache._recipe(trainer,item,data.unique_id,'a cat',False);path=cache._path(dirs,data.unique_id,recipe)
    if damage=='truncate':path.write_bytes(b'bad')
    else:
        values=load_file(str(path));metadata=dict(recipe=cache._canonical(recipe),payload_sha256=cache._digest(values))
        if damage=='finite':values['embeds'].add_(.125)
        elif damage=='nan':values['embeds'][0,0,0]=float('nan')
        elif damage=='mask':values['mask'][0]=False
        else:metadata['recipe']='{}'
        save_file(values,str(path),metadata=metadata)
    restored=cache.load_item(trainer,item,data.unique_id,'a cat',dirs)
    for value,truth in zip(restored,original):torch.testing.assert_close(value,truth,atol=0,rtol=0)
    assert cache._read(trainer,path,recipe) is not None
    assert not list(path.parent.glob('*.tmp'))


def test_mutated_rgb_refuses_even_on_null_cache_hit(tmp_path):
    trainer,data,dirs=fixture(tmp_path);item=data.items[0]
    cache.load_item(trainer,item,data.unique_id,'a cat',dirs,cfg_null=True)
    Image.new('RGB',(48,32),'blue').save(item['reference_images'][0])
    with pytest.raises(ValueError,match='content'):cache.load_item(trainer,item,data.unique_id,'a cat',dirs,cfg_null=True)


def test_cancel_during_publish_cleans_atomic_entry_and_restores_residency(tmp_path,monkeypatch):
    trainer,data,dirs=fixture(tmp_path);item=data.items[0];calls=[]
    def stop():
        calls.append(1)
        if len(calls)==2:raise KeyboardInterrupt()
    monkeypatch.setattr(trainer,'_check_stop_requested',stop)
    with pytest.raises(KeyboardInterrupt):cache.load_item(trainer,item,data.unique_id,'a cat',dirs)
    assert not list(dirs[data.unique_id].rglob('*.safetensors'))
    assert not list(dirs[data.unique_id].rglob('*.tmp'))
    assert next(trainer.text_encoder.parameters()).device.type=='cpu'


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_cached_training_pending_continuation_and_ema(tmp_path,monkeypatch,method):
    import core.training.latent_cache as latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    original_owner=live.owner
    def owner(*args,**kwargs):
        kwargs['text_encoding_mode']='pre_encoded_cache'
        return original_owner(*args,**kwargs)
    def run(trainer,data,resume=None,**options):
        live.train(trainer,data,resume,text_encoding_mode='pre_encoded_cache',use_reference_images=True,**options)
    monkeypatch.setattr(live,'owner',owner);monkeypatch.setattr(live,'run',run)
    live.test_native_reference_updates_and_exact_continuation(tmp_path,monkeypatch,method,False,ema=True)
    assert len(list((tmp_path/'cache').rglob('native_references_v1/*.safetensors')))>=4


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_cached_public_jobs_create_edit_yaml(tmp_path,monkeypatch,method):
    live.equipped(tmp_path)
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    _,config=public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(use_reference_images=True,text_encoding_mode='pre_encoded_cache'),return_config=True)
    assert config['text_encoding_mode']=='pre_encoded_cache' and config['use_reference_images']


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_cache_training_matches_live_and_never_reencodes_during_loss(tmp_path,monkeypatch,method):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    import core.training.latent_cache as latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    options=dict(total_steps=4,multi_noise_timesteps=2,gradient_accumulation_steps=2,use_reference_images=True)
    baseline=live.owner(tmp_path,tmp_path/'live',method)
    live.train(baseline,data,text_encoding_mode='onthefly_gpu',**options)
    cached=live.owner(tmp_path,tmp_path/'cached',method,text_encoding_mode='pre_encoded_cache')
    original=cache.generate
    def prime(*args,**kwargs):
        original(*args,**kwargs)
        def forbid(*args,**kwargs):raise AssertionError('Frozen Qwen ran during cached loss')
        monkeypatch.setattr(cached.text_encoder,'forward',forbid)
    monkeypatch.setattr(cache,'generate',prime)
    live.train(cached,data,text_encoding_mode='pre_encoded_cache',**options)
    for target in ('transformer','text_encoder')+(('controlnet',) if method=='controlnet' else ()):
        for key,value in getattr(baseline,target).state_dict().items():
            torch.testing.assert_close(value,getattr(cached,target).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)


@pytest.mark.parametrize('dtype',['fp32','bf16'])
@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_packed_reference_cache_with_native_unet(tmp_path,monkeypatch,dtype,method):
    import core.training.latent_cache as latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    original_owner=live.owner
    def owner(*args,**kwargs):
        kwargs['text_encoding_mode']='pre_encoded_cache'
        kwargs['text']=False
        return original_owner(*args,**kwargs)
    def run(trainer,data,resume=None,**options):
        live.train(trainer,data,resume,text_encoding_mode='pre_encoded_cache',use_reference_images=True,**options)
    monkeypatch.setattr(live,'owner',owner);monkeypatch.setattr(live,'run',run)
    live.test_packed_qwen_reference_training_with_native_unet(tmp_path,monkeypatch,method,dtype)


def test_ordered_multiple_and_unpaired_cache_rows_match_native(tmp_path):
    trainer,data,dirs=fixture(tmp_path);first,second=data.items
    first['reference_images']+=second['reference_images'];second['reference_images']=[]
    refs.configure(trainer,[data],True)
    for item in data.items:
        expected=refs.encode_item(trainer,item,data.unique_id,'',requires_grad=False)
        actual=cache.load_item(trainer,item,data.unique_id,'',dirs)
        for value,truth in zip(actual,expected):torch.testing.assert_close(value,truth,atol=0,rtol=0)
    old_recipe=cache._recipe(trainer,first,data.unique_id,'',False)
    first['reference_images'].reverse();refs.configure(trainer,[data],True)
    new_recipe=cache._recipe(trainer,first,data.unique_id,'',False)
    assert cache._path(dirs,data.unique_id,old_recipe)!=cache._path(dirs,data.unique_id,new_recipe)
    actual=cache.load_item(trainer,first,data.unique_id,'',dirs)
    expected=refs.encode_item(trainer,first,data.unique_id,'',requires_grad=False)
    for value,truth in zip(actual,expected):torch.testing.assert_close(value,truth,atol=0,rtol=0)
