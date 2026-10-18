"""Actual Control disk cache hits, deterministic regeneration and continuation."""
from pathlib import Path
import pytest
import torch
from core.training.base_trainer import BaseTrainer
from core.training import latent_cache
from moss_image_ordinary_control_fit_test import test_actual_ordinary_crop_and_priority_pending_resume as run_control


@pytest.mark.parametrize('strategy',['resize','crop'])
@pytest.mark.parametrize('conditioning',['paired','generated','outpaint'])
@pytest.mark.parametrize('priority',[False,True])
def test_actual_disk_cache_hits_and_pending_continuation(tmp_path,monkeypatch,strategy,conditioning,priority):
    root=tmp_path/'cache';monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:root)
    encode=BaseTrainer._encode_disk_latent;calls=[]
    def observed(owner,image,width,height):
        calls.append(str(image.filename));return encode(owner,image,width,height)
    monkeypatch.setattr(BaseTrainer,'_encode_disk_latent',observed)
    run_control(tmp_path,monkeypatch,strategy,'pre_encoded_cache',conditioning,priority)
    assert len(calls)==3 and len(set(calls))==3
    files=list(root.rglob('*.pt'));assert len(files)==3
    assert all('moss-control-disk-latents-v1-'+strategy+'-cpu' in str(path) for path in files)


@pytest.mark.parametrize('strategy',['resize','crop'])
@pytest.mark.parametrize('stage',['resume_setup','batch_miss'])
def test_missing_cache_regenerates_exact_latents(tmp_path,monkeypatch,strategy,stage):
    root=tmp_path/'cache';monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:root)
    saved={};events=[]
    if stage=='resume_setup':
        setup=BaseTrainer._setup_latent_caches
        def missing(owner,*args,**kwargs):
            values=setup(owner,*args,**kwargs);events.append(owner)
            if len(events)==2:
                for cache in values.values():
                    for path in cache.latents_dir.glob('*.pt'):
                        saved[path]=torch.load(path,map_location='cpu',weights_only=True)['latents'].clone();path.unlink()
            return values
        monkeypatch.setattr(BaseTrainer,'_setup_latent_caches',missing)
    else:
        load=latent_cache.LatentCache.load_latent
        def missing(cache,image_path,width,height,device='cuda'):
            if not events:
                value=load(cache,image_path,width,height,device)
                assert value is not None
                path=cache.latents_dir/(cache.compute_image_hash(image_path,width,height)+'.pt')
                saved[path]=value.detach().cpu().clone();path.unlink();events.append(path)
            return load(cache,image_path,width,height,device)
        monkeypatch.setattr(latent_cache.LatentCache,'load_latent',missing)
    run_control(tmp_path,monkeypatch,strategy,'pre_encoded_cache','outpaint',True)
    assert len(saved)==(3 if stage=='resume_setup' else 1)
    for path,expected in saved.items():
        actual=torch.load(path,map_location='cpu',weights_only=True)['latents']
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('strategy',['resize','crop'])
def test_public_disk_cache_worker(tmp_path,monkeypatch,strategy):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch as worker
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:tmp_path/'cache')
    worker(tmp_path,monkeypatch,'controlnet',True,'priority',pixel_strategy=strategy,latent_mode='pre_encoded_cache')


@pytest.mark.parametrize('changes',[dict(bucket_strategy='random_crop'),dict(crop_augment_enable=True),dict(danbooru_aug_enable=True)])
def test_dynamic_disk_configs_refuse_before_model_load(changes):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):
        preflight_training(dict(controlnet_type='lllite',latent_encoding_mode='pre_encoded_cache',**changes),method='controlnet')


def test_disk_producer_is_source_bound_and_preserves_global_rng(tmp_path):
    from types import SimpleNamespace
    from PIL import Image
    from core.models.moss_image import disk_latents
    path=tmp_path/'source.png';Image.new('RGB',(20,10),(40,70,90)).save(path)
    owner=SimpleNamespace(is_moss_image=True,use_condition_images=True,device='cpu',
        config=dict(latent_encoding_mode='pre_encoded_cache',bucket_strategy='resize'),vae=torch.nn.Linear(1,1),
        encode_image=lambda **kwargs:torch.randn(1,4,2,2))
    before=torch.get_rng_state().clone()
    with Image.open(path) as image:first=disk_latents.encode(owner,image,32,16)
    assert torch.equal(before,torch.get_rng_state())
    torch.rand(17);before=torch.get_rng_state().clone()
    with Image.open(path) as image:again=disk_latents.encode(owner,image,32,16)
    torch.testing.assert_close(first,again,atol=0,rtol=0)
    assert torch.equal(before,torch.get_rng_state())
    with Image.open(path) as image:changed_size=disk_latents.encode(owner,image,64,16)
    assert not torch.equal(first,changed_size)
    old=disk_latents.namespace(owner);owner.config['bucket_strategy']='crop'
    assert disk_latents.namespace(owner)!=old
    with Image.open(path) as image:changed_fit=disk_latents.encode(owner,image,32,16)
    assert not torch.equal(first,changed_fit)
    owner.config['bucket_strategy']='resize';Image.new('RGB',(20,10),(90,70,40)).save(path)
    with Image.open(path) as image:changed_source=disk_latents.encode(owner,image,32,16)
    assert not torch.equal(first,changed_source) and not torch.cuda.is_initialized()
    owner.device='cuda'
    with Image.open(path) as image,pytest.raises(ValueError,match='device'):
        disk_latents.encode(owner,image,32,16)
    assert not torch.cuda.is_initialized()


def test_published_cache_choices_preserve_disk_mode():
    from api.arch_capabilities import training_required_values
    from api.param_defaults import TRAINING_DEFAULTS as D
    value=training_required_values('moss_image','controlnet')['latent_encoding_mode']
    assert value['value']==D['latent_encoding_mode']
    assert 'pre_encoded_cache' in value['values'] and 'offline' in value['reason']


@pytest.mark.parametrize('strategy',['resize','crop'])
def test_concept_curriculum_disk_policy_and_pending_resume(tmp_path,monkeypatch,strategy):
    from moss_image_concept_resolution_test import test_actual_non_crop_concept_resolution_and_pending_resume as run_concept
    run_concept(tmp_path,monkeypatch,'controlnet','random','parent_hybrid',26,-1,
        latent_mode='pre_encoded_cache',conditioning='outpaint',pixel_strategy=strategy)


def test_unknown_vae_identity_refuses_unverified_disk_reuse(tmp_path,monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:tmp_path/'cache')
    owner=SimpleNamespace(is_moss_image=True,use_condition_images=True,device='cpu',
        config=dict(latent_encoding_mode='pre_encoded_cache',bucket_strategy='resize'),
        _build_cache_namespace=lambda:'moss',_run_vae_identity=lambda:(None,None))
    with pytest.raises(ValueError,match='verified VAE identity'):
        BaseTrainer._setup_latent_caches(owner,[])
    assert not torch.cuda.is_initialized()
