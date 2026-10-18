"""Local-only online image journals preserve pixels, crop groups and epoch replay."""
from copy import deepcopy
from io import BytesIO
import shutil
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
from core.training.crop_planner import CropPlanner
from core.models.moss_image import online_crop as online
from moss_image_crop_augmentation_test import OPTIONS


def image_bytes(width,height):
    y,x=np.mgrid[:height,:width]
    data=np.stack((x%256,y%256,(x+3*y)%256),axis=-1).astype(np.uint8)
    stream=BytesIO();Image.fromarray(data).save(stream,format='PNG');return stream.getvalue()


class Collector:
    def __init__(self,items):self.items=items;self.calls=0
    def reset_download_cycle(self):pass
    def drain_batch(self,n):
        self.calls+=1;items=self.items[:n];self.items=self.items[n:];return items


def owner(root,items=None,**changes):
    config=dict(OPTIONS,danbooru_aug_enable=True,danbooru_aug_injection_interval=1,
        crop_full_image_prob=1.,crop_max_bucket_prob=1.,crop_aspect_mode='source')
    config.update(changes)
    return SimpleNamespace(output_dir=root,config=config,crop_planner=CropPlanner(config,[128],divisibility=16),
        _arch_pixel_align=lambda:16,_unfittable_buckets=set(),_check_stop_requested=lambda:None,
        _danbooru_inj_interval=1,_danbooru_inj_batch_size=2,_danbooru_caption_config={},
        _danbooru_collector=Collector(items or []),_loaded_checkpoint_path=None)


def data(tmp_path):
    path=tmp_path/'base.png';Image.new('RGB',(128,128)).save(path)
    ds=SimpleNamespace(unique_id='ds')
    a=SimpleNamespace(post_id=1,image_bytes=image_bytes(320,192),tag_data=[dict(tag='cat',category='General')])
    b=SimpleNamespace(post_id=2,image_bytes=image_bytes(192,320),tag_data=[dict(tag='dog',category='General')])
    return [[(dict(image_path=str(path),width=128,height=128,caption='base'),ds)]],[ds],[a,b]


def test_journal_splits_actual_crop_geometry_and_replays_without_collection(tmp_path):
    batches,datasets,items=data(tmp_path);trainer=owner(tmp_path/'run',items)
    original=deepcopy(batches);result=online.prepare_epoch(trainer,batches,datasets,0)
    assert len(result)==3 and trainer._moss_online_ref['injected_batches']==2
    assert len({(batch[0][0]['width'],batch[0][0]['height']) for batch in result[1:]})==2
    assert batches==original and trainer._danbooru_collector.calls==1
    assert online.prepare_epoch(trainer,batches,datasets,0)==result and trainer._danbooru_collector.calls==1
    restored=owner(tmp_path/'copy');shutil.copytree(online.root(trainer),online.root(restored),dirs_exist_ok=True)
    restored._loaded_checkpoint_path='run_step_000002.safetensors';restored._moss_online_resume_ref=trainer._moss_online_ref
    replay=online.prepare_epoch(restored,batches,datasets,0)
    assert restored._danbooru_collector.calls==0
    for before,after in zip(result[1:],replay[1:]):
        a,b=before[0][0],after[0][0]
        assert a['_crop_spec']==b['_crop_spec'] and online.identity(a)==online.identity(b)
        assert a['caption']==b['caption']
        assert a['image_path']!=b['image_path']
        with Image.open(a['image_path']) as x,Image.open(b['image_path']) as y:np.testing.assert_array_equal(x,y)


@pytest.mark.parametrize('damage',['media','journal','reference','base','policy'])
def test_changed_or_missing_journal_refuses(tmp_path,damage):
    batches,datasets,items=data(tmp_path);trainer=owner(tmp_path/'run',items)
    online.prepare_epoch(trainer,batches,datasets,0);trainer._moss_online_resume_ref=trainer._moss_online_ref
    trainer._moss_online_ref=None;trainer._loaded_checkpoint_path='step_000002.safetensors'
    if damage=='media':next((online.root(trainer)/'objects').glob('*.image')).write_bytes(b'changed')
    elif damage=='journal':(online.root(trainer)/trainer._moss_online_resume_ref['file']).write_bytes(b'changed')
    elif damage=='reference':trainer._moss_online_resume_ref=dict(trainer._moss_online_resume_ref,file='../outside.json')
    elif damage=='base':batches[0][0][0]['caption']='changed'
    else:trainer.config['danbooru_aug_injection_interval']=2
    with pytest.raises(ValueError):online.prepare_epoch(trainer,batches,datasets,0)


@pytest.mark.parametrize('key,value',[('danbooru_aug_injection_interval',0),('danbooru_aug_injection_ratio',0),
    ('danbooru_aug_injection_ratio',float('nan')),('res_curriculum_warmup_scale',1.)])
def test_invalid_online_crop_policy_refuses(key,value,tmp_path):
    trainer=owner(tmp_path,**{key:value})
    if key.startswith('res_curriculum_'):trainer.config['res_curriculum_enable']=True
    with pytest.raises(ValueError,match='MOSS'):online.policy(trainer.config)


def fake_collector(monkeypatch):
    from core.training import danbooru_image_augment as augmentation
    from core.tagger import download_speed_monitor
    created=[]
    class LocalCollector:
        def __init__(self,**kwargs):
            import random
            assert isinstance(kwargs.get('query_rng'),random.Random)
            self.drains=0;self.resets=0;self.stopped=False;created.append(self)
        def start(self):pass
        def stop(self):self.stopped=True
        def reset_download_cycle(self):self.resets+=1
        def get_metrics(self):return dict(local_fixture=True)
        def drain_batch(self,n):
            self.drains+=1
            return [SimpleNamespace(post_id=1000+self.drains*n+i,image_bytes=image_bytes(320 if i%2==0 else 192,192 if i%2==0 else 320),
                tag_data=[dict(tag='cat',category='General')]) for i in range(n)]
    monkeypatch.setattr(augmentation,'DanbooruImageCollector',LocalCollector)
    monkeypatch.setattr(download_speed_monitor,'get_speed_monitor',lambda:SimpleNamespace(configure=lambda **kw:None))
    return created


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_actual_online_crop_pending_resume(tmp_path,monkeypatch,method,profile,*,checkpoint=2,repa=False,outpaint=False,epoch_based=False,ratio=1.,generation=False,curriculum=None,total_override=None):
    import torch
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    from moss_image_crop_augmentation_test import dataset,trace_encoding
    from core.training.ops import moss_image_ops as ops
    from core.training.checkpoint_runtime import parameters
    source(tmp_path,profile,packed=profile!='native');collectors=fake_collector(monkeypatch)
    encoded_pixels=trace_encoding(monkeypatch)
    config=dict(OPTIONS,danbooru_aug_enable=True,danbooru_aug_queries='cat',danbooru_aug_deficiency_enable=False,
        danbooru_aug_injection_interval=1,danbooru_aug_injection_ratio=ratio,gradient_accumulation_steps=3,
        full_finetune_dequantize_int8_base=profile!='native' and method in ('full','relora'))
    if curriculum is not None:
        config.update(res_curriculum_enable=True,res_curriculum_warmup_steps=9,res_curriculum_warmup_scale=.5)
        config.update(curriculum)
    constructor={}
    if method=='controlnet':
        if outpaint:constructor['conditioning_mode']='outpaint'
        else:
            constructor.update(condition_preprocessors=['canny'],condition_cache_mode='pre_generate')
            from core.models.moss_image import control_conditions
            class Processor:
                def to(self,device):assert device=='cpu'
                def __call__(self,image,**kwargs):return image
            monkeypatch.setattr(control_conditions,'_load_processor',lambda name:Processor())
    config.update(constructor)
    teacher_pixels=None
    if repa:
        from moss_image_repa_test import OPTIONS as REPA,stub_teacher
        from moss_image_codec_crop_test import teacher_pixel_oracle
        config.update(REPA);stub_teacher(monkeypatch);teacher_pixels=teacher_pixel_oracle(monkeypatch)
    traced={};phases={};native=ops.train_step
    def observe(owner,ctx):
        phases.setdefault(id(owner),[]).append(owner._rc_current_phase)
        row={key:getattr(ctx,key).detach().clone() for key in ('latents','text_embeddings','attention_mask','timesteps')}
        if ctx.condition_images is not None:row['conditions']=ctx.condition_images.detach().clone()
        if ctx.loss_weight_map is not None:row['loss_map']=ctx.loss_weight_map.detach().clone()
        traced.setdefault(id(owner),[]).append(row);return native(owner,ctx)
    monkeypatch.setattr(ops,'train_step',observe)
    args=dict(num_epochs=2 if epoch_based else 8,total_steps=None if epoch_based else 10,batch_size=1,save_every_n_steps=2,
        max_step_saves_to_keep=40,max_optimizer_saves_to_keep=40,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        enable_bucketing=True,base_resolutions=[64,128],latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu',resume_dataset_change_policy='strict')
    if total_override is not None:args['total_steps']=total_override
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=config,constructor_options=constructor)
    train(baseline,dataset(tmp_path),**args)
    total=24 if epoch_based else (total_override if total_override is not None else 10)
    assert len(traced[id(baseline)])==total and collectors[0].drains>0 and collectors[0].stopped
    assert baseline._moss_online_ref['injected_batches']>=3
    assert baseline._moss_online_ref['total_batches']==3+baseline._moss_online_ref['injected_batches']
    if ratio==1.:assert baseline._moss_online_ref['injected_batches']==3
    assert any('.moss-online' in row[4] for row in encoded_pixels if row[0] is baseline)
    if repa:assert any(row[0] is baseline and '.moss-online' in row[1] for row in teacher_pixels)
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob(f'*step_{checkpoint:06d}*'):shutil.copy2(path,folder/path.name)
    shutil.copytree(online.root(baseline),folder/'.moss-online')
    restored=make_owner(tmp_path,folder,method,resume='latest',extra=config,constructor_options=constructor)
    train(restored,dataset(tmp_path),'latest',**args)
    assert collectors[1].drains==0 and collectors[1].stopped
    if repa and checkpoint<8:assert any(row[0] is restored and '.moss-online' in row[1] for row in teacher_pixels)
    assert len(traced[id(restored)])==total-checkpoint
    assert phases[id(restored)]==phases[id(baseline)][checkpoint:]
    if curriculum is not None:
        requested=config['res_curriculum_warmup_steps']
        effective=config['res_curriculum_warmup_scale']<.75
        expected=['warmup' if effective and requested and (i//12)*12<requested else 'normal' for i in range(total)]
        assert phases[id(baseline)]==expected
    for a,b in zip(traced[id(baseline)][checkpoint:],traced[id(restored)]):
        assert a.keys()==b.keys()
        for key,value in a.items():torch.testing.assert_close(value,b[key],atol=0,rtol=0,msg=key)
    for name in ['transformer','text_encoder']+(['controlnet'] if method=='controlnet' else [])+(['repa_projector'] if repa else []):
        for key,value in getattr(baseline,name).state_dict().items():torch.testing.assert_close(value,getattr(restored,name).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    a=baseline.optimizer.state_dict();b=restored.optimizer.state_dict();assert a['param_groups']==b['param_groups'] and a['state'].keys()==b['state'].keys()
    for slot,state in a['state'].items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,b['state'][slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==b['state'][slot][key]
    a=parameters(baseline);b=parameters(restored);assert a.keys()==b.keys()
    if total%3:assert any(p.grad is not None for p in a.values())
    for name,p in a.items():
        if p.grad is None:assert b[name].grad is None
        else:torch.testing.assert_close(p.grad,b[name].grad,atol=1e-6,rtol=1e-6,msg=name)
    if generation:assert_generation(baseline,method,tmp_path/'base',total)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_online_crop_repa_and_late_checkpoint(tmp_path,monkeypatch,method):
    test_actual_online_crop_pending_resume(tmp_path,monkeypatch,method,'parent_hybrid',checkpoint=4,repa=True,outpaint=method=='controlnet')


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_epoch_counted_online_crop_resume(tmp_path,monkeypatch,method):
    test_actual_online_crop_pending_resume(tmp_path,monkeypatch,method,'native',checkpoint=14,epoch_based=True)


def test_retention_keeps_checkpoint_media_and_prunes_unreferenced_past_epochs(tmp_path):
    import json
    batches,datasets,items=data(tmp_path);trainer=owner(tmp_path/'run',items[:1])
    online.prepare_epoch(trainer,batches,datasets,0);first=dict(trainer._moss_online_ref)
    state=trainer.output_dir/'run_step_000002_state.json';state.write_text(json.dumps(dict(moss_online_plan=first)),encoding='utf-8')
    for epoch in (1,2):
        trainer._danbooru_collector.items=[SimpleNamespace(post_id=10+epoch,image_bytes=image_bytes(320+epoch*64,192),tag_data=[dict(tag='cat',category='General')])]
        if epoch==2:state.unlink()
        online.prepare_epoch(trainer,batches,datasets,epoch)
        if epoch==1:assert (online.root(trainer)/first['file']).exists()
    assert not (online.root(trainer)/first['file']).exists()
    assert len(list(online.root(trainer).glob('epoch-*.json')))==1
    assert len(list((online.root(trainer)/'objects').glob('*.image')))==1
    assert trainer._moss_online_ref['prefix_injected_batches']==3


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_online_crop_create_edit_and_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    options=dict(OPTIONS,danbooru_aug_enable=True,danbooru_aug_queries='cat',danbooru_aug_deficiency_enable=False,
        danbooru_aug_injection_interval=1,danbooru_aug_injection_ratio=1.)
    if method=='controlnet':options.update(condition_preprocessors=['canny'],condition_cache_mode='pre_generate')
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=options)


@pytest.mark.parametrize('damage',['media','journal','state','runtime','policy','disabled'])
def test_online_crop_checkpoint_damage_refuses_before_update(tmp_path,monkeypatch,damage):
    import json,torch
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    from moss_image_crop_augmentation_test import dataset
    source(tmp_path,'native');fake_collector(monkeypatch)
    config=dict(OPTIONS,danbooru_aug_enable=True,danbooru_aug_deficiency_enable=False,
        danbooru_aug_injection_interval=1,gradient_accumulation_steps=3)
    args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        enable_bucketing=True,base_resolutions=[64,128],text_encoding_mode='onthefly_gpu')
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run','lora',extra=config);train(baseline,dataset(tmp_path),**args)
    folder=tmp_path/'invalid'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    shutil.copytree(online.root(baseline),folder/'.moss-online')
    if damage=='media':next((folder/'.moss-online'/'objects').glob('*.image')).write_bytes(b'changed')
    elif damage=='journal':next((folder/'.moss-online').glob('epoch-*.json')).write_bytes(b'changed')
    elif damage=='state':
        path=folder/'run_step_000002_state.json';value=json.loads(path.read_text(encoding='utf-8'));value.pop('moss_online_plan');path.write_text(json.dumps(value),encoding='utf-8')
    elif damage=='runtime':
        path=folder/'run_step_000002_optimizer.pt';value=torch.load(path,map_location='cpu',weights_only=True)
        value[RUNTIME_KEY].pop('architecture_state');torch.save(value,path)
    elif damage=='policy':config['danbooru_aug_injection_interval']=2
    else:config['danbooru_aug_enable']=False
    restored=make_owner(tmp_path,folder,'lora',resume='latest',extra=config)
    with pytest.raises(ValueError,match='MOSS|recipe|runtime|journal'):
        train(restored,dataset(tmp_path),'latest',**args)
    assert restored._optimizer_update_step==0 and not torch.cuda.is_initialized()


def test_online_repa_post_merge_pending_checkpoint(tmp_path,monkeypatch):
    test_actual_online_crop_pending_resume(tmp_path,monkeypatch,'relora','parent_hybrid',checkpoint=8,repa=True)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_online_crop_artifact_generation(tmp_path,monkeypatch,method):
    test_actual_online_crop_pending_resume(tmp_path,monkeypatch,method,'parent_hybrid',generation=True,outpaint=method=='controlnet')


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_online_ratio_two_and_crop_geometry_groups(tmp_path,monkeypatch,method):
    test_actual_online_crop_pending_resume(tmp_path,monkeypatch,method,'native',ratio=2.)


def assert_generation(owner,method,source,total):
    import torch
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    artifact=next(owner.output_dir.glob(f'*step_{total:06d}.safetensors'))
    base=artifact if method=='full' else source
    components=load_components(base,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(components,model_id='online-crop',source_type='checkpoint',source=str(base))
    request=params(width=128,height=128,cfg_scale=1.)
    if method=='controlnet':
        control=dict(model_path=str(artifact),strength=1.,start_step=0,end_step=1000,is_lllite=True)
        image=Image.new('RGB',(128,128))
        if owner._is_outpaint_mode:
            from core.utils.crop_mask_condition import build_crop_mask_condition
            image,_=build_crop_mask_condition(np.array(image),(16,16,112,112),(128,128));control['required_conditioning_mode']='outpaint'
        request.update(controlnets=[control],controlnet_images=[dict(control,image=image)])
    elif method!='full':request['loras']=[dict(path=str(artifact),strength=1.)]
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(128,128)
    codec=request['moss_image_actual']['codec']
    if codec is None:
        assert components['codec_identity'] is None
        assert components['vae'].config.latent_channels==owner.vae.config.latent_channels
    else:
        assert codec['latent_channels']==owner.vae.config.latent_channels
        assert codec['scale_factor']==owner.wiring.vae_scale_factor


@pytest.mark.parametrize('batches',[None,[[]],[[dict(kind='online',sha256='bad')]],[[dict(kind='unknown')]]])
def test_malformed_owned_plan_defers_all_cleanup(tmp_path,batches):
    base,datasets,items=data(tmp_path);trainer=owner(tmp_path/'run',items)
    online.prepare_epoch(trainer,base,datasets,0)
    payload=online.encoded(dict(format=online.FORMAT,epoch=1,batches=batches))
    broken=online.root(trainer)/f'epoch-000001-{online.digest(payload)}.json';broken.write_bytes(payload)
    orphan=online._objects(trainer)/(online.digest(b'orphan')+'.image');orphan.write_bytes(b'orphan')
    before={p:p.read_bytes() for p in online.root(trainer).rglob('*') if p.is_file()}
    online.prune(trainer,2)
    assert before=={p:p.read_bytes() for p in online.root(trainer).rglob('*') if p.is_file()}


@pytest.mark.parametrize('reference',['invalid',{},dict(file='../outside.json'),dict(file='epoch-000000-'+'0'*64+'.json')])
def test_malformed_checkpoint_reference_defers_cleanup(tmp_path,reference):
    base,datasets,items=data(tmp_path);trainer=owner(tmp_path/'run',items)
    online.prepare_epoch(trainer,base,datasets,0)
    (trainer.output_dir/'broken_state.json').write_bytes(online.encoded(dict(moss_online_plan=reference)))
    orphan=online._objects(trainer)/(online.digest(b'orphan')+'.image');orphan.write_bytes(b'orphan')
    online.prune(trainer,2)
    assert orphan.read_bytes()==b'orphan'
