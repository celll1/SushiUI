"""MOSS epoch crop planning, physical encode inputs and actual continuation."""
from types import SimpleNamespace
import shutil
import numpy as np
from PIL import Image
import pytest
import torch
from core.models.moss_image.crop_augmentation import settings
from core.training.crop_planner import CropPlanner

OPTIONS=dict(crop_augment_enable=True,enable_bucketing=True,crop_full_image_prob=.25,crop_max_bucket_prob=.5,
    crop_min_area_ratio=.25,crop_min_short_side_px=32,crop_aspect_mode='free',crop_position_mode='random',
    crop_smaller_bucket_mode='scale_range',crop_smaller_scale_range=[.5,.9],full_crop_position_mode='random',crop_plan_seed=19)


def dataset(root):
    items=[]
    for index,(width,height) in enumerate([(256,192),(288,160),(192,256)]):
        y,x=np.mgrid[:height,:width];pixels=np.stack(((x+index*17)%256,(y*2)%256,(x+y*3)%256),-1).astype(np.uint8)
        path=root/f'gradient{index}.png'
        if not path.exists():Image.fromarray(pixels).save(path)
        items.append(dict(image_path=str(path),caption='a cat',width=width,height=height,reference_images=[str(path)]))
    def reload(**kwargs):return [dict(item) for item in items]
    return SimpleNamespace(unique_id='moss-epoch-crop',dataset_root=root,items=reload(),reload_for_epoch=reload)


@pytest.mark.parametrize('key,value',[('crop_full_image_prob',1.1),('crop_min_area_ratio',0),('crop_plan_seed',True),
 ('crop_min_short_side_px',-1),('crop_aspect_mode','wrong'),('crop_position_mode','wrong'),('full_crop_position_mode','wrong'),
 ('crop_smaller_scale_range',[.8,.4]),('crop_smaller_scale_range',[0,.5]),('crop_microcond_mode','other'),
 ('enable_bucketing',False),('res_curriculum_enable','invalid'),('priority_training',{'entries':['cat'],'multiplier':0}),('danbooru_aug_injection_ratio',0.)])
def test_crop_contract_refuses_inert_or_invalid_options(key,value):
    with pytest.raises(ValueError,match='MOSS'):settings(dict(OPTIONS,**({'danbooru_aug_enable':True} if key=='danbooru_aug_injection_ratio' else {}),**{key:value}),'lora')


@pytest.mark.parametrize('method',['lora','full','relora'])
def test_active_crop_options_and_inactive_compatibility(method):
    assert settings({},method) is None
    assert settings(OPTIONS,method)['crop_smaller_scale_range']==[.5,.9]
    assert settings(OPTIONS,'controlnet')['crop_augment_enable']


@pytest.mark.parametrize('alignment',[16,32,64])
def test_planner_repeatability_and_actual_codec_alignment(alignment):
    planner=CropPlanner(OPTIONS,[64,128],divisibility=alignment)
    seen=[]
    for epoch in range(4):
        for index in range(4):
            value=planner.spec_for(epoch,f'item{index}',288,192);seen.append(value)
            assert value==planner.spec_for(epoch,f'item{index}',288,192)
            assert value.bucket_w%alignment==value.bucket_h%alignment==0
            x,y,w,h=value.crop_box;assert min(x,y)>=0 and x+w<=288 and y+h<=192
            assert value.time_ids[:2]==(192,288)
    assert any(not value.is_full for value in seen) and len({value.crop_box for value in seen})>4


def trace_encoding(monkeypatch):
    from core.training.base_trainer import BaseTrainer
    original=BaseTrainer.encode_image;records=[]
    def encode(owner,image,*args,**kwargs):
        box=kwargs.get('crop_box')
        if getattr(owner,'is_moss_image',False) and box is not None:
            x,y,w,h=box;expected=np.array(image.convert('RGB').crop((x,y,x+w,y+h)).resize((kwargs['target_width'],kwargs['target_height']),Image.Resampling.LANCZOS),dtype=np.float32)/255*2-1
            from core.training.ops import moss_image_ops
            native=moss_image_ops.vae_encode
            def observed(trainer,tensor,**options):
                if trainer is owner:
                    actual=tensor[0] if tensor.ndim==4 else tensor
                    torch.testing.assert_close(actual,torch.from_numpy(expected).permute(2,0,1),atol=1e-7,rtol=0)
                return native(trainer,tensor,**options)
            with monkeypatch.context() as local:
                local.setattr(moss_image_ops,'vae_encode',observed)
                result=original(owner,image,*args,**kwargs)
            records.append((owner,box,tuple(result.shape),result.detach().clone(),str(getattr(image,'filename',''))));return result
        return original(owner,image,*args,**kwargs)
    monkeypatch.setattr(BaseTrainer,'encode_image',encode);return records


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_actual_crop_pixels_epoch_rollover_and_pending_continuation(tmp_path,monkeypatch,method,profile,conditioning=None,priority=None,curriculum=None,resume_step=2,inherited_source=None,repa=False,decode_options=None):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    if inherited_source is None:source(tmp_path,profile,packed=profile!='native')
    records=trace_encoding(monkeypatch)
    options=dict(OPTIONS,full_finetune_dequantize_int8_base=profile!='native' and method in ('full','relora'))
    options['gradient_accumulation_steps']=3
    constructor={}
    if inherited_source is not None:constructor['model_path']=str(inherited_source)
    if conditioning=='outpaint':constructor['conditioning_mode']='outpaint'
    elif conditioning:constructor.update(condition_preprocessors=['canny'],condition_cache_mode=conditioning)
    options.update(constructor)
    if priority:options['priority_training']=priority
    if curriculum:options.update(curriculum)
    if decode_options:options.update(decode_options)
    if repa:
        from moss_image_repa_test import OPTIONS as REPA,stub_teacher
        stub_teacher(monkeypatch);options.update(REPA)
    def create(folder,resume=None):return make_owner(tmp_path,folder,method,resume=resume,extra=options,constructor_options=constructor)
    def data():
        value=dataset(tmp_path)
        if priority:
            def captions(items):
                for item,caption in zip(items,['focus first','focus second','background']):item.update(caption=caption,raw_caption=caption)
                return items
            reload=value.reload_for_epoch
            value.items=captions(value.items)
            value.reload_for_epoch=lambda **kwargs:captions(reload(**kwargs))
        if conditioning and conditioning!='outpaint':
            for item in value.items:item['reference_images']=[]
        return value
    args=dict(num_epochs=8,total_steps=10,batch_size=1,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,enable_bucketing=True,base_resolutions=[64,128],latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu')
    if priority:args.update(priority_training=priority,total_steps=18)
    if decode_options:args.update(decode_options)
    metrics=[]
    def track(owner):
        if decode_options:
            native=owner.log_extra_metric
            def log(name,value):metrics.append((owner,name));return native(name,value)
            owner.log_extra_metric=log
    baseline=create(tmp_path/'baseline'/'run')
    track(baseline)
    codec={key:value.clone() for key,value in baseline.vae.state_dict().items()} if inherited_source is not None else None
    initial={key:value.clone() for key,value in baseline.controlnet.state_dict().items()} if method=='controlnet' else None
    projector={key:value.clone() for key,value in baseline.repa_projector.state_dict().items()} if repa else None
    teacher={key:value.clone() for key,value in baseline.repa_encoder.state_dict().items()} if repa else None
    if conditioning=='outpaint':assert baseline._is_outpaint_mode
    train(baseline,data(),**args)
    if initial:assert any(not torch.equal(value,baseline.controlnet.state_dict()[key]) for key,value in initial.items())
    if codec:
        assert all(not p.requires_grad for p in baseline.vae.parameters())
        assert all(torch.equal(value,baseline.vae.state_dict()[key]) for key,value in codec.items())
    if repa:
        assert any(not torch.equal(value,baseline.repa_projector.state_dict()[key]) for key,value in projector.items())
        assert all(torch.equal(value,baseline.repa_encoder.state_dict()[key]) for key,value in teacher.items())
    assert baseline.crop_planner is not None and baseline.crop_planner.divisibility==baseline._arch_pixel_align()
    assert baseline._latent_encoding_mode=='onthefly_gpu'
    if curriculum:
        assert baseline._moss_crop_curriculum and baseline._rc_switch_epoch==1
        assert baseline._rc_current_phase=='normal'
    original=[row for row in records if row[0] is baseline];assert len(original)==(9 if priority else 5) and len({row[1] for row in original})>2
    from core.models.moss_image.vae_alignment import latent_geometry
    channels,stride=latent_geometry(baseline.transformer)
    assert all(row[3].shape[1]==channels and (row[3].shape[-1]*stride)%baseline._arch_pixel_align()==0 for row in original)
    if priority:
        assert [row[4].split('gradient')[-1] for row in original]==['0.png','1.png','0.png','1.png','2.png','0.png','1.png','0.png','1.png']
        assert baseline.crop_planner._batches_per_epoch[0]==5
    if curriculum:
        boundary=baseline._crop_step_offsets[baseline._rc_switch_epoch]//2
        warm={row[4]:row[2][-2:] for row in original[:boundary]}
        assert any(row[4] in warm and row[2][-2:]!=warm[row[4]] for row in original[boundary:])
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'*step_{resume_step:06d}*'):shutil.copy2(file,folder/file.name)
    assert list(folder.glob(f'*step_{resume_step:06d}.safetensors'))
    restored=create(folder,'latest');assert restored._loaded_checkpoint_path
    track(restored)
    train(restored,data(),'latest',**args)
    replay=[row for row in records if row[0] is restored];assert len(replay)==len(original)-resume_step//2
    for left,right in zip(original[resume_step//2:],replay):assert left[1:3]==right[1:3];torch.testing.assert_close(left[3],right[3],atol=0,rtol=0)
    components=['transformer','text_encoder']+(['controlnet'] if method=='controlnet' else [])+(['repa_projector'] if repa else [])
    for component in components:
        for key,value in getattr(baseline,component).state_dict().items():torch.testing.assert_close(value,getattr(restored,component).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    a=baseline.optimizer.state_dict();b=restored.optimizer.state_dict();assert a['param_groups']==b['param_groups'] and a['state'].keys()==b['state'].keys()
    for slot,state in a['state'].items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,b['state'][slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==b['state'][slot][key]
    from core.training.checkpoint_runtime import parameters
    left=parameters(baseline);right=parameters(restored);assert left.keys()==right.keys()
    if args['total_steps']%args['gradient_accumulation_steps']:assert any(p.grad is not None for p in left.values())
    for name,p in left.items():
        q=right[name]
        if p.grad is None:assert q.grad is None
        else:torch.testing.assert_close(p.grad,q.grad,atol=1e-6,rtol=1e-6,msg=name)
    if decode_options:
        for owner in (baseline,restored):assert {'crop_decode_loss','crop_decode_grad_norm_ratio'}<={name for trainer,name in metrics if trainer is owner}
    if codec:assert all(torch.equal(value,restored.vae.state_dict()[key]) for key,value in codec.items())
    assert not torch.cuda.is_initialized()

@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_crop_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=OPTIONS)


@pytest.mark.parametrize('method',['full','controlnet'])
@pytest.mark.parametrize('change',['legacy','seed','grid','mode'])
def test_crop_resume_contract_refuses_changed_policy_before_updates(tmp_path,change,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    source(tmp_path,'native')
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=OPTIONS)
    args=dict(num_epochs=8,total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        save_every_n_steps=2,enable_bucketing=True,base_resolutions=[64,128],text_encoding_mode='onthefly_gpu')
    train(baseline,dataset(tmp_path),**args)
    folder=tmp_path/'invalid'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    assert list(folder.glob('*step_000002.safetensors'))
    if change=='legacy':
        path=folder/'run_step_000002_optimizer.pt';state=torch.load(path,map_location='cpu',weights_only=True)
        del state[RUNTIME_KEY]['recipe']['epoch_crop'];torch.save(state,path)
    options=dict(OPTIONS)
    if change=='seed':options['crop_plan_seed']+=1
    if change=='grid':args['base_resolutions']=[64]
    if change=='mode':args['multi_resolution_mode']='random'
    invalid=make_owner(tmp_path,folder,method,resume='latest',extra=options)
    assert invalid._loaded_checkpoint_path
    with pytest.raises(ValueError,match='recipe|runtime|contract'):train(invalid,dataset(tmp_path),'latest',**args)
    assert invalid._optimizer_update_step==0 and not torch.cuda.is_initialized()

def test_crop_yaml_writer_uses_changed_schema_defaults_and_preserves_zero(monkeypatch):
    from api.param_defaults import TRAINING_DEFAULTS
    from core.models.moss_image.crop_augmentation import FIELDS
    from core.training.training_config import _build_train_section
    defaults=dict(OPTIONS,crop_microcond_mode='kohya',crop_plan_seed=27,crop_full_image_prob=.33,crop_min_short_side_px=48,
        crop_aspect_mode='source',crop_position_mode='corner',full_crop_position_mode='fixed_corner')
    for key in FIELDS:monkeypatch.setitem(TRAINING_DEFAULTS,key,defaults[key])
    def build(params):return _build_train_section(dict(params,enable_bucketing=True),total_steps=3,epochs=None,train_unet=True,train_text_encoder=False,arch='moss_image')
    generated=build({})
    for key in FIELDS:assert generated[key]==defaults[key]
    explicit=build(dict(crop_full_image_prob=0.,crop_plan_seed=0,crop_smaller_scale_range=None))
    assert explicit['crop_full_image_prob']==explicit['crop_plan_seed']==0
    assert explicit['crop_smaller_scale_range']==defaults['crop_smaller_scale_range']
    assert explicit['crop_smaller_scale_range'] is not TRAINING_DEFAULTS['crop_smaller_scale_range']


def test_disabled_crop_does_not_add_runtime_contract():
    from core.models.moss_image.crop_augmentation import recipe
    assert recipe(SimpleNamespace(config=dict(training_method='lora'))) is None


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_outpaint_epoch_crops_pending_continuation(tmp_path,monkeypatch,profile):
    test_actual_crop_pixels_epoch_rollover_and_pending_continuation(tmp_path,monkeypatch,'controlnet',profile,conditioning='outpaint')


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('mode',['on_the_fly','pre_generate'])
def test_generated_condition_epoch_crops_pending_continuation(tmp_path,monkeypatch,profile,mode):
    test_actual_crop_pixels_epoch_rollover_and_pending_continuation(tmp_path,monkeypatch,'controlnet',profile,conditioning=mode)


PRIORITY=dict(entries=['caption:focus first','caption:focus second'],multiplier=2,timing='epoch_start')

@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_priority_epoch_crops_actual_order_and_pending_continuation(tmp_path,monkeypatch,method,profile):
    test_actual_crop_pixels_epoch_rollover_and_pending_continuation(tmp_path,monkeypatch,method,profile,priority=PRIORITY)


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_priority_crop_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=dict(OPTIONS,priority_training=PRIORITY))


CROP_CURRICULUM=dict(res_curriculum_enable=True,res_curriculum_warmup_steps=1,res_curriculum_warmup_scale=.5,
    crop_full_image_prob=1.,crop_max_bucket_prob=1.)

@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('profile,step',[('native',2),('parent_hybrid',8)])
def test_curriculum_crop_actual_phase_change_and_pending_continuation(tmp_path,monkeypatch,method,profile,step):
    test_actual_crop_pixels_epoch_rollover_and_pending_continuation(tmp_path,monkeypatch,method,profile,curriculum=CROP_CURRICULUM,resume_step=step)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_priority_curriculum_crop_pending_continuation(tmp_path,monkeypatch,method):
    test_actual_crop_pixels_epoch_rollover_and_pending_continuation(tmp_path,monkeypatch,method,'parent_hybrid',priority=PRIORITY,curriculum=CROP_CURRICULUM)


def test_outpaint_curriculum_crop_pending_continuation(tmp_path,monkeypatch):
    test_actual_crop_pixels_epoch_rollover_and_pending_continuation(tmp_path,monkeypatch,'controlnet','native',conditioning='outpaint',curriculum=CROP_CURRICULUM,resume_step=8)


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_curriculum_crop_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=dict(OPTIONS,**CROP_CURRICULUM))
