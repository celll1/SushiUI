"""API/YAML geometry must reach all four real worker dispatch branches."""
from types import SimpleNamespace
import sys
import pytest
import torch
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from api.param_defaults import TRAINING_DEFAULTS as D
from moss_image_concept_training_test import concept
from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight as public


@pytest.mark.parametrize('plan_mode',['concept','priority'])
@pytest.mark.parametrize('method',['lora','relora','full_finetune','controlnet'])
@pytest.mark.parametrize('moss_marker',[True,False])
def test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,moss_marker,plan_mode,*,pixel_strategy=None,latent_mode=None,extra_options=None,reference_images=None,return_instances=False):
    from core.training import train_runner as runner
    from database.models import TrainingRun
    options=dict(concept_batch_order=dict(D['concept_batch_order'],**dict(concept(),batch_multiplier=1)),danbooru_aug_enable=True,
        danbooru_aug_queries='cat',crop_augment_enable=False,enable_bucketing=True,
        bucket_strategy='crop',multi_resolution_mode='random',base_resolutions=[64,128],
        seed=17,training_dtype='fp32',gradient_accumulation_steps=1,multi_noise_timesteps=1,
        danbooru_aug_injection_interval=1,danbooru_aug_deficiency_enable=False,
        latent_encoding_mode='onthefly_gpu',text_encoding_mode='onthefly_gpu')
    if plan_mode=='priority':options.update(concept_batch_order=dict(D['concept_batch_order']),
        priority_training=dict(entries=['caption:cat'],multiplier=2),danbooru_aug_enable=False,bucket_strategy='resize')
    if latent_mode is not None:options['latent_encoding_mode']=latent_mode
    if pixel_strategy is not None:options['bucket_strategy']=pixel_strategy
    options.update(extra_options or {})
    if method=='controlnet':options['conditioning_mode']='outpaint'
    public(tmp_path,monkeypatch,method,extra_training_options=options)
    engine=create_engine('sqlite:///'+str(tmp_path/'test.db'),connect_args={'check_same_thread':False})
    factory=sessionmaker(bind=engine)
    with factory() as db:
        run=db.query(TrainingRun).one();run_id=run.id;config=run.config_yaml
    path=tmp_path/'worker.yaml';path.write_text(config,encoding='utf-8')
    image=tmp_path/'worker.png';Image.new('RGB',(128,128),(20,30,40)).save(image)
    def database():
        with factory() as db:yield db
    monkeypatch.setattr(runner,'get_training_db',database)
    monkeypatch.setattr(runner,'get_datasets_db',database)
    monkeypatch.setattr(runner,'ensure_training_schema',lambda:None)
    monkeypatch.setattr(runner,'get_dataset_items_cached',lambda **kwargs:[dict(image_path=str(image),caption='cat',raw_caption='cat',width=128,height=128,is_tags_format=True,tag_data=[dict(tag='cat',category='Character')],**(dict(reference_images=list(reference_images)) if reference_images is not None else {}))])
    monkeypatch.setattr(runner,'_validate_latent_io',lambda *args:None)
    monkeypatch.setattr(runner,'TrainingProgressReporter',lambda *args:SimpleNamespace(publish=lambda *a,**k:None,close=lambda:None))
    monkeypatch.setattr(runner.signal,'signal',lambda *args:None)
    def exit_worker(code):raise SystemExit(code)
    monkeypatch.setattr(runner,'sys',SimpleNamespace(platform='test',argv=['train_runner',str(path),str(run_id)],
        stdout=sys.stdout,stderr=sys.stderr,exit=exit_worker))
    monkeypatch.setattr(runner,'logger',None)
    captured=[];constructed=[];instances=[]
    modules=dict(lora=('lora_trainer','LoRATrainer'),relora=('relora_trainer','ReLoRATrainer'),
        full_finetune=('full_parameter_trainer','FullParameterTrainer'),controlnet=('controlnet_trainer','ControlNetTrainer'))
    module,name=modules[method];target=__import__('core.training.'+module,fromlist=[name]);original=getattr(target,name)
    if moss_marker:
        from moss_image_online_crop_test import fake_collector
        fake_collector(monkeypatch)
        class Consumer(original):
            def __init__(self,**kwargs):
                constructed.append(dict(kwargs));kwargs.update(device='cpu',vae_dtype='fp32',run_id=None)
                super().__init__(**kwargs);instances.append(self)
            def train(self,**kwargs):
                captured.append(dict(kwargs));kwargs['run_id']=None
                return super().train(**kwargs)
        Consumer.__name__=name;Consumer.__qualname__=name;Consumer.__module__=original.__module__
    else:
        class Consumer:
            is_moss_image=False
            def __init__(self,**kwargs):self.config=kwargs.get('train_config',{});constructed.append(kwargs)
            def train(self,**kwargs):captured.append(kwargs)
    monkeypatch.setattr(target,name,Consumer)
    runner.main()
    assert len(captured)==len(constructed)==1
    actual=captured[0]
    if latent_mode is not None:
        assert actual['latent_encoding_mode']==latent_mode
        assert constructed[0]['train_config']['latent_encoding_mode']==latent_mode
        if moss_marker:assert instances[0]._latent_encoding_mode==latent_mode
    assert constructed[0]['train_config']['bucket_strategy']==options['bucket_strategy']
    assert constructed[0]['train_config']['multi_resolution_mode']=='random'
    assert actual['bucket_strategy']==(options['bucket_strategy'] if moss_marker else D['bucket_strategy'])
    assert actual['multi_resolution_mode']==('random' if moss_marker else 'max')
    assert actual['base_resolutions']==[64,128] and actual['concept_batch_order']['enabled']==(plan_mode=='concept')
    if plan_mode=='priority':
        expected=None if method=='controlnet' and not moss_marker else options['priority_training']
        assert actual.get('priority_training')==expected
    assert len(actual['datasets'])==1 and actual['datasets'][0].items[0]['image_path']==str(image)
    if moss_marker:
        assert len(instances)==1 and instances[0].device.type=='cpu'
        assert instances[0]._optimizer_update_step==2
        if (extra_options or {}).get('repa_enable'):
            assert constructed[0]['train_config']['repa_enable'] and instances[0].repa_projector is not None
            assert all(not param.requires_grad for param in instances[0].repa_encoder.parameters())
        if plan_mode=='concept':
            plan=instances[0]._moss_concept_resolution
            assert plan.contract['pixel_transform']==options['bucket_strategy'] and plan.contract['geometry']['mode']=='random'
            assert instances[0]._moss_online_ref['total_batches']==2
            assert list((instances[0].output_dir/'.moss-online'/'objects').glob('*.image'))
        else:assert instances[0]._moss_concept_resolution is None
    with factory() as db:assert db.get(TrainingRun,run_id).status=='completed'
    engine.dispose();assert not torch.cuda.is_initialized()
    if return_instances:return instances
