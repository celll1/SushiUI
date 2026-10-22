"""Independent MOSS depth/rate and schedule oracles over actual CPU updates."""
from copy import deepcopy
from functools import wraps
from types import SimpleNamespace
import math
import pytest
import torch
from core.training.base_trainer import BaseTrainer,apply_layer_lr_decay
from core.training.arch.moss_image import MossImageArchHandler
from core.models.moss_image.control import MossImageControl
from core.models.moss_image.learning_rates import depth_blocks,recipe


@pytest.mark.parametrize('factor',[.5,.8])
@pytest.mark.parametrize('profile',['residual','gated','parent_hybrid'])
def test_control_depth_rates_and_real_adamw_deltas(profile,factor):
    from moss_image_unet_partition_test import model
    body=model(profile);control=MossImageControl(body.config,rank=2,conditioning_channels=4)
    trainer=SimpleNamespace(transformer=body,controlnet=control,config=dict(lr_layer_decay=factor),arch=MossImageArchHandler())
    groups=apply_layer_lr_decay(trainer,[dict(params=list(control.parameters()),lr=.01,name='controlnet',component='controlnet')])
    expected={id(p):.01*factor**(len(control.blocks)-1-i) for i,block in enumerate(control.blocks) for p in block.parameters()}
    expected.update({id(p):.01 for p in control.encoder.parameters()})
    seen=set()
    for group in groups:
        assert group['component']=='controlnet'
        for p in group['params']:
            assert id(p) not in seen;seen.add(id(p));assert group['lr']==pytest.approx(expected[id(p)],rel=1e-14)
            p.data.fill_(.25);p.grad=torch.ones_like(p)
    assert seen==set(expected) and len(groups)==len(control.blocks)
    optimizer=torch.optim.AdamW(groups,betas=(0.,0.),eps=0.,weight_decay=0.)
    optimizer.step()
    for p in control.parameters():torch.testing.assert_close(p,torch.full_like(p,.25-expected[id(p)]),atol=1e-7,rtol=0)
    assert not torch.cuda.is_initialized()


def test_depth_mapping_rejects_foreign_or_mismatched_control():
    body=SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Linear(2,2) for _ in range(2)]))
    owner=SimpleNamespace(transformer=body,controlnet=torch.nn.Linear(2,2))
    with pytest.raises(ValueError,match='native Control'):depth_blocks(owner)
    from moss_image_native_test import CONFIG
    owner.controlnet=MossImageControl(dict(CONFIG,num_layers=3),rank=2,conditioning_channels=4)
    with pytest.raises(ValueError,match='depth count'):depth_blocks(owner)
    owner.controlnet=None;assert depth_blocks(owner) is body.layers


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_default_recipe_remains_compatible(method):
    cls=type('ControlNetTrainer',(SimpleNamespace,),{}) if method=='controlnet' else SimpleNamespace
    owner=cls(config=dict(training_method=method,lr_layer_decay=1.))
    assert recipe(owner) is None
    owner.config['lr_layer_decay']=.5
    assert (recipe(owner) is not None)==(method=='controlnet')


def independent_multiplier(name,step):
    if step<1:return float(step)
    if name in ('constant','constant_with_warmup'):shape=1.
    elif name in ('linear','polynomial'):shape=max(0.,(4-step)/3.)
    elif name=='cosine':shape=.5*(1+math.cos(math.pi*(step-1)/3))
    elif name=='cosine_with_restarts':
        cycle=(step-1)//2;phase=((step-1)%2)/2
        shape=.7**cycle*.5*(1+math.cos(math.pi*phase))
    elif name=='plateau_cosine_floor':shape=1. if step<2 else .5*(1+math.cos(math.pi*(step-2)/2))
    elif name=='wsd':shape=1. if step<2 else max(0.,1-(step-2)/2)
    elif name=='rex':
        q=(step-1)/3;shape=(1-q)/(1-q/2)
    elif name=='relora':return [0.,1.,.2,1.][step]
    else:raise AssertionError(name)
    return .2+.8*shape


def trace_updates(monkeypatch):
    traces={};original=BaseTrainer.setup_optimizer
    @wraps(original)
    def setup(trainer,*args,**kwargs):
        result=original(trainer,*args,**kwargs);rows=traces.setdefault(id(trainer),[])
        step=trainer.optimizer.step
        @wraps(step)
        def update(*a,**k):
            rows.append([dict(lr=g['lr'],initial_lr=g.get('initial_lr'),component=g.get('component'),name=g.get('name'),params=list(g['params'])) for g in trainer.optimizer.param_groups])
            return step(*a,**k)
        trainer.optimizer.step=update;return result
    monkeypatch.setattr(BaseTrainer,'setup_optimizer',setup);return traces


def make_owner(root,folder,method,*,resume=None,extra=None,constructor_options=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    config=dict(seed=17,gradient_checkpointing=True,train_adapter=method!='controlnet',adapter_lr=None if method=='controlnet' else .0002,
        bucket_strategy='resize',controlnet_type='lllite',lr_layer_decay=.5,lr_floor_ratio=.2,
        lr_decay_start_ratio=.5,lr_decay_start_step=6,lr_decay_steps=6,lr_decay_shape='linear',lr_cycle_steps=6,lr_cycle_peak_decay=.7)
    config.update(extra or {})
    common=dict(model_path=str(root/'base'),output_dir=str(folder),device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        learning_rate=.001,unet_lr=.0004,train_text_encoder=True,text_encoder_lr=.0003,optimizer_warmup_steps=3,
        resume_from_checkpoint=resume,train_config=config)
    common.update(constructor_options or {})
    cls={'full':FullParameterTrainer,'lora':LoRATrainer,'relora':ReLoRATrainer,'controlnet':ControlNetTrainer}[method]
    return cls(**common,**({} if method=='full' else dict(controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4) if method=='controlnet'
        else dict(lora_rank=2,lora_alpha=2,lora_dtype='fp32',**(dict(relora_merge_every=6,restart_warmup_steps=3) if method=='relora' else {}))))


@pytest.mark.parametrize('method',['full','lora','controlnet'])
@pytest.mark.parametrize('name',['constant','constant_with_warmup','linear','cosine','cosine_with_restarts','polynomial','plateau_cosine_floor','wsd','rex'])
def test_actual_update_rates_match_independent_schedule(tmp_path,monkeypatch,method,name):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_control_training_test import dataset,train
    traces=trace_updates(monkeypatch);source(tmp_path,'native');owner=make_owner(tmp_path,tmp_path/'run',method)
    train(owner,dataset(tmp_path),num_epochs=8,total_steps=12,save_every_n_steps=0,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        lr_scheduler_type=name,text_encoding_mode='onthefly_gpu')
    rows=traces[id(owner)];assert len(rows)==4
    model=owner.controlnet if method=='controlnet' else owner.transformer
    blocks=model.blocks if method=='controlnet' else model.layers
    depths={id(p):i for i,block in enumerate(blocks) for p in block.parameters()}
    for index,row in enumerate(rows):
        for group in row:
            base=dict(unet=.0004,adapter=.0002,text_encoder=.0003,controlnet=.0004)[group['component']]
            for p in group['params']:
                expected=base*.5**(len(blocks)-1-depths.get(id(p),len(blocks)-1))
                assert group['initial_lr']==pytest.approx(expected,rel=1e-12)
                assert group['lr']==pytest.approx(expected*independent_multiplier(name,index),rel=1e-12,abs=1e-16)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('name',['constant','cosine','wsd'])
def test_actual_relora_retains_merge_restart_schedule(tmp_path,monkeypatch,name):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_control_training_test import dataset,train
    traces=trace_updates(monkeypatch);source(tmp_path,'native');owner=make_owner(tmp_path,tmp_path/'run','relora',extra=dict(lr_group_schedules={'unet':'linear'}))
    train(owner,dataset(tmp_path),num_epochs=8,total_steps=12,save_every_n_steps=0,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        lr_scheduler_type=name,text_encoding_mode='onthefly_gpu')
    rows=traces[id(owner)];assert len(rows)==4 and owner.lr_group_specs is None
    assert 'ReLoRA' in owner.lr_group_specs_ignored_reason
    for i,row in enumerate(rows):
        for group in row:assert group['lr']==pytest.approx(group['initial_lr']*independent_multiplier('relora',i),rel=1e-12,abs=1e-16)
    assert not torch.cuda.is_initialized()
