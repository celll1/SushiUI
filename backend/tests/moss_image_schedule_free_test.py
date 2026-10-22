"""Real CPU Schedule-Free updates and independent MOSS preview-state oracles."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import schedule_free as sf


def optimizer(monkeypatch,params,**options):
    from core.training.optimizers import adamw8bit_ringbuffer as module
    monkeypatch.setattr(module,'get_extension',lambda:SimpleNamespace())
    return module.AdamW8bit_RingBuffer(params,lr=.01,use_8bit=False,schedule_free=True,**options)


def owner(monkeypatch,dtype=torch.float32,**options):
    p=torch.nn.Parameter(torch.linspace(.1,1.,256,dtype=dtype))
    opt=optimizer(monkeypatch,[p],**options)
    return SimpleNamespace(optimizer=opt,config={},_build_ema_param_name_map=lambda:{id(p):'dit.weight'}),p


def same(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:same(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for aa,bb in zip(a,b):same(aa,bb)
    else:assert a==b


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64,torch.bfloat16])
@pytest.mark.parametrize('rounding',[False,True])
@pytest.mark.parametrize('beta',[.3,.9])
def test_preview_matches_independent_x_and_bitwise_restores_y_gradients_rng(monkeypatch,dtype,rounding,beta):
    own,p=owner(monkeypatch,dtype,stochastic_rounding=rounding,betas=(beta,.99))
    sf.initialize(own)
    for i in range(5):
        p.grad=torch.sin(torch.arange(p.numel(),dtype=torch.float32)+i).to(dtype)
        own.optimizer.step()
    before=p.detach().clone();gradient=p.grad;g=gradient.clone()
    state=deepcopy(own.optimizer.state_dict());rng=torch.get_rng_state().clone()
    z=own.optimizer.state[p]['z'].double()
    expected=(before.double()-(1-beta)*z)/beta
    with sf.evaluation(own):
        assert own.optimizer.train_mode is False
        torch.testing.assert_close(p.double(),expected,atol=.016 if dtype==torch.bfloat16 else 1e-6,rtol=1e-6)
        assert not torch.equal(before,p)
        with sf.evaluation(own):assert own.optimizer.train_mode is False
        torch.rand(17)
    assert torch.equal(p,before) and p.grad is gradient and torch.equal(p.grad,g)
    assert torch.equal(rng,torch.get_rng_state()) and own.optimizer.train_mode is True
    same(state,own.optimizer.state_dict())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('stage',['eval','sample'])
def test_exception_rolls_back_even_partial_eval(monkeypatch,stage):
    own,p=owner(monkeypatch);sf.initialize(own)
    p.grad=torch.ones_like(p);own.optimizer.step();before=p.detach().clone()
    rng=torch.get_rng_state().clone()
    if stage=='eval':
        def failed():
            with torch.no_grad():p.add_(3)
            own.optimizer.train_mode=False
            torch.rand(3)
            raise RuntimeError('eval failed')
        monkeypatch.setattr(own.optimizer,'eval',failed)
    with pytest.raises(RuntimeError):
        with sf.evaluation(own):raise RuntimeError('sample failed')
    assert torch.equal(before,p) and torch.equal(rng,torch.get_rng_state())
    assert own.optimizer.train_mode is True and own._moss_sf_evaluation is False


def test_stash_failure_precedes_all_eval_mutation(monkeypatch):
    from core.training.ema_stash import EmaParameterStash
    own,p=owner(monkeypatch);sf.initialize(own);before=p.detach().clone()
    def fail(self):raise OSError('disk full')
    monkeypatch.setattr(EmaParameterStash,'capture',fail)
    with pytest.raises(OSError,match='disk full'):
        with sf.evaluation(own):raise AssertionError('evaluation reached')
    assert torch.equal(before,p) and own.optimizer.train_mode is True


def test_unknown_eval_state_cannot_be_reinitialized_as_fresh(monkeypatch):
    own,p=owner(monkeypatch);sf.initialize(own);p.grad=torch.ones_like(p);own.optimizer.step();own.optimizer.eval()
    with pytest.raises(ValueError,match='fresh optimizer'):sf.initialize(own)
    with pytest.raises(ValueError,match='training weights'):
        with sf.evaluation(own):pass


@pytest.mark.parametrize('method',['lora','full_finetune','controlnet','relora'])
def test_ema_refused_before_loading(method):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='EMA'):
        preflight_training(dict(optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True,use_ema=True),method=method)


def test_relora_refuses_unaccepted_trajectory_merge():
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='ReLoRA'):
        preflight_training(dict(optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True),method='relora')


@pytest.mark.parametrize('method',['full','lora','controlnet'])
def test_real_moss_setup_and_preview_observe_evaluation_weights(tmp_path,monkeypatch,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from core.training.optimizer_factory import OptimizerFactory
    from core.training.ops import moss_image_ops
    source(tmp_path,'native')
    original=OptimizerFactory.create_optimizer
    def create(**kw):
        if kw['optimizer_type']!='adamw8bit_ringbuffer':return original(**kw)
        return optimizer(monkeypatch,kw['params'],betas=kw['betas'],stochastic_rounding=kw['stochastic_rounding'])
    monkeypatch.setattr(OptimizerFactory,'create_optimizer',create)
    own=make_owner(tmp_path,tmp_path/'run',method,extra=dict(optimizer='adamw8bit_ringbuffer'),
        constructor_options=dict(optimizer_schedule_free=True))
    own.setup_optimizer('adamw8bit_ringbuffer','constant',10)
    assert own.optimizer.train_mode is True
    for group in own.optimizer.param_groups:group['lr']=.01
    for _ in range(3):
        for group in own.optimizer.param_groups:
            for p in group['params']:p.grad=torch.ones_like(p)
        own.optimizer.step()
    params=[p for group in own.optimizer.param_groups for p in group['params']]
    before=[p.detach().clone() for p in params];checked=[]
    def preview(trainer,context,**kw):
        assert trainer is own and not own.optimizer.train_mode
        for p,y in zip(params,before):
            beta=next(g['betas'][0] for g in own.optimizer.param_groups if any(q is p for q in g['params']))
            expected=(y.double()-(1-beta)*own.optimizer.state[p]['z'].double())/beta
            torch.testing.assert_close(p.double(),expected,rtol=2e-5,atol=1e-7)
        checked.append(True);return 'preview'
    native=moss_image_ops.generate_sample
    monkeypatch.setattr(moss_image_ops,'generate_sample',preview)
    assert own.arch.sample(own,SimpleNamespace(step_progress_callback=None))=='preview'
    assert checked and all(torch.equal(p,b) for p,b in zip(params,before))
    assert own.optimizer.train_mode is True and not torch.cuda.is_initialized()
    monkeypatch.setattr(moss_image_ops,'generate_sample',native)
    from core.training.arch.base_arch import SampleContext
    from PIL import Image
    condition=tmp_path/'condition.png';Image.new('RGB',(32,32),(80,140,200)).save(condition)
    rng=torch.get_rng_state().clone()
    image=own.arch.sample(own,SampleContext(prompt='a cat',width=32,height=32,num_inference_steps=2,
        guidance_scale=1.,seed=17,condition_image_path=str(condition) if method=='controlnet' else None))
    assert image.size==(32,32)
    image.save(tmp_path/f'{method}_sf_preview.png')
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(p,b) for p,b in zip(params,before)) and own.optimizer.train_mode is True

@pytest.mark.parametrize('method',['full','lora','controlnet'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_actual_pending_mnt_continuation_retains_schedule_free_training_weights(tmp_path,monkeypatch,method,profile):
    from moss_image_mnt_sampling_test import run_case
    import moss_image_learning_rates_test as helpers
    from core.training.base_trainer import BaseTrainer
    from core.training.optimizer_factory import OptimizerFactory
    make=helpers.make_owner;train=BaseTrainer.train;create=OptimizerFactory.create_optimizer;owners=[]
    def make_sf(*a,**kw):
        kw['extra']={**kw.get('extra',{}),'optimizer':'adamw8bit_ringbuffer'}
        kw['constructor_options']={**kw.get('constructor_options',{}),'optimizer_schedule_free':True}
        result=make(*a,**kw);owners.append(result);return result
    def train_sf(own,*a,**kw):return train(own,*a,**dict(kw,optimizer_type='adamw8bit_ringbuffer'))
    def factory(**kw):
        if kw['optimizer_type']!='adamw8bit_ringbuffer':return create(**kw)
        return optimizer(monkeypatch,kw['params'],betas=kw['betas'],stochastic_rounding=kw['stochastic_rounding'],
            warmup_steps=kw['warmup_steps'],r=kw['r'],weight_lr_power=kw['weight_lr_power'],use_radam=kw['use_radam'])
    monkeypatch.setattr(helpers,'make_owner',make_sf)
    monkeypatch.setattr(BaseTrainer,'train',train_sf)
    monkeypatch.setattr(OptimizerFactory,'create_optimizer',factory)
    run_case(tmp_path,monkeypatch,method,'independent',True,profile=profile)
    assert len(owners)==2
    expected,actual=[own.optimizer.state_dict() for own in owners]
    for key in ('step_count','k','weight_sum','lr_max','train_mode'):
        assert expected[key]==actual[key],key
    assert expected['k']==expected['step_count']==5 and expected['train_mode'] is True
    same(expected,actual)
    from core.training.checkpoint_runtime import parameters
    left,right=[parameters(own) for own in owners]
    assert left.keys()==right.keys()
    for key in left:
        assert torch.equal(left[key],right[key]),key
        assert (left[key].grad is None)==(right[key].grad is None)
        if left[key].grad is not None:assert torch.equal(left[key].grad,right[key].grad),key


@pytest.mark.parametrize('key,value',[
    ('optimizer_schedule_free',False),('optimizer_beta1',.7),('optimizer_beta2',.95),
    ('optimizer_schedule_free_r',.3),('optimizer_schedule_free_weight_lr_power',1.3),
    ('optimizer_use_radam',True),('optimizer_warmup_steps',5),('optimizer_stochastic_rounding',False),
])
def test_saved_recipe_refuses_changed_algorithm_before_resume(key,value):
    from core.training.arch.moss_image import MossImageArchHandler
    own=SimpleNamespace(config={},optimizer_schedule_free=True)
    saved=sf.recipe(own)
    setattr(own,key,value)
    current=sf.recipe(own)
    with pytest.raises(ValueError,match='Schedule-Free policy'):
        MossImageArchHandler().validate_training_runtime_recipe(own,{'schedule_free':saved},None if current is None else {'schedule_free':current})


def test_legacy_active_policy_refuses_and_inactive_recipe_stays_absent():
    from core.training.arch.moss_image import MossImageArchHandler
    own=SimpleNamespace(config={},optimizer_schedule_free=True)
    with pytest.raises(ValueError,match='Schedule-Free policy'):
        MossImageArchHandler().validate_training_runtime_recipe(own,None,{'schedule_free':sf.recipe(own)})
    own.optimizer_schedule_free=False
    assert sf.recipe(own) is None


@pytest.mark.parametrize('method',['full','lora','controlnet','relora'])
def test_config_ema_refuses_before_any_model_load(tmp_path,monkeypatch,method):
    from moss_image_loader_test import saved_components
    from moss_image_learning_rates_test import make_owner
    from core.models.moss_image import loader
    saved_components(tmp_path);called=[]
    def unexpected(*a,**kw):called.append(True);raise AssertionError('model loaded')
    monkeypatch.setattr(loader,'load_components',unexpected)
    with pytest.raises(ValueError,match='EMA'):
        make_owner(tmp_path,tmp_path/'run',method,extra=dict(optimizer='adamw8bit_ringbuffer',use_ema=True),
            constructor_options=dict(optimizer_schedule_free=True))
    assert not called

@pytest.mark.parametrize('radam',[False,True])
@pytest.mark.parametrize('reverse',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_group_averages_match_independent_fp64_trajectory(monkeypatch,radam,reverse,dtype):
    import math
    p=torch.nn.Parameter(torch.linspace(.1,.7,16,dtype=dtype));q=torch.nn.Parameter(torch.linspace(-.2,.3,16,dtype=dtype))
    named=[('fast',p,.04),('slow',q,.003)]
    if reverse:named.reverse()
    groups=[dict(params=[param],lr=lr) for _,param,lr in named]
    opt=optimizer(monkeypatch,groups,betas=(.7,.95),r=.3,weight_lr_power=1.4,use_radam=radam,
        warmup_steps=0 if radam else 3,eps=.001,weight_decay=.02)
    own=SimpleNamespace(optimizer=opt);sf.initialize(own);live_groups=opt.param_groups
    reference={name:dict(y=param.detach().double().clone(),z=param.detach().double().clone(),
        v=torch.zeros_like(param,dtype=torch.float64),lr_max=0.,weight_sum=0.) for name,param,_ in named}
    for k in range(12):
        for index,(name,param,base_lr) in enumerate(named):
            group=opt.param_groups[index]
            lr=base_lr*(0. if k==0 else 1. if k<6 else .2)
            group['lr']=lr
            # Each named component has its own sequence, independent of group order.
            phase=0. if name=='fast' else .8
            g=torch.sin(torch.arange(16,dtype=torch.float64)+k*.7+phase)
            param.grad=g.to(dtype)
            ref=reference[name]
            if radam:
                b2t=.95**(k+1);rho_inf=2/(1-.95)-1;rho=rho_inf-2*(k+1)*b2t/(1-b2t)
                multiplier=math.sqrt((rho-4)*(rho-2)*rho_inf/((rho_inf-4)*(rho_inf-2)*rho)) if rho>4 else 0.
            else:multiplier=min(1.,(k+1)/3.)
            scheduled=lr*multiplier
            ref['lr_max']=max(ref['lr_max'],scheduled)
            weight=(k+1)**.3*ref['lr_max']**1.4
            ref['weight_sum']+=weight
            c=weight/ref['weight_sum'] if ref['weight_sum'] else 0.
            ref['v']=.95*ref['v']+.05*g.square()
            normalized=g/((ref['v']/(1-.95**(k+1))).sqrt()+.001)+.02*ref['y']
            ref['y']=(1-c)*ref['y']+c*ref['z']+scheduled*(.7*(1-c)-1)*normalized
            ref['z']=ref['z']-scheduled*normalized
        opt.step()
        assert opt.step_count==opt.k==k+1 and opt.param_groups is live_groups
        for index,(name,param,_) in enumerate(named):
            ref=reference[name]
            torch.testing.assert_close(param.double(),ref['y'],atol=2e-7,rtol=3e-6)
            torch.testing.assert_close(opt.state[param]['z'].double(),ref['z'],atol=2e-7,rtol=3e-6)
            average=opt.param_groups[index][sf.GROUP_STATE]
            assert average['weight_sum']==pytest.approx(ref['weight_sum'],rel=1e-12)
            assert average['lr_max']==pytest.approx(ref['lr_max'],rel=1e-12)


@pytest.mark.parametrize('key,value',[
    ('group_missing',None),('group_invalid',{}),('group_nan',float('nan')),
    ('group_negative',-1.),('group_bool',True),('mode',False),('k',-1),('k',True),
    ('step_count',None),('step_count',True),('counters_disagree',4),('layout',None),
])
def test_corrupt_group_average_payload_refuses_before_restore(monkeypatch,key,value):
    own,p=owner(monkeypatch);own.optimizer_schedule_free=True;sf.initialize(own)
    p.grad=torch.ones_like(p);own.optimizer.step()
    payload=deepcopy(own.optimizer.state_dict());before=p.detach().clone()
    payload['_sushi_opt_class']=type(own.optimizer).__name__
    payload['_sushi_param_names']=[['dit.weight']]
    if key=='group_missing':payload['param_groups'][0].pop(sf.GROUP_STATE)
    elif key=='group_invalid':payload['param_groups'][0][sf.GROUP_STATE]=value
    elif key.startswith('group_'):payload['param_groups'][0][sf.GROUP_STATE]['weight_sum']=value
    elif key=='mode':payload['train_mode']=value
    elif key=='layout':payload['param_groups']=value
    elif key=='counters_disagree':payload['k']=value
    else:payload[key]=value
    with pytest.raises(ValueError,match='Schedule-Free'):sf.validate_payload(own,payload)
    assert torch.equal(before,p)


def test_closure_runs_once_for_multiple_groups(monkeypatch):
    p=torch.nn.Parameter(torch.ones(3));q=torch.nn.Parameter(torch.ones(2))
    opt=optimizer(monkeypatch,[dict(params=[p]),dict(params=[q])]);sf.initialize(SimpleNamespace(optimizer=opt))
    calls=[]
    def closure():
        calls.append(True);opt.zero_grad();loss=p.square().sum()+q.square().sum();loss.backward();return loss
    loss=opt.step(closure)
    assert len(calls)==1 and float(loss)==5. and opt.k==1 and len(opt.param_groups)==2


@pytest.mark.parametrize('damage',['names','class','betas','eps','schedule_free','stochastic_rounding','use_8bit'])
def test_restore_binds_named_owners_and_group_algorithm(monkeypatch,damage):
    own,p=owner(monkeypatch);own.optimizer_schedule_free=True;sf.initialize(own)
    p.grad=torch.ones_like(p);own.optimizer.step()
    payload=deepcopy(own.optimizer.state_dict())
    payload['_sushi_opt_class']=type(own.optimizer).__name__
    payload['_sushi_param_names']=[['dit.weight']]
    sf.validate_payload(own,payload)
    if damage=='names':payload['_sushi_param_names']=[['another.weight']]
    elif damage=='class':payload['_sushi_opt_class']='AdamW'
    else:payload['param_groups'][0][damage]=None
    with pytest.raises(ValueError,match='Schedule-Free'):sf.validate_payload(own,payload)
