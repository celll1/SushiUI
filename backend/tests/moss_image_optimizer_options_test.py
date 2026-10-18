"""Independent CPU equations for MOSS AdamW and global gradient clipping."""
from types import SimpleNamespace
import math
import pytest
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from core.models.moss_image.optimizer_options import KEYS,validate

CUSTOM=dict(optimizer_beta1=.65,optimizer_beta2=.85,optimizer_epsilon=.03,optimizer_weight_decay=.17)


@pytest.mark.parametrize('key',KEYS)
@pytest.mark.parametrize('value',[True,float('nan'),float('inf'),-.01,'0.2'])
def test_hyperparameters_refuse_invalid_values_before_loading(key,value):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match=key):preflight_training({key:value},method='lora')


@pytest.mark.parametrize('key',KEYS[:2])
def test_beta_upper_bound_is_open(key):
    with pytest.raises(ValueError,match=key):validate({key:1.})


def test_null_resolves_to_ssot_and_zero_is_valid():
    from core.training.base_trainer import BaseTrainer
    owner=SimpleNamespace(**{key:None for key in KEYS})
    validate(vars(owner))
    assert BaseTrainer._resolved_optimizer_hyperparameters(owner)==dict(
        beta1=D['optimizer_beta1'],beta2=D['optimizer_beta2'],eps=D['optimizer_epsilon'],weight_decay=D['optimizer_weight_decay'])
    validate(dict.fromkeys(KEYS,0.))


def numerical_oracles(monkeypatch,configured):
    from core.training.base_trainer import BaseTrainer
    original_step=torch.optim.AdamW.step;original_clip=BaseTrainer._clip_global_grad_norm
    reports=dict(updates=0,clipped=0)
    def step(optimizer,*args,**kwargs):
        expected=[]
        for group in optimizer.param_groups:
            assert group['betas']==(configured['optimizer_beta1'],configured['optimizer_beta2'])
            assert group['eps']==configured['optimizer_epsilon'] and group['weight_decay']==configured['optimizer_weight_decay']
            b1,b2=group['betas'];lr=float(group['lr'])
            for p in group['params']:
                if p.grad is None:continue
                g=p.grad.detach().double();state=optimizer.state.get(p,{})
                m=state['exp_avg'].detach().double() if 'exp_avg' in state else torch.zeros_like(g)
                v=state['exp_avg_sq'].detach().double() if 'exp_avg_sq' in state else torch.zeros_like(g)
                t=int(state.get('step',0))+1
                m=b1*m+(1-b1)*g;v=b2*v+(1-b2)*g.square()
                next_weight=p.detach().double()*(1-lr*group['weight_decay'])-lr*(m/(1-b1**t))/((v/(1-b2**t)).sqrt()+group['eps'])
                expected.append((p,next_weight,m,v))
        result=original_step(optimizer,*args,**kwargs)
        assert expected
        for p,w,m,v in expected:
            torch.testing.assert_close(p.double(),w,atol=2e-7,rtol=2e-6)
            torch.testing.assert_close(optimizer.state[p]['exp_avg'].double(),m,atol=1e-8,rtol=2e-6)
            torch.testing.assert_close(optimizer.state[p]['exp_avg_sq'].double(),v,atol=1e-8,rtol=2e-6)
        reports['updates']+=1
        return result
    def clip(owner,bound):
        params={id(p):p for group in owner.optimizer.param_groups for p in group['params'] if p.grad is not None}
        raw={key:p.grad.detach().clone() for key,p in params.items()}
        norm=math.sqrt(sum(float(g.double().square().sum()) for g in raw.values()))
        scale=min(1.,bound/(norm+1e-6))
        result=original_clip(owner,bound)
        for key,p in params.items():torch.testing.assert_close(p.grad,raw[key]*scale,atol=1e-8,rtol=2e-5)
        reports['clipped']+=int(scale<1.)
        return result
    monkeypatch.setattr(torch.optim.AdamW,'step',step)
    monkeypatch.setattr(BaseTrainer,'_clip_global_grad_norm',clip)
    return reports


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('bound',[0.,.0001,1.])
@pytest.mark.parametrize('custom',[False,True])
def test_actual_hyperparameters_clipping_and_pending_resume(tmp_path,monkeypatch,method,bound,custom):
    from moss_image_mnt_sampling_test import run_case
    from moss_image_learning_rates_test import make_owner
    import moss_image_learning_rates_test as helpers
    from core.training.base_trainer import BaseTrainer
    configured=CUSTOM if custom else {key:D[key] for key in KEYS}
    reports=numerical_oracles(monkeypatch,configured)
    def owner(*args,**kwargs):
        kwargs['constructor_options']=configured
        return make_owner(*args,**kwargs)
    monkeypatch.setattr(helpers,'make_owner',owner)
    original=BaseTrainer.train
    def train(owner,*args,**kwargs):
        kwargs['max_grad_norm']=bound
        return original(owner,*args,**kwargs)
    monkeypatch.setattr(BaseTrainer,'train',train)
    run_case(tmp_path,monkeypatch,method,'independent',True)
    assert reports['updates']==9
    if bound==.0001:assert reports['clipped']>0
    if bound==0:assert reports['clipped']==0


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('error',[ValueError,ImportError])
def test_optimizer_construction_failure_never_silently_substitutes_adamw(tmp_path,monkeypatch,method,error):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from core.training.optimizer_factory import OptimizerFactory
    source(tmp_path,'native');owner=make_owner(tmp_path,tmp_path/'run',method)
    def failed(**kwargs):raise error('fixture dependency or unsupported configuration')
    monkeypatch.setattr(OptimizerFactory,'create_optimizer',failed)
    with pytest.raises(ValueError,match='refusing an implicit AdamW fallback'):
        owner.setup_optimizer('adamw','constant',4)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('key',KEYS)
def test_effective_constructor_value_is_checked_before_components_load(tmp_path,monkeypatch,key):
    from moss_image_loader_test import saved_components
    from moss_image_learning_rates_test import make_owner
    from core.models.moss_image import loader
    saved_components(tmp_path);calls=[]
    def unexpected(*args,**kwargs):calls.append(True);raise AssertionError('component loading reached')
    monkeypatch.setattr(loader,'load_components',unexpected)
    with pytest.raises(ValueError,match=key):
        make_owner(tmp_path,tmp_path/'run','lora',extra={key:D[key]},constructor_options={key:float('nan')})
    assert not calls


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_api_yaml_worker_preserves_optimizer_hyperparameters(tmp_path,monkeypatch,method):
    from core.training.base_trainer import BaseTrainer
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    original=BaseTrainer._resolved_optimizer_hyperparameters;captured=[]
    def record(owner):
        result=original(owner);captured.append(result);return result
    monkeypatch.setattr(BaseTrainer,'_resolved_optimizer_hyperparameters',record)
    test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'priority',extra_options=CUSTOM)
    expected=dict(beta1=CUSTOM['optimizer_beta1'],beta2=CUSTOM['optimizer_beta2'],eps=CUSTOM['optimizer_epsilon'],weight_decay=CUSTOM['optimizer_weight_decay'])
    assert captured and all(value==expected for value in captured)


def test_api_defaults_use_ssot_while_explicit_null_remains_inherited():
    from api.routes import TrainingRunCreateRequest
    for key in KEYS:
        assert TrainingRunCreateRequest.model_fields[key].default==D[key]
        assert TrainingRunCreateRequest.model_fields[key].annotation is not float
