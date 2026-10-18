"""MOSS advanced optimizer contracts and real CPU trainer setup."""
from types import SimpleNamespace
import pytest
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from core.models.moss_image.optimizer_options import ADVANCED_KEYS,validate_advanced

FLAGS=tuple(k for k in ADVANCED_KEYS if k not in ('optimizer_schedule_free_r','optimizer_schedule_free_weight_lr_power'))

@pytest.mark.parametrize('key',FLAGS)
@pytest.mark.parametrize('value',['false',1,[],float('nan')])
def test_yaml_boolean_types_are_not_truthiness_coerced(key,value):
    with pytest.raises(ValueError,match=key):validate_advanced({key:value})

@pytest.mark.parametrize('key',['optimizer_schedule_free_r','optimizer_schedule_free_weight_lr_power'])
@pytest.mark.parametrize('value',[True,'2',float('nan'),float('inf'),float('-inf')])
def test_schedule_exponents_must_be_finite_numbers(key,value):
    with pytest.raises(ValueError,match=key):validate_advanced({key:value})

@pytest.mark.parametrize('key',['optimizer_cautious','optimizer_schedule_free','optimizer_use_radam','optimizer_state_host_resident'])
@pytest.mark.parametrize('optimizer',['adamw','adafactor','adamw8bit','lion8bit'])
def test_enabled_ringbuffer_options_never_disappear(key,optimizer):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match=key):preflight_training(dict(optimizer=optimizer,**{key:True}),method='lora')

@pytest.mark.parametrize('optimizer',['adamw8bit_ringbuffer','lion8bit_ringbuffer'])
@pytest.mark.parametrize('key',['optimizer_cautious','optimizer_state_host_resident'])
def test_existing_ringbuffer_features_remain_accepted(optimizer,key):
    validate_advanced(dict(optimizer=optimizer,**{key:True}))

def test_schedule_free_adamw_accepts_finite_custom_exponents_and_host_state():
    validate_advanced(dict(optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True,
        optimizer_schedule_free_r=-.5,optimizer_schedule_free_weight_lr_power=1.7,optimizer_state_host_resident=True))

@pytest.mark.parametrize('extra,match',[
    (dict(optimizer='lion8bit_ringbuffer'),'optimizer_schedule_free'),
    (dict(optimizer='adamw8bit_ringbuffer',optimizer_cautious=True),'optimizer_cautious'),
])
def test_known_incompatible_schedule_free_modes_refuse(extra,match):
    with pytest.raises(ValueError,match=match):validate_advanced(dict(extra,optimizer_schedule_free=True))


def test_inactive_exponents_and_null_defaults_remain_serializable():
    validate_advanced({key:None for key in ADVANCED_KEYS})
    validate_advanced(dict(optimizer='adamw',optimizer_schedule_free_r=.3,optimizer_schedule_free_weight_lr_power=1.5))

@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('key',['optimizer_cautious','optimizer_schedule_free','optimizer_use_radam'])
def test_effective_constructor_options_refuse_before_loading(tmp_path,monkeypatch,method,key):
    from moss_image_learning_rates_test import make_owner
    from core.models.moss_image import loader
    from moss_image_loader_test import saved_components
    saved_components(tmp_path)
    calls=[]
    def unexpected(*a,**k):calls.append(True);raise AssertionError('loaded weights')
    monkeypatch.setattr(loader,'load_components',unexpected)
    with pytest.raises(ValueError,match=key):
        make_owner(tmp_path,tmp_path/'run',method,constructor_options={key:True})
    assert not calls

@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_late_optimizer_override_refuses_before_parameter_setup(tmp_path,monkeypatch,method):
    from moss_image_learning_rates_test import make_owner
    from moss_image_frozen_caption_relora_test import source
    source(tmp_path,'native')
    owner=make_owner(tmp_path,tmp_path/'run',method,extra=dict(optimizer='adamw8bit_ringbuffer'),
        constructor_options=dict(optimizer_cautious=True))
    def unexpected():raise AssertionError('parameter setup before contract')
    monkeypatch.setattr(owner,'setup_trainable_parameters',unexpected)
    with pytest.raises(ValueError,match='optimizer_cautious'):owner.setup_optimizer('adamw','constant',4)
    assert not torch.cuda.is_initialized()

@pytest.mark.parametrize('optimizer',['adamw8bit_ringbuffer','lion8bit_ringbuffer'])
def test_actual_trainer_ringbuffer_kwargs_retain_every_supported_flag(optimizer):
    from core.training.base_trainer import BaseTrainer
    values=dict(optimizer_cautious=True,optimizer_schedule_free=False,optimizer_schedule_free_r=.3,
        optimizer_schedule_free_weight_lr_power=1.7,optimizer_use_radam=False,optimizer_stochastic_rounding=False,
        optimizer_state_host_resident=False,optimizer_warmup_steps=0)
    owner=SimpleNamespace(config=dict(optimizer=optimizer),**values)
    from core.models.moss_image.optimizer_options import validate_trainer
    validate_trainer(owner,optimizer)
    result=BaseTrainer._ringbuffer_optimizer_kwargs(owner)
    assert result==dict(cautious=True,schedule_free=False,r=.3,weight_lr_power=1.7,
        use_radam=False,stochastic_rounding=False,warmup_steps=0)


def test_stochastic_rounding_signature_inherits_ssot_and_preserves_effective_default():
    import inspect
    from core.training.base_trainer import BaseTrainer
    from api.param_defaults import resolve_stochastic_rounding
    assert inspect.signature(BaseTrainer.__init__).parameters['optimizer_stochastic_rounding'].default is D['optimizer_stochastic_rounding']
    assert resolve_stochastic_rounding(None) is True
    assert resolve_stochastic_rounding(False) is False

@pytest.mark.parametrize('options,match',[
    (dict(optimizer_beta1=0.),'optimizer_beta1'),
    (dict(optimizer_schedule_free_weight_lr_power=-1.),'optimizer_schedule_free_weight_lr_power'),
])
def test_schedule_free_rejects_singular_evaluation_or_zero_lr_exponents(options,match):
    with pytest.raises(ValueError,match=match):
        validate_advanced(dict(options,optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True))

@pytest.mark.parametrize('method',['full','lora','controlnet'])
@pytest.mark.parametrize('enabled',[None,False,True])
def test_actual_moss_adafactor_owned_dtypes_use_selected_rounding(tmp_path,monkeypatch,method,enabled):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from core.training.optimizers import stochastic_rounding as sr
    source(tmp_path,'native')
    owner=make_owner(tmp_path,tmp_path/'run',method,extra=dict(optimizer='adafactor'),
        constructor_options=dict(weight_dtype='bf16',training_dtype='bf16',optimizer_stochastic_rounding=enabled))
    owner.setup_optimizer('adafactor','constant',4)
    params=[p for g in owner.optimizer.param_groups for p in g['params']]
    expected_dtype=torch.bfloat16 if method=='full' else torch.float32
    assert all(p.dtype==expected_dtype for p in params)
    for group in owner.optimizer.param_groups:group['lr']=.1
    calls=[];original=sr.copy_stochastic_bf16
    def copied(target,value):
        calls.append(target.shape)
        assert value.dtype==torch.float32 and target.dtype==torch.bfloat16
        return original(target,value)
    monkeypatch.setattr(sr,'copy_stochastic_bf16',copied)
    p=min(params,key=lambda p:p.numel())
    p.grad=torch.ones_like(p)
    p.data.fill_(1.)
    before=p.detach().clone()
    owner.optimizer.step()
    assert torch.isfinite(p).all() and not torch.equal(before,p)
    assert bool(calls)==(method=='full' and enabled is not False)
    assert p.dtype==expected_dtype and not torch.cuda.is_initialized()


@pytest.mark.parametrize('optimizer',['adamw','adamw8bit_ringbuffer','lion8bit_ringbuffer'])
def test_radam_requires_an_update_branch_that_consumes_it(optimizer):
    with pytest.raises(ValueError,match='optimizer_use_radam'):
        validate_advanced(dict(optimizer=optimizer,optimizer_use_radam=True))


def test_radam_is_accepted_in_adamw_schedule_free_branch():
    validate_advanced(dict(optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True,optimizer_use_radam=True))
