"""CPU gates for scoped CNN epsilon, precision and named continuation."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.training.multiscale_optimizer import KEY, split_epsilon_groups


def fixture(value=1e-12,arch='anima'):
    model=nn.Module()
    model.backbone=nn.Linear(4,4)
    model.rewiring_multiscale=nn.Sequential(nn.LayerNorm(4),nn.Linear(4,4))
    trainer=SimpleNamespace(config={KEY:value},transformer=model,trains_base_weights=True,
                            is_anima=arch=='anima',is_moss_image=arch=='moss_image',blocks_to_swap=0,
                            num_optimizer_groups=0,device=torch.device('cpu'),log_prefix='[test]')
    groups=[dict(params=list(model.parameters()),lr=7.5e-7,eps=1e-8,weight_decay=.01,name='base',component='unet')]
    return trainer,groups


def test_default_is_same_object_with_no_attribute_requirements():
    groups=[{'params':[]}]
    assert split_epsilon_groups(SimpleNamespace(config={}),groups,'unknown') is groups
    assert split_epsilon_groups(SimpleNamespace(config={KEY:None}),groups,'unknown') is groups


@pytest.mark.parametrize('arch',['anima','moss_image'])
def test_split_has_exact_ownership_and_keeps_non_target_hyperparameters(arch):
    trainer,groups=fixture(arch=arch)
    original=list(groups[0]['params'])
    result=split_epsilon_groups(trainer,groups,'adamw')
    assert [g['name'] for g in result]==['base','base_multiscale']
    assert result[0]['eps']==1e-8 and result[1]['eps']==1e-12
    assert groups[0]['params']==original and groups[0]['eps']==1e-8
    target={id(p) for p in trainer.transformer.rewiring_multiscale.parameters()}
    assert {id(p) for p in result[1]['params']}==target
    assert len({id(p) for g in result for p in g['params']})==len(original)
    assert all(g['lr']==7.5e-7 and g['weight_decay']==.01 and g['component']=='unet' for g in result)


@pytest.mark.parametrize('value',[True,False,0,-1,float('nan'),float('inf'),'1e-12'])
def test_bad_values_refused(value):
    trainer,groups=fixture(value)
    with pytest.raises(ValueError,match='finite positive'):
        split_epsilon_groups(trainer,groups,'adamw')


@pytest.mark.parametrize('attribute,value',[('trains_base_weights',False),('is_anima',False),
    ('blocks_to_swap',1),('num_optimizer_groups',2)])
def test_unsupported_training_modes_refused(attribute,value):
    trainer,groups=fixture()
    setattr(trainer,attribute,value)
    with pytest.raises(ValueError):split_epsilon_groups(trainer,groups,'adamw')


@pytest.mark.parametrize('name',['lion8bit','adafactor','adamw8bit_ringbuffer','paged_adamw8bit'])
def test_other_optimizers_refused(name):
    trainer,groups=fixture()
    with pytest.raises(ValueError,match='ordinary'):split_epsilon_groups(trainer,groups,name)


def test_dtype_frozen_missing_and_duplicate_ownership_refused():
    trainer,groups=fixture()
    trainer.transformer.rewiring_multiscale.to(torch.bfloat16)
    with pytest.raises(ValueError,match='FP32'):split_epsilon_groups(trainer,groups,'adamw')
    trainer.transformer.rewiring_multiscale.float().requires_grad_(False)
    with pytest.raises(ValueError,match='trainable'):split_epsilon_groups(trainer,groups,'adamw')
    trainer.transformer.rewiring_multiscale.requires_grad_(True)
    with pytest.raises(ValueError,match='missing'):split_epsilon_groups(trainer,[dict(groups[0],params=[])],'adamw')
    with pytest.raises(ValueError,match='duplicate'):split_epsilon_groups(trainer,groups+groups,'adamw')


def test_actual_small_gradient_updates_norm_scales_only_when_epsilon_allows():
    outcomes=[]
    for eps in (None,1e-12):
        trainer,groups=fixture(eps)
        optimizer=torch.optim.AdamW(split_epsilon_groups(trainer,groups,'adamw'))
        norm=trainer.transformer.rewiring_multiscale[0].weight
        for _ in range(8):
            norm.grad=torch.full_like(norm,1e-11)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        outcomes.append(norm.detach().clone())
    assert torch.equal(outcomes[0],torch.ones(4))
    assert torch.all(outcomes[1]<1)
    assert torch.isfinite(outcomes[1]).all()


def test_zero_output_branch_blocks_upstream_gradients_at_initialization():
    from core.rewiring.multiscale import FineResNet
    torch.manual_seed(185)
    model=FineResNet(8,4)
    fine=torch.randn(1,4,8,8)
    coarse=torch.randn(1,8,4,4)
    condition=torch.randn(1,8)
    model(fine,coarse,condition).square().mean().backward()
    assert not torch.count_nonzero(model.conv1.weight.grad)
    assert torch.count_nonzero(model.conv2.weight.grad)
    model.zero_grad()
    with torch.no_grad():model.conv2.weight.normal_(0,1e-3)
    model(fine,coarse,condition).square().mean().backward()
    assert torch.count_nonzero(model.conv1.weight.grad)
    assert torch.count_nonzero(model.condition.weight.grad)


def named_trainer(trainer):
    from core.training.base_trainer import BaseTrainer
    trainer._build_ema_param_name_map=lambda:{id(p):'transformer.'+n for n,p in trainer.transformer.named_parameters()}
    trainer._optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param
    trainer._load_optimizer_state_by_parameter_name=BaseTrainer._load_optimizer_state_by_parameter_name.__get__(trainer)
    return trainer


def named_save(optimizer,trainer):
    data=copy.deepcopy(optimizer.state_dict())
    names=trainer._build_ema_param_name_map()
    data['_sushi_param_names']=[[names[id(p)] for p in g['params']] for g in optimizer.param_groups]
    data['_sushi_opt_class']='AdamW'
    return data


@pytest.mark.parametrize('source_eps,target_eps',[(None,1e-12),(1e-12,1e-10),(1e-12,None)])
def test_named_resume_keeps_all_moments_and_live_epsilon(source_eps,target_eps):
    from core.training.base_trainer import BaseTrainer
    trainer,groups=fixture(source_eps)
    named_trainer(trainer)
    first=torch.optim.AdamW(split_epsilon_groups(trainer,groups,'adamw'))
    for i,p in enumerate(trainer.transformer.parameters()):p.grad=torch.full_like(p,(i+1)*1e-7)
    first.step()
    saved=named_save(first,trainer)
    trainer.config[KEY]=target_eps
    second=torch.optim.AdamW(split_epsilon_groups(trainer,groups,'adamw'))
    assert BaseTrainer._load_one_optimizer_state(trainer,second,saved,'named.pt')
    assert len(second.state)==len(list(trainer.transformer.parameters()))
    for p in trainer.transformer.parameters():
        torch.testing.assert_close(second.state[p]['exp_avg'],first.state[p]['exp_avg'],rtol=0,atol=0)
        torch.testing.assert_close(second.state[p]['exp_avg_sq'],first.state[p]['exp_avg_sq'],rtol=0,atol=0)
    assert not trainer._optimizer_state_partially_fresh
    assert all(g['eps']==(target_eps if g['name'].endswith('_multiscale') else 1e-8) for g in second.param_groups)


def test_unnamed_resume_refused():
    from core.training.base_trainer import BaseTrainer
    trainer,groups=fixture()
    named_trainer(trainer)
    optimizer=torch.optim.AdamW(split_epsilon_groups(trainer,groups,'adamw'))
    with pytest.raises(ValueError,match='requires named'):
        BaseTrainer._load_one_optimizer_state(trainer,optimizer,optimizer.state_dict(),'unnamed.pt')


def test_yaml_omits_default_and_round_trips_override():
    from core.training.training_config import TrainingConfigGenerator as C
    common=dict(run_name='cnn-eps',base_model_path='base.safetensors',output_dir='output',dataset_path='data')
    for value in (None,1e-12):
        text=C.generate_full_finetune_config(dict(total_steps=2,**{KEY:value}),**common)
        train=yaml.safe_load(text)['config']['process'][0]['train']
        assert (KEY not in train) if value is None else train[KEY]==value


@pytest.mark.parametrize('value',[0,-1,float('nan'),float('inf'),True,'1e-12'])
def test_public_request_rejects_invalid_numeric_override(value):
    from api.routes import TrainingRunCreateRequest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        TrainingRunCreateRequest(training_method='full_finetune',base_model_path='base.safetensors',
                                 **{KEY:value})


def test_public_default_and_schema_contract():
    from api.routes import TrainingRunCreateRequest
    from api.param_defaults import TRAINING_DEFAULTS
    default=TrainingRunCreateRequest.model_fields[KEY].default
    assert default is TRAINING_DEFAULTS[KEY] is None
    spec=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    schema=spec['components']['schemas']['TrainingRunCreateRequest']['properties'][KEY]
    assert schema['default'] is None and schema['nullable'] and schema['minimum']>0
    parsed=TrainingRunCreateRequest(training_method='full_finetune',base_model_path='base.safetensors',**{KEY:1e-12})
    assert parsed.model_dump()[KEY]==1e-12


@pytest.mark.parametrize('malformed',[False,True])
def test_named_cnn_moment_loss_refused_instead_of_reset(malformed):
    from core.training.base_trainer import BaseTrainer
    trainer,groups=fixture(None)
    named_trainer(trainer)
    first=torch.optim.AdamW(groups)
    for p in trainer.transformer.parameters():p.grad=torch.full_like(p,1e-10)
    first.step()
    payload=named_save(first,trainer)
    if malformed:
        payload['_sushi_param_names'][0].append('bad.extra.name')
    else:
        payload['state'].pop(max(payload['state']))
    trainer.config[KEY]=1e-12
    second=torch.optim.AdamW(split_epsilon_groups(trainer,groups,'adamw'))
    with pytest.raises(RuntimeError,match='refuses an optimizer reset'):
        BaseTrainer._load_one_optimizer_state(trainer,second,payload,'missing-state.pt')


@pytest.mark.parametrize('corrupt',[False,True])
def test_missing_or_corrupt_optimizer_file_refused(tmp_path,corrupt):
    from core.training.base_trainer import BaseTrainer,OptimizerStateFileUnreadable
    trainer,groups=fixture()
    trainer.optimizer=torch.optim.AdamW(split_epsilon_groups(trainer,groups,'adamw'))
    trainer.run_name='numeric-test'
    trainer._resume_sidecar_path=lambda step,suffix:tmp_path/f'checkpoint_{step}{suffix}'
    if corrupt:trainer._resume_sidecar_path(62000,'_optimizer.pt').write_bytes(b'not an optimizer')
    with pytest.raises(OptimizerStateFileUnreadable):BaseTrainer.load_optimizer_state(trainer,62000)


@pytest.mark.parametrize('value',[1e-300,1e300])
def test_kernel_epsilon_underflow_and_overflow_refused(value):
    from api.routes import TrainingRunCreateRequest
    from pydantic import ValidationError
    trainer,groups=fixture(value)
    with pytest.raises(ValueError,match='normal FP32'):split_epsilon_groups(trainer,groups,'adamw')
    with pytest.raises(ValidationError):
        TrainingRunCreateRequest(training_method='full_finetune',base_model_path='base.safetensors',**{KEY:value})


@pytest.mark.parametrize('failure',['class','moment'])
def test_incompatible_or_incomplete_moments_refused_before_conversion(failure):
    from core.training.base_trainer import BaseTrainer
    trainer,groups=fixture()
    named_trainer(trainer)
    optimizer=torch.optim.AdamW(split_epsilon_groups(trainer,groups,'adamw'))
    for p in trainer.transformer.parameters():p.grad=torch.full_like(p,1e-10)
    optimizer.step()
    payload=named_save(optimizer,trainer)
    if failure=='class':payload['_sushi_opt_class']='Lion8bit'
    else:next(iter(payload['state'].values())).pop('exp_avg_sq')
    with pytest.raises(ValueError,match='same saved optimizer class|complete named optimizer moments'):
        BaseTrainer._load_one_optimizer_state(trainer,optimizer,payload,'incompatible.pt')
