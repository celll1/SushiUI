"""Seeded inactive owners retain target policy and failed preparation is atomic."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.training.base_trainer import BaseTrainer
from core.training.local_refiner import prepare_optimizer_states
from core.models.moss_image.optimizer_warmstart import parked_plan,options
from core.models.moss_image.relora import tensor_digest
from moss_image_native_io_training_test import compare_state


def optimizer(kind,params,decay):
    if kind=='AdamW':return torch.optim.AdamW(params,lr=.001,weight_decay=decay)
    from transformers.optimization import Adafactor
    return Adafactor(params,lr=.001,weight_decay=decay,scale_parameter=False,relative_step=False,warmup_init=False)


def fixture(kind):
    model=torch.nn.Module();model.body=torch.nn.Parameter(torch.arange(6,dtype=torch.float32).reshape(2,3)/10)
    model.latent_detail_refiner=torch.nn.Linear(2,2)
    source=optimizer(kind,[model.body],.017);model.body.grad=torch.full_like(model.body,.1);source.step();source.zero_grad(set_to_none=True)
    target=optimizer(kind,[dict(params=list(model.latent_detail_refiner.parameters()),weight_decay=.09,component='unet')],.031)
    mapping={id(p):'transformer.'+key for key,p in model.named_parameters()}
    trainer=SimpleNamespace(transformer=model,_build_ema_param_name_map=lambda:mapping,
        local_refiner_parameter_recipe=[dict(component='unet',names=['body'])],
        _optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param)
    seed=dict(algorithm=kind,entries={'transformer.body':dict(options=options(kind,source.param_groups[0]),
        shape=list(model.body.shape),state=deepcopy(source.state[model.body]),hashes={str(model.body.dtype):tensor_digest(model.body)})})
    return trainer,target,seed,mapping


@pytest.mark.parametrize('kind',['AdamW','Adafactor'])
def test_parked_seed_records_target_default_decay_not_active_override(kind):
    trainer,target,seed,mapping=fixture(kind);before=deepcopy(seed)
    plan,count=parked_plan(trainer,seed,[target],mapping)
    assert count==1 and plan['entries']['transformer.body']['group']['weight_decay']==.031
    compare_state(seed,before)


@pytest.mark.parametrize('kind',['AdamW','Adafactor'])
@pytest.mark.parametrize('operation',['match','legacy','changed_decay','late_policy_error'])
def test_joint_preparation_keeps_state_and_policy_or_preserves_original_plan(kind,operation):
    trainer,active,seed,mapping=fixture(kind);plan,_=parked_plan(trainer,seed,[active],mapping)
    if operation=='legacy':plan['entries']['transformer.body']['group'].pop('weight_decay',None)
    trainer._local_refiner_parked=deepcopy(plan)
    saved=active.state_dict();saved['_sushi_opt_class']=kind
    saved['_sushi_param_names']=[[mapping[id(p)] for p in group['params']] for group in active.param_groups]
    live=optimizer(kind,[dict(params=[trainer.transformer.body],component='unet'),
        dict(params=list(trainer.transformer.latent_detail_refiner.parameters()),weight_decay=.09,component='unet')],
        .21 if operation=='changed_decay' else .031)
    if operation=='late_policy_error':
        key='betas' if kind=='AdamW' else 'eps';saved['param_groups'][0][key]=(.8,.9)
    before=deepcopy(trainer._local_refiner_parked);untouched=deepcopy(live.state_dict())
    if operation in ('match','legacy'):
        prepared=prepare_optimizer_states(trainer,[live],[saved],parked=plan)
        live.load_state_dict(prepared[0])
        compare_state(live.state[trainer.transformer.body],seed['entries']['transformer.body']['state'])
        assert not trainer._local_refiner_parked['entries']
    else:
        with pytest.raises(ValueError,match='group setting'):prepare_optimizer_states(trainer,[live],[saved],parked=plan)
        compare_state(trainer._local_refiner_parked,before);compare_state(live.state_dict(),untouched)
    assert not torch.cuda.is_initialized()
