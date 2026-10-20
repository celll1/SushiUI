"""Adafactor source moments must be complete before resetting or relocating them."""
import pytest
import torch
from core.training.base_trainer import BaseTrainer


def factored(shape,implementation):
    row_shape=shape[:-1];col_shape=shape[:-2]+shape[-1:]
    if implementation=='torch':
        row_shape+=(1,);col_shape=shape[:-2]+(1,shape[-1])
    keys=('row_var','col_var') if implementation=='torch' else ('exp_avg_sq_row','exp_avg_sq_col')
    return {keys[0]:torch.ones(row_shape),keys[1]:torch.ones(col_shape),'step':3,'RMS':torch.tensor(.1)},keys


@pytest.mark.parametrize('implementation',['transformers','torch'])
@pytest.mark.parametrize('shape',[(4,5),(3,4,5),(1,5),(3,1,1)])
@pytest.mark.parametrize('first_moment',[False,True])
def test_complete_factorized_state_fits(shape,implementation,first_moment):
    entry,_=factored(shape,implementation)
    if first_moment:entry['exp_avg']=torch.zeros(shape)
    assert BaseTrainer._optimizer_state_entry_fits_param(entry,torch.empty(shape,device='meta'))


@pytest.mark.parametrize('implementation',['transformers','torch'])
@pytest.mark.parametrize('damage',['missing_row','missing_col','bad_row','bad_col','bad_average','non_tensor_average','vector'])
def test_incomplete_or_malformed_factorized_state_refuses(implementation,damage):
    shape=(5,) if damage=='vector' else (4,5)
    entry,keys=factored(shape,implementation)
    if damage=='missing_row':entry.pop(keys[0])
    elif damage=='missing_col':entry.pop(keys[1])
    elif damage=='bad_row':entry[keys[0]]=torch.ones(7)
    elif damage=='bad_col':entry[keys[1]]=torch.ones(7)
    elif damage=='bad_average':entry['exp_avg']=torch.ones(2)
    elif damage=='non_tensor_average':entry['exp_avg']='invalid'
    assert not BaseTrainer._optimizer_state_entry_fits_param(entry,torch.empty(shape,device='meta'))


@pytest.mark.parametrize('implementation,beta1',[('transformers',None),('transformers',.9),('torch',None)])
@pytest.mark.parametrize('shape',[(5,),(4,5),(2,4,5)])
def test_real_adafactor_state_fits(shape,implementation,beta1):
    p=torch.nn.Parameter(torch.ones(shape))
    if implementation=='transformers':
        from transformers.optimization import Adafactor
        opt=Adafactor([p],lr=.01,relative_step=False,scale_parameter=False,beta1=beta1)
    else:opt=torch.optim.Adafactor([p],lr=.01)
    for _ in range(3):
        p.grad=torch.full_like(p,.3);opt.step();opt.zero_grad(set_to_none=True)
    assert opt.state[p]
    assert BaseTrainer._optimizer_state_entry_fits_param(opt.state[p],p)


@pytest.mark.parametrize('key',['exp_avg','exp_avg_sq','max_exp_avg_sq','momentum_buffer','variance'])
@pytest.mark.parametrize('damage',[None,'wrong_size','not_tensor'])
def test_each_named_full_moment_must_fit_even_when_another_fits(key,damage):
    shape=(4,5);entry={'exp_avg':torch.ones(shape),'exp_avg_sq':torch.ones(shape),'step':3}
    entry[key]=torch.ones(7) if damage=='wrong_size' else 'invalid' if damage=='not_tensor' else torch.ones(shape)
    assert BaseTrainer._optimizer_state_entry_fits_param(entry,torch.empty(shape,device='meta'))==(damage is None)
