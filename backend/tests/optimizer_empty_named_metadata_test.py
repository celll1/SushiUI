"""Reset moments can be empty while the resumed optimizer clock is nonzero."""
from types import SimpleNamespace
import pytest
import torch
from core.training.base_trainer import BaseTrainer
from adamw8bit_ringbuffer_parameter_age_test import optimizer


@pytest.mark.parametrize('global_step',[1,17])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_empty_named_refiner_restore_keeps_global_metadata_and_fresh_ages(monkeypatch,global_step,dtype):
    model=torch.nn.Module();model.latent_detail_refiner=torch.nn.Linear(2,3).to(dtype)
    parameters=list(model.parameters());opt=optimizer(monkeypatch,parameters)
    names=[[f'transformer.{n}'] for n,_ in model.named_parameters()]
    payload=opt.state_dict()|dict(state={},step_count=global_step,_sushi_opt_class=type(opt).__name__,_sushi_param_names=names)
    trainer=SimpleNamespace(transformer=model,log_prefix='[empty clock]',
        _optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param)
    assert BaseTrainer._load_optimizer_state_by_parameter_name(trainer,opt,payload,names,names,'empty.pt')
    assert not opt.state and opt.step_count==global_step
    for p in parameters:p.grad=torch.ones_like(p)
    opt.step()
    assert opt.step_count==global_step+1
    assert all(opt.state[p]['step']==1 for p in parameters)
    assert not torch.cuda.is_initialized()
