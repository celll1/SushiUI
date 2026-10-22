"""Validate pending gradients/scaler completely before live mutation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from core.training.occurrence_checkpoint import save_pending,restore_pending,validate_pending


def owner(folder,parameters=None):
    folder.mkdir(parents=True,exist_ok=True)
    params=parameters or {'controlnet.weight':torch.nn.Parameter(torch.tensor([1.,2.])),
                          'text_encoder.weight':torch.nn.Parameter(torch.tensor([3.,4.]))}
    optimizer=torch.optim.AdamW(params.values(),lr=.01)
    scaler=torch.amp.GradScaler('cpu',init_scale=8.,growth_interval=2)
    actual=SimpleNamespace(output_dir=folder,run_name='run',_concept_multiplier_active=True,
                           _grad_accum_steps=3,grad_scaler=scaler,use_grad_scaler=True,is_iris_3b=True)
    actual._build_ema_param_name_map=lambda:{id(p):name for name,p in params.items()}
    return actual,params,optimizer


def accumulate(actual,params,coefficient):
    actual.grad_scaler.scale(sum(p.square().sum()*coefficient/3 for p in params.values())).backward()


def step(actual,optimizer):
    actual.grad_scaler.step(optimizer);actual.grad_scaler.update();optimizer.zero_grad(set_to_none=True)


def test_real_cpu_scaler_gradients_next_update_and_source_binding(tmp_path):
    actual,params,optimizer=owner(tmp_path/'source')
    accumulate(actual,params,1.)
    reference=save_pending(actual,[optimizer],2)
    file=actual.output_dir/reference['file']
    original=torch.load(file,map_location='cpu',weights_only=True)
    assert original['scaler']['scale']==8.
    target,restored,resume_optimizer=owner(tmp_path/'destination',
        {name:torch.nn.Parameter(p.detach().clone()) for name,p in params.items()})
    target._loaded_checkpoint_path=str(actual.output_dir/'run_step_000002.safetensors')
    shadow=deepcopy(original)
    for gradient in shadow['gradients'].values():gradient.zero_()
    torch.save(shadow,target.output_dir/reference['file'])
    restore_pending(target,[resume_optimizer],reference)
    for name,p in params.items():torch.testing.assert_close(restored[name].grad,p.grad,rtol=0,atol=0)
    assert target.grad_scaler.state_dict()==actual.grad_scaler.state_dict()
    for coefficient in (2.,3.):
        accumulate(actual,params,coefficient);accumulate(target,restored,coefficient)
    step(actual,optimizer);step(target,resume_optimizer)
    for name,p in params.items():torch.testing.assert_close(restored[name],p,rtol=0,atol=0)
    assert target.grad_scaler.state_dict()==actual.grad_scaler.state_dict()


@pytest.mark.parametrize('fault',['version','step','gas','shape','dtype','nan','unknown','count','scaler_nan','scaler_growth','scaler_counter','scaler_selection'])
def test_invalid_payload_never_changes_live_gradients_or_scaler(tmp_path,fault):
    actual,params,optimizer=owner(tmp_path/'source')
    accumulate(actual,params,1.)
    reference=save_pending(actual,[optimizer],2);file=actual.output_dir/reference['file']
    saved=torch.load(file,map_location='cpu',weights_only=True)
    before={name:p.grad.clone() for name,p in params.items()};scaler=deepcopy(actual.grad_scaler.state_dict())
    name=next(iter(params))
    if fault=='version':saved['version']=True
    elif fault=='step':saved['step']+=1
    elif fault=='gas':saved['gas']+=1
    elif fault=='shape':saved['gradients'][name]=saved['gradients'][name][:1]
    elif fault=='dtype':saved['gradients'][name]=saved['gradients'][name].double()
    elif fault=='nan':saved['gradients'][name].fill_(float('nan'))
    elif fault=='unknown':saved['gradients']['not_owned']=saved['gradients'].pop(name)
    elif fault=='count':reference['parameter_count']+=1
    elif fault=='scaler_nan':saved['scaler']['scale']=float('nan')
    elif fault=='scaler_growth':saved['scaler']['growth_factor']=1.
    elif fault=='scaler_counter':saved['scaler']['_growth_tracker']=True
    else:actual.use_grad_scaler=False
    torch.save(saved,file);reference['size']=file.stat().st_size
    with pytest.raises(ValueError):restore_pending(actual,[optimizer],reference)
    for name,p in params.items():torch.testing.assert_close(p.grad,before[name],rtol=0,atol=0)
    assert actual.grad_scaler.state_dict()==scaler


@pytest.mark.parametrize('exit_mode',['normal','close','error'])
def test_occurrence_outer_rng_capture_and_owner_cleanup(exit_mode):
    import random
    from core.training.sample_occurrence import occurrence_batches
    before=torch.get_rng_state().clone();python=random.getstate()
    previous=object();actual=SimpleNamespace(_occurrence_outer_rng=previous)
    batch=[({'_sample_occurrence':{'source':['dataset','image'],'epoch':0,'seed':17,'index':1}},None)]
    stream=occurrence_batches([batch],'cpu',rng_owner=actual)
    try:
        assert next(stream)==batch
        torch.testing.assert_close(actual._occurrence_outer_rng['cpu'],before,rtol=0,atol=0)
        assert actual._occurrence_outer_rng['python']==python
        torch.rand(7);random.random()
        if exit_mode=='normal':
            with pytest.raises(StopIteration):next(stream)
        elif exit_mode=='error':
            with pytest.raises(ValueError,match='Injected'):stream.throw(ValueError('Injected scope failure'))
        else:stream.close()
    finally:stream.close()
    torch.testing.assert_close(torch.get_rng_state(),before,rtol=0,atol=0)
    assert random.getstate()==python and actual._occurrence_outer_rng is previous
