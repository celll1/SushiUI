"""New/reset/sparse owners need their own AdamW bias-correction age."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.training.optimizers import adamw8bit_ringbuffer as rb


def optimizer(monkeypatch,parameters):
    monkeypatch.setattr(rb,'get_extension',lambda:SimpleNamespace())
    return rb.AdamW8bit_RingBuffer([dict(params=[p],lr=.0027*(i+1)) for i,p in enumerate(parameters)],
        betas=(.81,.94),eps=1e-6,weight_decay=.023,use_8bit=False)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('operation',['late','reset','sparse','resume','legacy','empty','zero'])
def test_parameter_ages_and_updates_match_independent_adamw(tmp_path,monkeypatch,dtype,operation):
    parameters=[torch.nn.Parameter(torch.linspace(-.7,.8,6).reshape(2,3).to(dtype)) for _ in range(2)]
    opt=optimizer(monkeypatch,parameters)
    expected=[dict(weight=p.detach().double().clone(),m=torch.zeros_like(p,dtype=torch.float64),v=torch.zeros_like(p,dtype=torch.float64),age=0) for p in parameters]
    for tick in range(1,7):
        if tick==4 and operation=='reset':
            opt.state[parameters[1]].clear();expected[1].update(m=torch.zeros(2,3,dtype=torch.float64),v=torch.zeros(2,3,dtype=torch.float64),age=0)
        if tick==4 and operation in ('resume','legacy'):
            saved=deepcopy(opt.state_dict())
            if operation=='legacy':
                for row in saved['state'].values():row.pop('step',None)
            file=tmp_path/'optimizer.pt';torch.save(saved,file);saved=torch.load(file,weights_only=True)
            parameters=[torch.nn.Parameter(p.detach().clone()) for p in parameters]
            opt=optimizer(monkeypatch,parameters);opt.load_state_dict(saved)
        for index,(p,group,row) in enumerate(zip(parameters,opt.param_groups,expected)):
            skip=(operation=='late' and index==1 and tick<4 or operation=='sparse' and index==1 and tick in (2,4,5)
                or operation=='resume' and index==1 and tick==4 or operation=='legacy' and index==1 and tick==5
                or operation=='empty' and tick==3)
            if skip:p.grad=None;continue
            grad=(torch.linspace(-.2,.4,6).reshape(2,3)*(1+.13*tick)+.01*index).to(dtype)
            if operation=='zero' and index==1 and tick==4:grad.zero_()
            p.grad=grad
            g=grad.double();row['age']+=1
            row['m']=.81*row['m']+.19*g;row['v']=.94*row['v']+.06*g.square()
            row['weight']=row['weight']*(1-group['lr']*.023)-group['lr']*(row['m']/(1-.81**row['age']))/(torch.sqrt(row['v']/(1-.94**row['age']))+1e-6)
        opt.step();opt.zero_grad(set_to_none=True)
        assert opt.step_count==tick
        for p,row in zip(parameters,expected):
            torch.testing.assert_close(p.double(),row['weight'],rtol=2e-6 if dtype==torch.float32 else 1e-12,atol=2e-7 if dtype==torch.float32 else 1e-12)
            if row['age']:
                assert opt.state[p]['step']==row['age']
                torch.testing.assert_close(opt.state[p]['exp_avg'].double(),row['m'],rtol=2e-6,atol=2e-8)
                torch.testing.assert_close(opt.state[p]['exp_avg_sq'].double(),row['v'],rtol=2e-6,atol=2e-8)
            else:assert not opt.state.get(p)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('path',['standard','fused'])
@pytest.mark.parametrize('legacy',[False,True])
def test_packed_kernel_seam_receives_owner_age_without_cuda(path,legacy):
    from adamw8bit_ringbuffer_fused_step_test import _model,_optimizer,_AdamWMathExtension,_batches
    model=_model();ext=_AdamWMathExtension();opt=_optimizer(model,ext);opt.step_count=30
    parameters=list(model.parameters())
    if not legacy:
        for p,age in zip(parameters,(7,0)):opt.state[p]['step']=age
    if path=='fused':rb.patch_adamw8bit_ringbuffer(model,opt)
    model(_batches(1)[0]).square().mean().backward()
    if path=='standard':opt.step()
    expected=[31,31] if legacy else [8,1]
    assert sorted(ext.steps)==sorted(expected)
    assert [opt.state[p]['step'] for p in parameters]==expected
    assert opt.step_count==(31 if path=='standard' else 30)
    assert not torch.cuda.is_initialized()
