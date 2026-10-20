"""Known legacy checkpoint ages must anchor before an initial idle period."""
from copy import deepcopy
import pytest
import torch
from adamw8bit_ringbuffer_parameter_age_test import optimizer


@pytest.mark.parametrize('legacy',[False,True])
@pytest.mark.parametrize('idle',['other_owner','all_owners'])
def test_restored_legacy_age_does_not_follow_idle_global_steps(tmp_path,monkeypatch,legacy,idle):
    parameters=[torch.nn.Parameter(torch.ones(2,3,dtype=torch.float64)) for _ in range(2)]
    opt=optimizer(monkeypatch,parameters)
    for _ in range(2):
        for p in parameters:p.grad=torch.full_like(p,.2)
        opt.step();opt.zero_grad(set_to_none=True)
    payload=deepcopy(opt.state_dict())
    if legacy:
        for row in payload['state'].values():row.pop('step')
    path=tmp_path/'legacy.pt';torch.save(payload,path);payload=torch.load(path,weights_only=True)
    parameters=[torch.nn.Parameter(p.detach().clone()) for p in parameters]
    opt=optimizer(monkeypatch,parameters);opt.load_state_dict(payload)
    before=deepcopy(opt.state[parameters[1]]);weight=parameters[1].detach().clone()
    if idle=='other_owner':parameters[0].grad=torch.full_like(parameters[0],.1)
    opt.step();opt.zero_grad(set_to_none=True)
    parameters[1].grad=torch.full_like(parameters[1],.13)
    group=opt.param_groups[1];m=.81*before['exp_avg']+.19*parameters[1].grad
    v=.94*before['exp_avg_sq']+.06*parameters[1].grad.square()
    expected=weight*(1-group['lr']*.023)-group['lr']*(m/(1-.81**3))/(torch.sqrt(v/(1-.94**3))+1e-6)
    opt.step()
    assert opt.step_count==4 and opt.state[parameters[1]]['step']==3
    torch.testing.assert_close(parameters[1],expected,rtol=1e-12,atol=1e-12)
    assert not torch.cuda.is_initialized()
