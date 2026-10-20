"""Lion updates and saved checkpoints must retain gradient-bearing owner ages."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.training.optimizers import lion8bit_ringbuffer as rb


def optimizer(monkeypatch,parameters):
    monkeypatch.setattr(rb,'get_extension',lambda:SimpleNamespace())
    return rb.Lion8bit_RingBuffer([dict(params=[p],lr=.0027*(i+1)) for i,p in enumerate(parameters)],
        betas=(.81,.94),weight_decay=.023,use_8bit=False)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('operation',['late','reset','sparse','resume','legacy','empty','zero'])
def test_parameter_ages_and_updates_match_independent_lion(tmp_path,monkeypatch,dtype,operation):
    parameters=[torch.nn.Parameter(torch.linspace(-.7,.8,6).reshape(2,3).to(dtype)) for _ in range(2)]
    opt=optimizer(monkeypatch,parameters)
    expected=[dict(weight=p.detach().double().clone(),m=torch.zeros_like(p,dtype=torch.float64),age=0) for p in parameters]
    for tick in range(1,7):
        if tick==4 and operation=='reset':
            opt.state[parameters[1]].clear();expected[1].update(m=torch.zeros(2,3,dtype=torch.float64),age=0)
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
            update=(.81*row['m']+.19*g).sign()
            row['weight']=row['weight']*(1-group['lr']*.023)-group['lr']*update
            row['m']=.94*row['m']+.06*g
        opt.step();opt.zero_grad(set_to_none=True)
        assert opt.step_count==tick
        for p,row in zip(parameters,expected):
            torch.testing.assert_close(p.double(),row['weight'],rtol=2e-6 if dtype==torch.float32 else 1e-12,atol=2e-7 if dtype==torch.float32 else 1e-12)
            if row['age']:
                assert opt.state[p]['step']==row['age']
                torch.testing.assert_close(opt.state[p]['exp_avg'].double(),row['m'],rtol=2e-6,atol=2e-8)
            else:assert not opt.state.get(p)
    assert not torch.cuda.is_initialized()




@pytest.mark.parametrize('global_clock',[False,True])
@pytest.mark.parametrize('owner_clock',[False,True])
@pytest.mark.parametrize('idle',['other_owner','all_owners'])
def test_saved_legacy_clock_anchors_before_idle(tmp_path,monkeypatch,global_clock,owner_clock,idle):
    parameters=[torch.nn.Parameter(torch.ones(2,3)) for _ in range(2)]
    opt=optimizer(monkeypatch,parameters)
    for _ in range(2):
        for p in parameters:p.grad=torch.full_like(p,.2)
        opt.step();opt.zero_grad(set_to_none=True)
    saved=deepcopy(opt.state_dict())
    assert saved['step_count']==2
    if not global_clock:saved.pop('step_count')
    if not owner_clock:
        for row in saved['state'].values():row.pop('step')
    path=tmp_path/'legacy.pt';torch.save(saved,path);saved=torch.load(path,weights_only=True)
    parameters=[torch.nn.Parameter(p.detach().clone()) for p in parameters]
    opt=optimizer(monkeypatch,parameters);opt.load_state_dict(saved)
    anchor=2 if global_clock or owner_clock else 0
    if idle=='other_owner':parameters[0].grad=torch.full_like(parameters[0],.1)
    opt.step();opt.zero_grad(set_to_none=True)
    parameters[1].grad=torch.full_like(parameters[1],.13);opt.step()
    assert opt.state[parameters[1]]['step']==anchor+1
    assert opt.step_count==anchor+2
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('path',['standard','fused'])
@pytest.mark.parametrize('legacy',[False,True])
@pytest.mark.parametrize('resume',[False,True])
def test_packed_kernel_seam_tracks_each_owner(monkeypatch,path,legacy,resume):
    from adamw8bit_ringbuffer_fused_step_test import _model
    model=_model();seen=[]
    ext=SimpleNamespace(init_quantization_maps=lambda *a:None,
        lion_8bit_update=lambda *args:seen.append(int(args[10])))
    monkeypatch.setattr(rb,'get_extension',lambda:ext)
    opt=rb.Lion8bit_RingBuffer(model.parameters(),use_8bit=True);opt.step_count=30
    parameters=list(model.parameters())
    for p,age in zip(parameters,(7,0)):
        row=dict(exp_avg=torch.zeros(p.numel(),dtype=torch.uint8),absmax=torch.ones(1),is_8bit=True)
        if not legacy:row['step']=age
        opt.state[p]=row
    from core.training.optimizers import host_state_allocator
    # Only CUDA scale placement is substituted during native packed-state restore.
    monkeypatch.setattr(host_state_allocator,'place_loaded_state_tensor',
        lambda optimizer,param,key,value:value.to(param.device))
    if path=='fused':rb.register_lion8bit_fused_backward(opt,model)
    initial=[31,31] if legacy else [8,1]
    for tick in range(3):
        if tick==1 and resume:
            saved=deepcopy(opt.state_dict());model=_model();parameters=list(model.parameters())
            opt=rb.Lion8bit_RingBuffer(parameters,use_8bit=True);opt.load_state_dict(saved)
            assert all(opt.state[p]['exp_avg'].dtype==torch.uint8 for p in parameters)
            if path=='fused':rb.register_lion8bit_fused_backward(opt,model)
        model(torch.ones(1,8)).square().sum().backward()
        if path=='standard':opt.step()
        expected=[age+tick for age in initial]
        assert sorted(seen[-2:])==sorted(expected)
        assert [opt.state[p]['step'] for p in parameters]==expected
        assert opt.step_count==(31+tick if path=='standard' else 30)
        opt.zero_grad(set_to_none=True)
    assert not torch.cuda.is_initialized()
