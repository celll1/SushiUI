"""Real CPU standard Lion RingBuffer MOSS updates retain and reset owner ages."""
from functools import wraps
from types import SimpleNamespace
import pytest
import torch
from moss_image_refiner_mode_transition_test import sources,MODES
from moss_image_refiner_mode_transition_test import test_mode_and_topology_width_switch_keeps_active_parked_state_and_replay as workflow
from core.training.optimizers import lion8bit_ringbuffer as rb


@pytest.fixture(scope='module',autouse=True)
def cpu_factory_scope():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rb,'get_extension',lambda:SimpleNamespace())
        original=rb.Lion8bit_RingBuffer.__init__
        def create(self,*args,**kw):
            kw['use_8bit']=False
            original(self,*args,**kw)
        patch.setattr(rb.Lion8bit_RingBuffer,'__init__',create)
        yield


@pytest.mark.parametrize('sources',[(False,'lion8bit_ringbuffer'),(True,'lion8bit_ringbuffer')],indirect=True,ids=['native','external'])
@pytest.mark.parametrize('previous,current',[(a,b) for a in MODES for b in MODES if a!=b])
@pytest.mark.parametrize('width',[4,8])
def test_moss_lion_mode_width_topology_updates_follow_owner_ages(tmp_path,monkeypatch,sources,previous,current,width):
    original=rb.Lion8bit_RingBuffer.step;seen=[]
    @wraps(original)
    def checked_step(opt,*args,**kwargs):
        assert not opt.schedule_free and not opt.cautious
        before=opt.step_count;expected=[]
        for group in opt.param_groups:
            b1,b2=group['betas'];lr=group['lr'];decay=group['weight_decay']
            for p in group['params']:
                if p.grad is None:continue
                state=opt.state.get(p,{})
                age=int(state.get('step',before) if state else 0)+1
                g=p.grad.detach().double()
                prior=state.get('exp_avg',torch.zeros_like(p)).double()
                value=p.detach().double()*(1-lr*decay)-lr*(b1*prior+(1-b1)*g).sign()
                m=b2*prior+(1-b2)*g
                expected.append((p,age,m,value))
        result=original(opt,*args,**kwargs)
        assert opt.step_count==before+1
        for p,age,m,value in expected:
            assert opt.state[p]['step']==age
            torch.testing.assert_close(p.double(),value,rtol=2e-5,atol=3e-7)
            torch.testing.assert_close(opt.state[p]['exp_avg'].double(),m,rtol=2e-6,atol=1e-9)
        seen.append((before,[entry[1] for entry in expected]))
        return result
    monkeypatch.setattr(rb.Lion8bit_RingBuffer,'step',checked_step)
    workflow(tmp_path,monkeypatch,sources,previous,current,width)
    assert seen
    if current!='base_only':assert any(before>=1 and 1 in ages for before,ages in seen)
    assert not torch.cuda.is_initialized()
