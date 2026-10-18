"""CPU transport simulation for real saved-tensor leases; no CUDA allocations."""
from contextlib import contextmanager
from types import SimpleNamespace
import weakref
import pytest
import torch
from core.models.moss_image import checkpointing as policy


class CpuEngine:
    def __init__(self,budget_bytes,capacity=None):
        self.budget_bytes=budget_bytes;self.capacity=capacity or budget_bytes
        self._active=False;self._generation=0;self._offset=0;self.staging=None
        self.stats={};self.events=[];self.dtypes=[];self.saved=[];self.transfers=[]
    def begin(self,stats=None):
        assert not self._active
        self._active=True;self._generation+=1;self._offset=0
        self.stats=stats if stats is not None else {};self.events.append('begin')
    def pack(self,value,source=None):
        assert self._active;self.events.append('pack');self.dtypes.append(value.dtype)
        size=value.numel()*value.element_size()
        if self._offset+size>self.capacity:return None
        self.transfers.append(('pack',False,size))
        self._offset+=size;source=value if source is None else source
        saved=SimpleNamespace(cpu=value.detach().contiguous().clone(),source=weakref.ref(source),version=source._version)
        self.saved.append(saved);return saved
    def unpack(self,saved):
        assert self._active;self.events.append('unpack');source=saved.source()
        if source is not None and source._version!=saved.version:raise RuntimeError('modified in place')
        self.transfers.append(('unpack',False,saved.cpu.numel()*saved.cpu.element_size()))
        return saved.cpu.clone()
    def end(self):
        if not self._active:return
        self.events.append('end');self._active=False;self._offset=0;self.saved.clear()


def arm_protocol(monkeypatch,capacity=None):
    import core.memory_management as memory
    import core.memory_management.activation_dispatcher as shared
    engines=[]
    def create(size):
        engine=CpuEngine(size,capacity);engines.append(engine);return engine
    monkeypatch.setattr(memory,'AsyncActivationOffloader',create)
    monkeypatch.setattr(policy,'_cuda_execution',lambda trainer:True)
    def eligible(tensor,threshold,checkpoint_inputs):
        assert checkpoint_inputs and threshold==0
        return tensor.numel()>0
    monkeypatch.setattr(shared,'_offload_eligible',eligible)
    return engines


def owner(model,budget_mb=64):
    value=SimpleNamespace(transformer=model,device='cpu',gradient_checkpointing=True,
        activation_offload_pinned_budget_mb=budget_mb,config=dict(async_cpu_offload_checkpointing=True,
            activation_offload_pinned_budget_mb=budget_mb),_activation_async_offloader=None)
    policy.configure(value);return value


@pytest.mark.parametrize('borrowed',[False,True])
@pytest.mark.parametrize('gapped',[False,True])
def test_live_arena_spans_backward_and_preserves_all_input_kinds(monkeypatch,borrowed,gapped):
    engines=arm_protocol(monkeypatch);torch.manual_seed(11);model=torch.nn.Linear(4,3);reference=torch.nn.Linear(4,3)
    reference.load_state_dict(model.state_dict());trainer=owner(model)
    if borrowed:
        engine=CpuEngine(64*1024**2);engine.begin({'bytes':0});trainer._activation_async_offloader=engine
    x=torch.randn(2,4,6).transpose(1,2)[:,::2] if gapped else torch.randn(2,3,4)
    x=x.detach().requires_grad_();other=x.detach().clone().requires_grad_();mask=torch.tensor([True,False]);indices=torch.tensor([0,2])
    def fn(layer,states,mask,indices):return layer(states[:,indices])*mask[:,None,None]
    with policy.execution(trainer):
        actual=policy.checkpoint(model,lambda *args:fn(model,*args),x,mask,indices,use_reentrant=False)
        expected=fn(reference,other,mask,indices);torch.testing.assert_close(actual,expected)
        actual.square().mean().backward();expected.square().mean().backward()
        assert trainer._activation_async_offloader._active
    engine=trainer._activation_async_offloader
    assert engine._active==borrowed
    assert {torch.float32,torch.bool,torch.int64}<=set(engine.dtypes)
    assert 'unpack' in engine.events and engine.events.count('begin')==1
    if borrowed:assert engine.events.count('end')==0;engine.end()
    else:assert engine.events.index('unpack')<engine.events.index('end')
    torch.testing.assert_close(x.grad,other.grad)
    for a,b in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(a.grad,b.grad)
    assert trainer.moss_checkpoint_offload_report['stats']['async_bytes']>0
    assert not hasattr(model,'_moss_async_checkpoint_engine') and not torch.cuda.is_initialized()
    policy.close(trainer);assert trainer._activation_async_offloader is None


@pytest.mark.parametrize('reuse',[False,True])
def test_expired_or_reused_arena_refuses_delayed_backward(monkeypatch,reuse):
    arm_protocol(monkeypatch);model=torch.nn.Linear(3,3);trainer=owner(model);x=torch.randn(2,3,requires_grad=True)
    with policy.execution(trainer):value=policy.checkpoint(model,model,x,use_reentrant=False)
    engine=trainer._activation_async_offloader
    if reuse:engine.begin()
    try:
        with pytest.raises(RuntimeError,match='expired'):value.sum().backward()
    finally:engine.end();policy.close(trainer)


def test_overflow_falls_back_without_ending_owner_scope(monkeypatch):
    arm_protocol(monkeypatch,capacity=1);model=torch.nn.Linear(3,3);trainer=owner(model);x=torch.randn(2,3,requires_grad=True)
    with policy.execution(trainer):policy.checkpoint(model,model,x,use_reentrant=False).square().mean().backward()
    stats=trainer.moss_checkpoint_offload_report['stats']
    assert stats['bytes']>0 and stats['sync_fallback_bytes']==stats['bytes']
    assert x.grad is not None;policy.close(trainer)


@pytest.mark.parametrize('failure',['forward','backward'])
def test_failure_drains_and_next_attempt_reuses_pool(monkeypatch,failure):
    engines=arm_protocol(monkeypatch);model=torch.nn.Linear(3,3);trainer=owner(model);x=torch.randn(2,3,requires_grad=True)
    class Fail(torch.autograd.Function):
        @staticmethod
        def forward(ctx,value):return value.clone()
        @staticmethod
        def backward(ctx,value):raise RuntimeError('injected backward')
    with pytest.raises(RuntimeError,match='injected'):
        with policy.execution(trainer):
            value=policy.checkpoint(model,model,x,use_reentrant=False)
            if failure=='forward':raise RuntimeError('injected forward')
            Fail.apply(value).sum().backward()
    assert not engines[0]._active and not hasattr(model,'_moss_async_checkpoint_engine')
    with policy.execution(trainer):policy.checkpoint(model,model,x,use_reentrant=False).sum().backward()
    assert len(engines)==1 and engines[0].events.count('begin')==engines[0].events.count('end')==2
    policy.close(trainer)


@pytest.mark.parametrize('change',[0,63,16385,True,64.5,'64'])
def test_invalid_async_budget_refuses(change):
    with pytest.raises(ValueError,match='pinned budget'):policy.settings(dict(async_cpu_offload_checkpointing=True,activation_offload_pinned_budget_mb=change))


def test_sync_v1_recipe_is_unchanged_and_async_v2_binds_budget():
    assert policy.recipe({'cpu_offload_checkpointing':True})==dict(format='moss-checkpoint-input-offload-v1',mode='cpu',scope='joint-and-partition-inputs',save='blocking-cpu',restore='blocking')
    left=policy.recipe(dict(async_cpu_offload_checkpointing=True,activation_offload_pinned_budget_mb=64))
    right=policy.recipe(dict(async_cpu_offload_checkpointing=True,activation_offload_pinned_budget_mb=128))
    assert left['format']=='moss-checkpoint-input-offload-v2' and left!=right and left['overflow']=='sync-pageable'


def test_borrowed_hook_requires_live_async_owner():
    from core.memory_management import offload_activations
    with pytest.raises(RuntimeError,match='active async engine'):
        with offload_activations(True,transfer_mode='async',async_engine=CpuEngine(512),manage_engine=False):pass


def test_real_engine_event_order_and_capacity_with_host_storage(monkeypatch):
    from core.memory_management.activation_dispatcher import AsyncActivationOffloader
    events=[]
    class Stream:
        def __init__(self,name):self.name=name
        def record_event(self):events.append(self.name+':record');return self.name+':event'
        def wait_event(self,event):events.append(self.name+':wait:'+event)
        def synchronize(self):events.append(self.name+':sync')
    compute,d2h,h2d=Stream('compute'),Stream('d2h'),Stream('h2d')
    @contextmanager
    def stream(value):events.append(value.name+':enter');yield;events.append(value.name+':exit')
    monkeypatch.setattr(torch.cuda,'current_stream',lambda *args:compute)
    monkeypatch.setattr(torch.cuda,'stream',stream)
    monkeypatch.setattr(torch.Tensor,'record_stream',lambda tensor,value:events.append('tensor:record:'+value.name))
    engine=AsyncActivationOffloader(512);engine._arena=torch.empty(512,dtype=torch.uint8);engine._d2h_stream=d2h;engine._h2d_stream=h2d
    monkeypatch.setattr(engine,'_ensure_runtime',lambda device:True)
    source=torch.arange(16,dtype=torch.float32).reshape(4,4).t();engine.begin()
    with torch.no_grad():saved=engine.pack(source);restored=engine.unpack(saved)
    torch.testing.assert_close(restored,source,atol=0,rtol=0)
    assert events.index('compute:record')<events.index('d2h:wait:compute:event')<events.index('d2h:record')
    assert events.index('h2d:wait:d2h:event')<events.index('h2d:record')<events.index('compute:wait:h2d:event')
    assert 'tensor:record:d2h' in events and 'tensor:record:compute' in events
    assert engine.pack(torch.empty(1024)) is None
    with torch.no_grad():source.add_(1)
    with pytest.raises(RuntimeError,match='modified in place'):engine.unpack(saved)
    engine.end();assert not engine._active and engine._offset==0 and events[-2:]==['d2h:sync','h2d:sync']
    assert not torch.cuda.is_initialized()
