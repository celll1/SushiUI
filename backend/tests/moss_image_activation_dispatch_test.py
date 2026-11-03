"""MOSS dispatcher decisions and transfer leases under CPU-only CUDA telemetry."""
from copy import deepcopy
from types import MethodType, SimpleNamespace
import pytest
import torch
from core.training.base_trainer import BaseTrainer
from core.models.moss_image import checkpointing as policy
from moss_image_async_checkpoint_test import arm_protocol


@pytest.mark.parametrize('device',['cpu',torch.device('cpu')])
@pytest.mark.parametrize('enabled',[False,True])
def test_cpu_dispatch_never_queries_cuda(monkeypatch,device,enabled):
    def forbidden(*args,**kwargs):raise AssertionError('CPU dispatch queried CUDA')
    for name in ('is_available','memory_allocated','memory_reserved','mem_get_info','get_device_properties','set_per_process_memory_fraction'):
        monkeypatch.setattr(torch.cuda,name,forbidden)
    trainer=SimpleNamespace(device=device,activation_dispatch_enable=enabled)
    assert BaseTrainer._activation_dispatch_begin(trainer,torch.zeros(2,128,4,6))==(None,None)
    assert not torch.cuda.is_initialized()


def telemetry(monkeypatch,headroom):
    gb=1024**3
    monkeypatch.setattr(torch.cuda,'memory_allocated',lambda *a:2*gb)
    monkeypatch.setattr(torch.cuda,'memory_reserved',lambda *a:3*gb)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda *a:(headroom*gb,32*gb))
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda *a:SimpleNamespace(total_memory=32*gb))
    monkeypatch.setattr(torch.cuda,'set_per_process_memory_fraction',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda *a:3*gb)


def transport(monkeypatch):
    engines=arm_protocol(monkeypatch)
    import core.memory_management.activation_dispatcher as shared
    monkeypatch.setattr(shared,'_offload_eligible',lambda t,threshold,checkpoint_inputs:
        t.numel()>0 and t.numel()*t.element_size()>=threshold and
        (checkpoint_inputs or t.is_floating_point() and not t.is_leaf))
    return engines


def stub(model,transfer,allow=True):
    value=SimpleNamespace(device='cuda',transformer=model,config=dict(async_cpu_offload_checkpointing=True,
        activation_offload_pinned_budget_mb=64),gradient_checkpointing=True,
        activation_dispatch_enable=True,activation_dispatch_allow_batch_reduction=allow,
        activation_dispatch_margin_gb=1.,activation_dispatch_seed_coef=.25,
        activation_dispatch_residual_frac=.5,activation_dispatch_threshold_mb=0,
        activation_offload_transfer_mode=transfer,activation_offload_pinned_budget_mb=64,
        _activation_async_offloader=None,use_fused_backward=False,fused_optimizer_groups=None,
        log_prefix='[MOSS CPU telemetry]',debug_vram=False,activation_dispatcher=None)
    for name in ('_activation_dispatcher_for_family','_activation_dispatch_begin','_activation_dispatch_end','_actdispatch_offload_retry_ctx'):
        setattr(value,name,MethodType(getattr(BaseTrainer,name),value))
    value._actdispatch_workload_key=BaseTrainer._actdispatch_workload_key
    policy.configure(value);return value


@pytest.mark.parametrize('transfer',['sync','async'])
@pytest.mark.parametrize('scenario',['fast','offload','split','fixed'])
def test_real_policy_and_all_model_input_gradients(monkeypatch,transfer,scenario):
    from moss_image_native_test import CONFIG
    from core.models.moss_image.model import MOSSImageTransformer
    engines=transport(monkeypatch);telemetry(monkeypatch,dict(fast=16,offload=6,split=3,fixed=3)[scenario])
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    torch.manual_seed(31);reference=MOSSImageTransformer(**CONFIG).train();value=deepcopy(reference).train()
    reference.enable_gradient_checkpointing();value.enable_gradient_checkpointing()
    trainer=stub(value,transfer,scenario!='fixed')
    left=[torch.randn(2,8,4,4,requires_grad=True),torch.tensor([200.,600.],requires_grad=True),torch.randn(2,5,16,requires_grad=True)]
    right=[item.detach().clone().requires_grad_() for item in left];mask=torch.ones(2,5,dtype=torch.bool)
    micro=1 if scenario=='split' else 2
    expected_outputs=[]
    for lo in range(0,2,micro):
        chunk=slice(lo,lo+micro)
        expected=reference(*(item[chunk] for item in left),mask[chunk]).sample
        expected.square().mean().mul(micro/2).backward();expected_outputs.append(expected.detach())
    cm,info=trainer._activation_dispatch_begin(right[0])
    assert info[3]==dict(fast='fast',offload='offload',split='escalate',fixed='escalate')[scenario]
    assert info[4]==(1 if scenario=='split' else None)
    micro=info[4] or 2
    try:
        for lo in range(0,2,micro):
            chunk=slice(lo,lo+micro)
            expected=expected_outputs[lo//micro]
            with policy.execution(trainer):
                actual=value(*(item[chunk] for item in right),mask[chunk]).sample
                torch.testing.assert_close(actual,expected,atol=3e-6,rtol=2e-4)
                actual.square().mean().mul(micro/2).backward()
    finally:trainer._activation_dispatch_end(cm,info)
    for a,b in zip(left,right):torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=2e-4)
    for (name,a),(other,b) in zip(reference.named_parameters(),value.named_parameters()):
        assert name==other and (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=2e-4,msg=name)
    report=trainer.moss_checkpoint_offload_report
    assert report['borrowed']==(transfer=='async' and scenario!='fast')
    assert report['stats']['async_bytes']>0 and engines
    assert all(not engine._active for engine in engines)
    assert len(engines)==1 and engines[0].events.count('begin')==(2 if scenario=='split' and transfer=='sync' else 1)
    if scenario in ('offload','split'):assert info[6]['bytes']>0
    if scenario=='fixed':assert info[7]==256*1024 and info[6]['bytes']==0
    assert trainer.activation_dispatcher._act_cache
    policy.close(trainer);assert not torch.cuda.is_initialized()


def actual_dispatch(monkeypatch,scenario,transfer):
    engines=transport(monkeypatch);headroom=dict(fast=16,offload=6,split=3,fixed=3)[scenario]
    telemetry(monkeypatch,headroom)
    original=BaseTrainer._activation_dispatch_begin;records=[]
    def begin(trainer,latents,*args,**kwargs):
        device=trainer.device
        try:
            trainer.device='cuda'
            with monkeypatch.context() as local:
                local.setattr(torch.cuda,'is_available',lambda:True)
                cm,info=original(trainer,latents,*args,**kwargs)
        finally:trainer.device=device
        assert info is not None;records.append((trainer,info))
        return cm,info
    monkeypatch.setattr(BaseTrainer,'_activation_dispatch_begin',begin)
    return engines,records


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('transfer',['sync','async'])
@pytest.mark.parametrize('scenario',['fast','offload','split','fixed'])
def test_actual_packed_unet_qwen_pending_continuation(tmp_path,monkeypatch,method,transfer,scenario):
    import moss_image_unet_partition_test as existing
    engines,records=actual_dispatch(monkeypatch,scenario,transfer)
    original=existing.training_owner;values=[]
    def create(*args,extra=None,**kwargs):
        options=dict(extra or {},activation_dispatch_enable=True,activation_dispatch_seed_coef=.25,
            activation_dispatch_allow_batch_reduction=scenario!='fixed',
            activation_dispatch_residual_frac=.5,activation_dispatch_margin_gb=1.,activation_dispatch_threshold_mb=0,
            activation_offload_transfer_mode=transfer,async_cpu_offload_checkpointing=True,activation_offload_pinned_budget_mb=64)
        value=original(*args,extra=options,**kwargs);values.append(value);return value
    monkeypatch.setattr(existing,'training_owner',create)
    def train(value,items,resume=None,**changes):
        from moss_image_control_training_test import train as shared
        shared(value,items,resume,num_epochs=8,total_steps=6,batch_size=2,multi_noise_timesteps=2,
            gradient_accumulation_steps=3,save_every_n_steps=2,text_encoding_mode=value.config['text_encoding_mode'],
            base_resolutions=[64],**changes)
    monkeypatch.setattr(existing,'train',train)
    existing.test_actual_unet_summary_continuation(tmp_path,'parent_hybrid',method,True,text=True)
    assert records and records[0][1][3]==dict(fast='fast',offload='offload',split='escalate',fixed='escalate')[scenario]
    assert records[0][1][4]==(1 if scenario=='split' else None)
    assert engines and all(not engine._active and engine.events.count('begin')==engine.events.count('end') for engine in engines)
    assert all(value._activation_async_offloader is None for value in values)
    for value in values:
        dispatcher=value.activation_dispatcher
        assert not dispatcher.use_cross_bucket_fit
        if scenario=='fast':assert dispatcher._act_cache and dispatcher._measured_base
        elif scenario=='fixed':
            assert not dispatcher._offloaded_act_cache and not dispatcher._measured_base
            assert any(info[7]!=dispatcher.threshold_bytes for owner,info in records if owner is value)
        else:
            assert dispatcher._offloaded_act_cache
            assert not dispatcher._measured_base
    if scenario in ('offload','split'):assert any(info[6]['bytes']>0 for _,info in records)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('transfer',['sync','async'])
@pytest.mark.parametrize('initial',['fast','offload'])
def test_retry_reopens_generation_after_failed_forward(monkeypatch,transfer,initial):
    engines=transport(monkeypatch);telemetry(monkeypatch,16 if initial=='fast' else 6)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    torch.manual_seed(7);model=torch.nn.Linear(4,3);reference=deepcopy(model)
    trainer=stub(model,transfer);trainer.activation_dispatch_threshold_mb=4
    x=torch.randn(2,4,4,4,requires_grad=True);other=x.detach().clone().requires_grad_()
    reference(other).square().mean().backward()
    cm,info=trainer._activation_dispatch_begin(x);assert info[3]==initial
    with pytest.raises(RuntimeError,match='injected'):
        with policy.execution(trainer):
            policy.checkpoint(model,model,x,use_reentrant=False)
            raise RuntimeError('injected before backward')
    replacement=trainer._actdispatch_offload_retry_ctx(cm,info)
    assert replacement is not None and info[7]==(4*1024**2 if initial=='fast' else 256*1024)
    try:
        with policy.execution(trainer):policy.checkpoint(model,model,x,use_reentrant=False).square().mean().backward()
    finally:trainer._activation_dispatch_end(replacement,info)
    torch.testing.assert_close(x.grad,other.grad,atol=0,rtol=0)
    for left,right in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(left.grad,right.grad,atol=0,rtol=0)
    assert len(engines)==1 and engines[0]._generation==2
    assert engines[0].events.count('begin')==engines[0].events.count('end')==2
    policy.close(trainer);assert not torch.cuda.is_initialized()
