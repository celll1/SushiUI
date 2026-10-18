"""Shared hook defaults, private accounting, retry scopes and versioned resume."""
from types import SimpleNamespace
import inspect,shutil
import pytest
import torch
from moss_image_async_checkpoint_test import arm_protocol,owner,CpuEngine
from core.models.moss_image import checkpointing as policy


@pytest.mark.parametrize('cuda,leaf,floating,checkpoint,expected',[
 (True,False,True,False,True),(True,True,True,False,False),(True,True,False,False,False),
 (True,True,True,True,True),(True,True,False,True,True),(False,False,True,True,False)])
def test_default_activation_domain_is_unchanged(cuda,leaf,floating,checkpoint,expected):
    from core.memory_management.activation_dispatcher import _offload_eligible
    tensor=SimpleNamespace(is_cuda=cuda,is_leaf=leaf,is_floating_point=lambda:floating,numel=lambda:4,element_size=lambda:4)
    assert _offload_eligible(tensor,1,checkpoint)==expected
    assert not _offload_eligible(tensor,17,checkpoint)


def test_shared_pool_uses_private_checkpoint_byte_accounting(monkeypatch):
    arm_protocol(monkeypatch);model=torch.nn.Linear(3,3);trainer=owner(model);engine=CpuEngine(64*1024**2)
    external={'bytes':13};engine.begin(external);trainer._activation_async_offloader=engine
    with policy.execution(trainer):policy.checkpoint(model,model,torch.randn(2,3,requires_grad=True),use_reentrant=False).sum().backward()
    assert engine._active and external['bytes']==13
    assert trainer.moss_checkpoint_offload_report['stats']['async_bytes']>0
    assert trainer.moss_checkpoint_offload_report['borrowed'] is True
    engine.end();policy.close(trainer)


def test_attempt_decorator_drains_before_dispatcher_retry_and_preserves_signature(monkeypatch):
    from core.training.execution_context import architecture_execution_context
    engines=arm_protocol(monkeypatch);model=torch.nn.Linear(3,3);trainer=owner(model)
    trainer.arch=SimpleNamespace(forward_backward_context=lambda value:policy.execution(value))
    @architecture_execution_context
    def attempt(trainer,fail=False):
        result=policy.checkpoint(model,model,torch.randn(2,3,requires_grad=True),use_reentrant=False)
        if fail:raise RuntimeError('retry this attempt')
        result.sum().backward();return 5
    assert inspect.signature(attempt)==inspect.signature(attempt.__wrapped__)
    with pytest.raises(RuntimeError,match='retry'):attempt(trainer,True)
    engine=engines[0];assert not engine._active
    engine.begin({'bytes':0})
    assert attempt(trainer)==5 and engine._active
    engine.end();assert engine.events.count('begin')==engine.events.count('end')==2
    policy.close(trainer)


def test_missing_or_default_arch_context_is_transparent():
    from core.training.execution_context import architecture_execution_context
    from core.training.arch.base_arch import ArchHandler
    @architecture_execution_context
    def value(trainer,x):return x+1
    assert value(SimpleNamespace(),2)==3
    arch=SimpleNamespace(forward_backward_context=lambda trainer:ArchHandler.forward_backward_context(None,trainer))
    assert value(SimpleNamespace(arch=arch),2)==3


@pytest.mark.parametrize('active',[False,True])
def test_budget_mismatch_does_not_take_over_existing_engine(monkeypatch,active):
    arm_protocol(monkeypatch);model=torch.nn.Linear(3,3);trainer=owner(model);engine=CpuEngine(128*1024**2)
    if active:engine.begin()
    trainer._activation_async_offloader=engine
    with pytest.raises(ValueError,match='budgets differ'):
        with policy.execution(trainer):pass
    assert engine._active==active and not hasattr(model,'_moss_async_checkpoint_engine')
    engine.end()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_legacy_pinned_v1_and_budget_change_refuse_before_updates(tmp_path,monkeypatch,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    engines=arm_protocol(monkeypatch);source(tmp_path,'native');items=data(tmp_path)
    def make(folder,resume=None,budget=64):
        return training_owner(tmp_path,folder,method,text=True,resume=resume,extra=dict(
            async_cpu_offload_checkpointing=True,activation_offload_pinned_budget_mb=budget,gradient_accumulation_steps=3))
    opts=dict(total_steps=4,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2,
        base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    baseline=make(tmp_path/'baseline'/'run');train(baseline,items,**opts)
    for index in range(2):
        folder=tmp_path/f'invalid{index}'/'run';folder.mkdir(parents=True)
        for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
        if index==0:
            file=next(folder.glob('*step_000002_optimizer.pt'));payload=torch.load(file,map_location='cpu',weights_only=True)
            payload[RUNTIME_KEY]['recipe']['checkpoint_input_offload']=dict(format='moss-checkpoint-input-offload-v1',mode='pinned',
                scope='joint-and-partition-inputs',save='blocking-cpu',restore='nonblocking-pinned')
            torch.save(payload,file)
        invalid=make(folder,'latest',64 if index==0 else 128)
        with pytest.raises(ValueError,match='recipe|runtime|contract'):train(invalid,items,'latest',**opts)
        assert invalid._optimizer_update_step==0
    assert engines and all(not engine._active for engine in engines) and not torch.cuda.is_initialized()

@pytest.mark.parametrize('drain_failure',[False,True])
def test_transfer_drain_does_not_leave_fused_hooks_installed(drain_failure):
    from core.models.moss_image.optimizer_groups import close
    model=torch.nn.Linear(2,2);events=[]
    class Engine:
        def end(self):
            events.append('drain')
            if drain_failure:raise RuntimeError('drain failed')
    class Groups:
        hook_handles=[object()]
        def remove_hooks(self):events.append('remove');self.hook_handles=[]
    engine=Engine();model._moss_async_checkpoint_engine=engine
    trainer=SimpleNamespace(transformer=model,_moss_checkpoint_pool=engine,_activation_async_offloader=engine,fused_optimizer_groups=Groups())
    if drain_failure:
        with pytest.raises(RuntimeError,match='drain failed'):close(trainer)
    else:close(trainer)
    assert events==['drain','remove'] and not trainer.fused_optimizer_groups.hook_handles
    assert trainer._activation_async_offloader is None and trainer._moss_checkpoint_pool is None
    assert not hasattr(model,'_moss_async_checkpoint_engine')
