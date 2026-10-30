"""Failed autograd frames must not retain the graph during a fixed-batch retry."""
from contextlib import nullcontext
from copy import deepcopy
from types import MethodType, SimpleNamespace
import gc
import weakref

import pytest
import torch

from core.memory_management import ActivationDispatcher
from core.training.base_trainer import (
    BaseTrainer, FatalCudaError, PartialOptimizerStepError, _clear_cuda_oom_tracebacks,
)


def test_chained_oom_frames_release_tensors_and_preserve_messages():
    refs=[]
    def inner():
        activation=torch.ones(4,4);refs.append(weakref.ref(activation))
        raise torch.OutOfMemoryError('CUDA out of memory')
    def outer():
        activation=torch.ones(4,4);refs.append(weakref.ref(activation))
        try:inner()
        except torch.OutOfMemoryError as error:raise RuntimeError('outer allocation') from error
    try:outer()
    except RuntimeError as error:
        assert all(ref() is not None for ref in refs)
        _clear_cuda_oom_tracebacks(error)
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert str(error)=='outer allocation' and str(error.__cause__)=='CUDA out of memory'
        assert error.__traceback__ is None and error.__cause__.__traceback__ is None


def fixture_owner(monkeypatch,error=None,partial=False):
    torch.manual_seed(74)
    model=torch.nn.Linear(3,2);reference=deepcopy(model)
    inputs=torch.randn(2,3)
    reference(inputs).square().mean().backward()
    dispatcher=ActivationDispatcher(8.,seed_coef=.00001,use_cross_bucket_fit=False)
    info=[8,8,2,'fast',None,1.,{'bytes':0},4*1024**2,1,'image','image',False,.00128]
    instance=SimpleNamespace(is_iris_3b=False,is_qwen_image_21=False,config={},
        device='cpu',activation_dispatcher=dispatcher,activation_dispatch_allow_batch_reduction=False,
        debug_vram=False,log_prefix='[OOM oracle]',_actdispatch_logged=set())
    refs=[];events=[]
    instance._activation_dispatch_begin=lambda *a,**k:(nullcontext(),info)
    instance._actdispatch_offload_retry_ctx=lambda *a:nullcontext()
    instance._activation_dispatch_end=MethodType(BaseTrainer._activation_dispatch_end,instance)
    instance._classify_cuda_error=BaseTrainer._classify_cuda_error
    instance._refuse_partial_fused_step=MethodType(BaseTrainer._refuse_partial_fused_step,instance)
    def cleanup():
        gc.collect()
        assert refs[0]() is None,'Failed backward graph is still retained by its exception'
        model.zero_grad(set_to_none=True);events.append('cleanup')
    instance._oom_recovery_cleanup=cleanup
    def execute(**kwargs):
        output=model(inputs)
        if not refs:
            refs.append(weakref.ref(output))
            output.square().mean().backward()
            raise error if error is not None else torch.OutOfMemoryError('CUDA out of memory')
        assert kwargs['mnt_latents'].shape[0]==2
        loss=output.square().mean();loss.backward();events.append('retry')
        return float(loss.detach()),float(loss.detach()),0.
    instance._execute_forward_backward=execute
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda *a:3*1024**3)
    if partial:
        from core.training.optimizers import update_census
        monkeypatch.setattr(update_census,'applied_updates',lambda:1)
        instance.fused_optimizer_groups=object()
        instance._partial_fused_step_message=lambda *a:'partially applied'
    return instance,model,reference,events,info


def execute(instance):
    return BaseTrainer._forward_backward_with_oom_recovery(instance,
        mnt_latents=torch.zeros(2,3,8,8),mnt_text_embeddings=torch.zeros(2,1,3),
        mnt_attention_mask=None,mnt_pooled_embeddings=None,timesteps=torch.ones(2),
        debug_save_path=None,batch_captions=None,batch_reference_paths=None,
        alphas_cumprod_cached=None,use_condition_images=False,
        condition_images_batch=None,reference_latents_nested=None)


def test_retry_releases_graph_preserves_fixed_batch_and_learns_offload(monkeypatch):
    owner,model,reference,events,info=fixture_owner(monkeypatch)
    result=execute(owner)
    assert not result[3] and events==['cleanup','retry']
    for value,expected in zip(model.parameters(),reference.parameters()):
        torch.testing.assert_close(value.grad,expected.grad,rtol=0,atol=0)
    assert owner.activation_dispatcher.decide(8,8,2,4.)=='offload'
    assert info[3]=='offload' and not owner._actdispatch_oom


@pytest.mark.parametrize('error,expected',[
    (RuntimeError('invalid input'),RuntimeError),
    (RuntimeError('CUDA error: an illegal memory access was encountered'),FatalCudaError),
])
def test_non_oom_errors_preserve_tracebacks_and_never_retry(monkeypatch,error,expected):
    owner,_,_,events,_=fixture_owner(monkeypatch,error)
    with pytest.raises(expected):execute(owner)
    assert events==[] and error.__traceback__ is not None


def test_partial_fused_update_is_refused_before_releasing_or_retrying(monkeypatch):
    error=torch.OutOfMemoryError('CUDA out of memory')
    owner,_,_,events,_=fixture_owner(monkeypatch,error,partial=True)
    with pytest.raises(PartialOptimizerStepError):execute(owner)
    assert events==[] and error.__traceback__ is not None
    assert owner._partial_step_taint['applied']==1
