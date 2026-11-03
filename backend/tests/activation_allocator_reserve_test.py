"""Allocator admission telemetry and architecture opt-in, using CPU CUDA doubles."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from core.training.activation_workload import ActivationWorkload
from core.training.base_trainer import BaseTrainer
from iris_3b_activation_dispatch_test import owner, telemetry

GB=1024**3


def workload(**options):
    return ActivationWorkload(32,48,1,4,'allocator',sequential=True,
                              reserve_allocator_slack=True,**options)


def setup(monkeypatch,*,reserve=True,free=8.,slack=4.):
    telemetry(monkeypatch,free=free)
    current=owner();current.activation_dispatch_allow_batch_reduction=False
    current._actdispatch_allocator_slack={'iris_3b':slack}
    current.arch.activation_dispatch_workload=lambda *a:replace(workload(),reserve_allocator_slack=reserve)
    metrics={};current.log_extra_metric=metrics.__setitem__
    return current,metrics


def test_trim_with_constant_capacity_keeps_the_reserve_and_offloads(monkeypatch):
    current,metrics=setup(monkeypatch,free=8.7)
    trims=[]
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:trims.append(True))
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda *a:8.2*GB)
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    BaseTrainer._activation_dispatch_end(current,cm,info)
    assert trims==[True] and info[3]=='offload'
    assert metrics['activation_dispatch_allocator_slack_gib']==4.
    assert metrics['activation_dispatch_trim_capacity_delta_gib']==0.
    assert metrics['activation_dispatch_headroom_gib']==pytest.approx(4.7)
    assert metrics['activation_dispatch_reserved_gap_gib']==pytest.approx(3.2)


def test_trim_can_use_observed_driver_capacity_increase_without_dropping_slack(monkeypatch):
    current,metrics=setup(monkeypatch)
    memory={'free':8.,'reserved':3.};trims=[]
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda *a:(memory['free']*GB,24*GB))
    monkeypatch.setattr(torch.cuda,'memory_reserved',lambda *a:memory['reserved']*GB)
    monkeypatch.setattr(torch.cuda,'set_per_process_memory_fraction',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda *a:8.2*GB)
    def trim():trims.append(True);memory.update(free=13.,reserved=2.)
    monkeypatch.setattr(torch.cuda,'empty_cache',trim)
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    BaseTrainer._activation_dispatch_end(current,cm,info)
    assert trims==[True] and info[3]=='fast'
    assert metrics['activation_dispatch_allocator_slack_gib']==4.
    assert metrics['activation_dispatch_trim_capacity_delta_gib']==4.
    assert metrics['activation_dispatch_allocator_cap_gib']==14.


def test_impossible_physical_fit_skips_only_the_boundary_trim(monkeypatch):
    current,metrics=setup(monkeypatch,free=21.,slack=15.)
    trims=[]
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:trims.append(True))
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    assert trims==[] and info[3]=='offload'
    assert info[14]['allocator_slack_gib']==15. and info[14]['cache_trimmed']==0.
    cm.__exit__(None,None,None)


def test_successful_retry_does_not_raise_the_process_reserve(monkeypatch):
    from oom_retry_release_test import fixture_owner,execute
    current,model,reference,events,info=fixture_owner(monkeypatch)
    current.activation_dispatch_margin_gb=3.
    current._actdispatch_allocator_slack={'image':4.}
    info.extend([1.,dict(allocator_slack_gib=4.)])
    metrics={};current.log_extra_metric=metrics.__setitem__
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda *a:20*GB)
    assert not execute(current)[3]
    assert current._actdispatch_had_oom and not current._actdispatch_oom
    assert current._actdispatch_allocator_slack=={'image':4.}
    assert metrics['activation_dispatch_oom_retried']==1.
    assert metrics['activation_dispatch_allocator_slack_next_gib']==4.
    for actual,expected in zip(model.parameters(),reference.parameters()):
        torch.testing.assert_close(actual.grad,expected.grad,rtol=0,atol=0)


def test_successful_observations_keep_a_high_water_mark(monkeypatch):
    current,metrics=setup(monkeypatch,free=8.7)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda *a:10.2*GB)
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    BaseTrainer._activation_dispatch_end(current,cm,info)
    assert current._actdispatch_allocator_slack=={'iris_3b':6.}
    assert metrics['activation_dispatch_allocator_slack_gib']==4.
    assert metrics['activation_dispatch_allocator_slack_next_gib']==6.


def test_moss_partition_workload_does_not_opt_into_anima_reserves(monkeypatch):
    from core.models.moss_image.execution_memory import activation_workload
    from core.models.moss_image.model import MOSSImageTransformer
    from moss_image_native_test import CONFIG
    model=MOSSImageTransformer(**CONFIG)
    original=SimpleNamespace(transformer=model,config=dict(dit_partition_training_enabled=True,
        dit_partition_mode='fixed',dit_partition_fixed_count=2),training_dtype=torch.float32)
    states=torch.zeros(4,8,4,6)
    moss=activation_workload(original,states)
    assert moss.sequential and not moss.reserve_allocator_slack
    current,_=setup(monkeypatch,free=8.7)
    current.arch.name='moss_image'
    current.arch.activation_dispatch_workload=lambda *a:moss
    # Calibrate this tiny CPU fixture to the same boundary as the Anima double.
    current.activation_dispatch_seed_coef=6.144/(moss.height*moss.width*moss.batch)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:pytest.fail('MOSS inherited boundary trim'))
    cm,info=BaseTrainer._activation_dispatch_begin(current,states)
    assert info[3]=='fast' and info[13] is None and info[14] is None
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda *a:pytest.fail('MOSS inherited reserve telemetry'))
    BaseTrainer._activation_dispatch_end(current,cm,info)


def test_retry_peak_reset_targets_the_training_device(monkeypatch):
    current,_=setup(monkeypatch)
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    resets=[]
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',lambda device:resets.append(device))
    replacement=BaseTrainer._actdispatch_offload_retry_ctx(current,cm,info)
    assert resets==['cuda:2'] and replacement is not None
    replacement.__exit__(None,None,None)


def test_registered_metrics_keep_signed_capacity_changes_visible():
    from core.training.metric_registry import EXTRA_METRIC_DEFS
    delta=EXTRA_METRIC_DEFS['activation_dispatch_trim_capacity_delta_gib']
    assert delta['range']=={'kind':'auto'}
    assert EXTRA_METRIC_DEFS['activation_dispatch_allocator_slack_gib']['scale_group']=='gibibytes_peak'
