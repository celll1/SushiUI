"""Admission and retries use one deterministic experiment draw per logical batch."""
import torch
import pytest

from anima_experiments_test import runtime
from core.training.anima_experiments import experiment_batch


def enabled():
    return runtime(dict(anima_cfg_penalty_enabled=True, anima_input_jitter_mode='mismatch',
                        anima_input_jitter_strength=.1))


def test_peeking_does_not_advance_either_stream():
    rt = enabled()
    expected = rt.peek_draw('pair', 8)
    assert rt.counters == {'pair': 0, 'jitter': 0}
    torch.testing.assert_close(rt.draw('pair', 8), expected, rtol=0, atol=0)
    assert rt.counters == {'pair': 1, 'jitter': 0}


def test_batch_draws_survive_retries_and_match_microbatch_rows():
    rt = enabled()
    expected = {key: rt.peek_draw(key, 5) for key in ('pair', 'jitter')}
    with rt.batch_draw_scope(5):
        for _ in range(3):
            for key, values in expected.items():
                rt._draw_rows = None
                torch.testing.assert_close(rt.draw(key, 5), values, rtol=0, atol=0)
                rt._draw_rows = (2, 5)
                torch.testing.assert_close(rt.draw(key, 3), values[2:5], rtol=0, atol=0)
        assert rt.counters == {'pair': 1, 'jitter': 1}
    assert rt._batch_draws is None and rt._draw_rows is None
    assert rt.counters == {'pair': 1, 'jitter': 1}


def test_aborted_batch_restores_counters_and_releases_cached_draws():
    rt = enabled()
    with pytest.raises(RuntimeError, match='abort'):
        with rt.batch_draw_scope(3):
            rt.draw('pair', 3)
            raise RuntimeError('abort')
    assert rt.counters == {'pair': 0, 'jitter': 0} and rt._batch_draws is None


def test_real_oom_recovery_reuses_pair_and_jitter_draws(monkeypatch):
    from oom_retry_release_test import fixture_owner, execute
    owner, model, reference, events, _ = fixture_owner(monkeypatch)
    owner._anima_experiments = rt = enabled()
    original = owner._execute_forward_backward
    seen = []
    def forward(**kwargs):
        seen.append(tuple(rt.draw(key, 2).clone() for key in ('pair', 'jitter')))
        return original(**kwargs)
    owner._execute_forward_backward = forward
    assert not execute(owner)[3]
    assert len(seen) == 2 and rt.counters == {'pair': 1, 'jitter': 1}
    for failed, retried in zip(seen[0], seen[1]):
        torch.testing.assert_close(failed, retried, rtol=0, atol=0)
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)


def test_sequential_cold_reserve_is_replaced_by_an_exact_measurement():
    from core.memory_management import ActivationDispatcher
    dispatcher = ActivationDispatcher(48., seed_coef=.00013, use_cross_bucket_fit=False, cold_extra_gb=8.)
    assert dispatcher.base_act(100, 100, 4) == pytest.approx(13.2)
    assert dispatcher.predicted_offloadable(100, 100, 4) == pytest.approx(.78)
    dispatcher.record(100, 100, 4, 'base', 24., 14.)
    assert dispatcher.base_act(100, 100, 4) == 10.


def test_continuous_admission_trims_cache_and_remeasures_before_setting_cap(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from iris_3b_activation_dispatch_test import owner, telemetry
    from core.training.activation_workload import ActivationWorkload
    from core.training.base_trainer import BaseTrainer
    telemetry(monkeypatch)
    gb=1024**3
    current=owner();current.activation_dispatch_allow_batch_reduction=False
    current._actdispatch_allocator_slack={'iris_3b':4.}
    current.arch.activation_dispatch_workload=lambda *a:ActivationWorkload(32,48,1,4,'continuous',True,
        reserve_allocator_slack=True)
    memory={'free':8.,'reserved':3.};events=[]
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda *a:(memory['free']*gb,24*gb))
    monkeypatch.setattr(torch.cuda,'memory_reserved',lambda *a:memory['reserved']*gb)
    def trim():
        events.append('trim');memory.update(free=13.,reserved=2.)
    monkeypatch.setattr(torch.cuda,'empty_cache',trim)
    monkeypatch.setattr(torch.cuda,'set_per_process_memory_fraction',lambda f,*a:events.append(f))
    monkeypatch.setattr('core.memory_management.offload_activations',lambda *a,**k:nullcontext())
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    cm.__exit__(None,None,None)
    assert events==['trim',pytest.approx(14/24)]
    assert info[3]=='fast' and info[13]==2.


def test_reserved_capacity_prevents_reusing_an_unsafe_live_byte_measurement(monkeypatch):
    from iris_3b_activation_dispatch_test import owner, telemetry
    from core.training.activation_workload import ActivationWorkload
    from core.training.base_trainer import BaseTrainer
    telemetry(monkeypatch,free=8.7)
    current=owner();current.activation_dispatch_allow_batch_reduction=False
    current._actdispatch_allocator_slack={'iris_3b':4.}
    current.arch.activation_dispatch_workload=lambda *a:ActivationWorkload(32,48,1,4,'continuous',True,
        reserve_allocator_slack=True)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    cm,info=BaseTrainer._activation_dispatch_begin(current,torch.zeros(4,3,32,48))
    assert info[3]=='offload'
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda *a:8.2*1024**3)
    BaseTrainer._activation_dispatch_end(current,cm,info)
    assert current._actdispatch_allocator_slack=={'iris_3b':4.}
    # A smaller later observation must not lower the process's reserve.
    assert current.activation_dispatcher._offloaded_act_cache
