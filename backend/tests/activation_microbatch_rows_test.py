"""Expanded CFG rows must fit the primary chunks actually executed."""
from itertools import product

import pytest
import torch

from core.memory_management import ActivationDispatcher
from core.training.activation_workload import ActivationWorkload
from core.training.base_trainer import BaseTrainer
from iris_3b_activation_dispatch_test import owner, telemetry


def workload(rows, **options):
    return ActivationWorkload(32, 48, 1, sum(rows), 'expanded-rows',
                              sample_rows=rows, **options)


@pytest.mark.parametrize('count', range(1, 7))
def test_every_pair_placement_uses_the_largest_feasible_primary_chunk(count):
    for rows in product((1, 2), repeat=count):
        current = workload(rows)
        for capacity in range(1, 2 * count + 1):
            feasible = []
            for size in range(1, count + 1):
                actual = max(sum(rows[lo:lo + size]) for lo in range(0, count, size))
                assert current.microbatch_rows(size) == actual
                if actual <= capacity:
                    feasible.append(size)
            assert current.primary_microbatch_size(capacity) == max(feasible, default=1)


@pytest.mark.parametrize('rows', [[1, 2], (0, 3), (True, 2), (1., 2), (1, 1)])
def test_invalid_row_contracts_are_refused(rows):
    with pytest.raises(ValueError, match='sample row'):
        ActivationWorkload(8, 8, 1, 3, 'invalid', sample_rows=rows)


def test_unexpanded_workload_retains_legacy_chunk_sizes():
    current = ActivationWorkload(8, 8, 1, 4, 'legacy')
    for capacity in range(1, 7):
        assert current.primary_microbatch_size(capacity) == min(capacity, 4)
        assert current.microbatch_rows(capacity) == min(capacity, 4)


@pytest.mark.parametrize('capacity,expected', [(10., 1), (12., 2)])
def test_microbatch_plan_does_not_scale_down_pending_gradient_storage(capacity, expected):
    dispatcher = ActivationDispatcher(48., seed_coef=.0002, residual_frac=1.,
        use_cross_bucket_fit=False, cold_extra_gb=8.)
    assert dispatcher.base_act(100, 100, 6) == pytest.approx(20.)
    assert dispatcher.plan_micro_bs(100, 100, 6, capacity) == int(capacity // (20. / 6))
    assert dispatcher.plan_micro_bs(100, 100, 6, capacity, fixed_reserve_gb=8.) == expected


def test_clustered_pairs_plan_and_calibrate_using_model_rows(monkeypatch):
    telemetry(monkeypatch, free=4.)
    current = owner()
    current.arch.activation_dispatch_workload = lambda *a: workload((2, 2, 1, 1))
    cm, info = BaseTrainer._activation_dispatch_begin(current, torch.zeros(4, 3, 32, 48))
    assert info[2:5] == [6, 'escalate', 1]
    # Two primaries would contain four rows and exceed the planned three-row cap.
    BaseTrainer._activation_dispatch_end(current, cm, info)
    assert current.activation_dispatcher.base_act(32, 48, 6) == pytest.approx(3. * 6 / 2 + 2.)


def test_one_primary_pair_uses_stronger_offload_if_only_one_row_fits(monkeypatch):
    _, contexts, _ = telemetry(monkeypatch, free=1.5)
    current = owner()
    current.arch.activation_dispatch_workload = lambda *a: workload((2,))
    cm, info = BaseTrainer._activation_dispatch_begin(current, torch.zeros(1, 3, 32, 48))
    assert info[2:5] == [2, 'escalate', None]
    assert contexts[-1][1]['threshold_bytes'] == 256 * 1024
    cm.__exit__(None, None, None)


def test_row_counts_are_logged_without_changing_the_primary_batch(monkeypatch):
    from activation_allocator_reserve_test import setup
    current, metrics = setup(monkeypatch, free=8.7)
    current.arch.activation_dispatch_workload = lambda *a: workload((2, 2, 1, 1),
        reserve_allocator_slack=True)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda *a: 8.2 * 1024**3)
    cm, info = BaseTrainer._activation_dispatch_begin(current, torch.zeros(4, 3, 32, 48))
    BaseTrainer._activation_dispatch_end(current, cm, info)
    assert info[4] is None
    assert metrics['activation_dispatch_primary_batch_size'] == 4.
    assert metrics['activation_dispatch_microbatch_primary_size'] == 4.
    assert metrics['activation_dispatch_microbatch_model_rows'] == 6.


def test_primary_count_disagreement_fails_before_execution(monkeypatch):
    telemetry(monkeypatch)
    current = owner()
    current.arch.activation_dispatch_workload = lambda *a: workload((2, 1, 1))
    with pytest.raises(ValueError, match='match the primary batch'):
        BaseTrainer._activation_dispatch_begin(current, torch.zeros(4, 3, 32, 48))


def test_full_batch_retry_clears_a_failed_proactive_microbatch_size(monkeypatch):
    from oom_retry_release_test import fixture_owner, execute
    current, model, reference, _, info = fixture_owner(monkeypatch)
    info[4] = 1
    original = current._execute_forward_backward
    current._microbatch_two_stage = lambda size, effective, batch: original(**batch)
    assert not execute(current)[3]
    assert info[3:5] == ['offload', None]
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)


def test_reactive_microbatch_records_its_size_and_preserves_gradients(monkeypatch):
    from types import MethodType
    from oom_retry_release_test import fixture_owner, execute
    current, model, reference, _, info = fixture_owner(monkeypatch)
    current.activation_dispatch_allow_batch_reduction = True
    current._actdispatch_offload_retry_ctx = lambda *a: None
    current._microbatch_two_stage = MethodType(BaseTrainer._microbatch_two_stage, current)
    current._slice_aux = BaseTrainer._slice_aux
    original = current._execute_forward_backward
    calls = []
    def forward(**batch):
        calls.append(batch['mnt_latents'].shape[0])
        if len(calls) == 1:
            return original(**batch)
        loss = model(torch.ones(calls[-1], 3)).square().mean()
        (loss * batch['loss_scale']).backward()
        return float(loss.detach()), float(loss.detach()), 0.
    current._execute_forward_backward = forward
    reference.zero_grad(set_to_none=True)
    reference(torch.ones(2, 3)).square().mean().backward()
    assert not execute(current)[3]
    assert calls == [2, 1, 1] and info[4] == 1
    for actual, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)


@pytest.mark.parametrize('micro', [1, 2])
@pytest.mark.parametrize('halo', [0, 20])
def test_real_partition_chunks_preserve_cfg_jitter_loss_gradients_and_draws(micro, halo):
    from anima_experiments_test import runtime
    from anima_partition_experiments_test import owner as partition_owner, inputs
    from core.models.anima.partition_training import backward_regions, training_plan, activation_workload
    config = dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=4, dit_partition_halo_tokens=halo,
        anima_cfg_penalty_enabled=True, anima_cfg_pair_probability=.5,
        anima_cfg_penalty_weight=.01, anima_input_jitter_mode='mismatch',
        anima_input_jitter_strength=.4)
    clean, noise, sigma, text, aux = inputs()
    results = []
    for size in (len(clean), micro):
        current = partition_owner(config)
        current._anima_experiments = rt = runtime(config)
        current._slice_aux = BaseTrainer._slice_aux
        observed = []
        def forward(**batch):
            rt._draw_rows = batch['anima_draw_rows']
            chunk = batch['mnt_latents']
            observed.append(activation_workload(current, chunk).batch)
            return backward_regions(current, clean=chunk, noise=batch['mnt_noise'],
                sigma=batch['timesteps'], prompt_embeds=batch['mnt_text_embeddings'],
                anima_aux=batch['mnt_attention_mask'], plan=training_plan(current, chunk),
                backward_scale=batch['loss_scale'], cfg_drop_mask=batch['cfg_drop_mask'])
        current._execute_forward_backward = forward
        batch = dict.fromkeys(('mnt_pooled_embeddings', 'mnt_repa_pixels', 'debug_save_path',
            'batch_captions', 'batch_reference_paths', 'alphas_cumprod_cached',
            'condition_images_batch', 'reference_latents_nested', 'lens_latent_shape', 'mnt_time_ids'))
        batch.update(mnt_latents=clean, mnt_noise=noise, timesteps=sigma,
            mnt_text_embeddings=text, mnt_attention_mask=aux, use_condition_images=False,
            cfg_drop_mask=torch.tensor([True, False, True]))
        with rt.batch_draw_scope(len(clean)):
            admission = activation_workload(current, clean)
            losses = BaseTrainer._microbatch_two_stage(current, size, len(clean), batch)
        assert max(observed) == admission.microbatch_rows(size)
        assert rt.counters == {'pair': 1, 'jitter': 1}
        results.append((torch.tensor(losses), [p.grad for p in current.transformer.parameters()]))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=3e-6, atol=3e-6)
    for whole, chunked in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(whole, chunked, rtol=3e-6, atol=3e-6)


def host(monkeypatch, physical_gb, commit_gb=200., offload_gb=4.):
    import core.training.base_trainer as trainer_module
    monkeypatch.setattr(trainer_module, 'host_memory_headroom_gb', lambda: (physical_gb, commit_gb))
    monkeypatch.setattr(ActivationDispatcher, 'predicted_offloadable', lambda self, *a, **k: offload_gb)


def begin(monkeypatch, physical, commit=200., **options):
    telemetry(monkeypatch, free=5.)
    host(monkeypatch, physical, commit)
    current = owner()
    vars(current).update(options)
    current.arch.activation_dispatch_workload = lambda *a: workload((1, 1, 1, 1))
    return BaseTrainer._activation_dispatch_begin(current, torch.zeros(4, 3, 32, 48))


@pytest.mark.parametrize('physical,expected', [(5., [4, 'offload', None]), (2.5, [4, 'escalate', 2]),
                                               (0.5, [4, 'escalate', 1])])
def test_offload_splits_rows_to_fit_free_host_ram(monkeypatch, capsys, physical, expected):
    cm, info = begin(monkeypatch, physical)
    assert info[2:5] == expected
    assert ('may page' in capsys.readouterr().out) == (physical < 1)
    cm.__exit__(None, None, None)


def test_disabled_split_pages_instead_of_stopping(monkeypatch, capsys):
    cm, info = begin(monkeypatch, 2.5, activation_dispatch_allow_batch_reduction=False)
    assert info[3] == 'offload' and 'may page' in capsys.readouterr().out
    cm.__exit__(None, None, None)


def test_offload_beyond_the_commit_limit_is_refused(monkeypatch):
    with pytest.raises(RuntimeError, match='page file'):
        begin(monkeypatch, 0.5, commit=3.)


def test_nothing_to_offload_skips_the_host_check_even_when_ram_is_exhausted(monkeypatch):
    telemetry(monkeypatch, free=5.)
    host(monkeypatch, -3., offload_gb=0.)
    current = owner()
    current.arch.activation_dispatch_workload = lambda *a: workload((1, 1, 1, 1))
    cm, info = BaseTrainer._activation_dispatch_begin(current, torch.zeros(4, 3, 32, 48))
    assert info[2] == 4
    cm.__exit__(None, None, None)
