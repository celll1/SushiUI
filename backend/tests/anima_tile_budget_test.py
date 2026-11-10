"""Adaptive plans keep native stagewise geometry, configuration and replay aligned."""

import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from anima_partition_experiments_test import owner
from anima_stagewise_contract_test import configure
from anima_stagewise_test import model_for_test
from core.models.anima.partition_training import (
    activation_workload, preflight_tile_buckets, region_count, training_plan, validate_training_options,
)
from core.training.bucketing import BucketManager, BucketResolution
from core.training.partition.core import validate_partition_regions
from core.training.partition.tile_budget import tile_candidates


def settings(**changes):
    return dict(dict(enable_bucketing=True, bucket_strategy='resize', multi_resolution_mode='max',
                     train_unet=True, dit_partition_training_enabled=True, dit_partition_mode='tile_budget',
                     dit_partition_full_frame_max_tokens=4096, dit_partition_halo_tokens=0,
                     anima_partition_execution='stagewise', anima_partition_max_regions=16,
                     anima_partition_tile_budgets=[dict(max_tokens=3500, weight=3), dict(max_tokens=1600, weight=1)]),
                **changes)


@pytest.mark.parametrize('height,width,budget,count', [
    (96, 96, 3500, 3), (96, 96, 1600, 6), (96, 96, 1200, 8), (96, 96, 576, 16),
    (96, 48, 1600, 3), (48, 96, 1600, 3), (46, 98, 1000, 5),
])
def test_aligned_minimal_layouts(height, width, budget, count):
    variants = tile_candidates(height, width, budget, 16, .35, .65)
    assert variants
    assert not tile_candidates(height, width, budget, count - 1, .35, .65)
    assert all(len(plan.regions) == count for plan in variants)
    for plan in variants:
        assert plan.largest_input_tokens <= budget
        validate_partition_regions(height, width, plan.regions)
        assert all(region.input == region.core for region in plan.regions)
        assert all(not (value % 2) for region in plan.regions for value in (
            region.core.top, region.core.left, region.core.bottom, region.core.right))


def test_preflight_selection_replay_and_admission_use_one_plan(capsys):
    config = settings(anima_partition_tile_budgets=[dict(max_tokens=n, weight=1) for n in (4800, 3500, 1600, 100)])
    model = model_for_test(False)
    configure(model)
    trainer = owner(config, model)
    trainer.log_prefix = '[synthetic]'
    manager = BucketManager([1024, 1536], divisibility=32)
    manager.buckets = {BucketResolution(n, n): [{}] for n in (992, 1024, 1056, 1536)}
    preflight_tile_buckets(trainer, manager)
    assert '1536x1536' in capsys.readouterr().out
    assert [len(plans[0].regions) for _, plans in trainer._anima_tile_budget_catalog[96, 96]] == [2, 3, 6]
    for n in (62, 64):
        assert region_count(trainer, torch.empty(1, 4, n * 2, n * 2)) == 1
    assert region_count(trainer, torch.empty(1, 4, 132, 132)) > 1
    clean = torch.empty(1, 4, 192, 192)
    state = random.getstate()
    seen = set()
    for step in range(40):
        trainer._current_epoch = 3
        trainer._current_batch_position = step
        plan = training_plan(trainer, clean)
        assert training_plan(trainer, clean) is plan
        assert region_count(trainer, clean) == len(plan.regions)
        assert activation_workload(trainer, clean).height == 192
        seen.add(plan.regions)
        trainer._anima_tile_budget_batch = None
        assert training_plan(trainer, clean) == plan
    assert random.getstate() == state
    assert {len(regions) for regions in seen} == {2, 3, 6}
    assert len(seen) > 3
    with pytest.raises(ValueError, match='outside preflight'):
        region_count(trainer, torch.empty(1, 4, 192, 196))
    trainer.config = settings(anima_partition_tile_budgets=[dict(max_tokens=100, weight=1)])
    with pytest.raises(ValueError, match='cannot fit 66x66'):
        preflight_tile_buckets(trainer, manager)


@pytest.mark.parametrize('change', [
    {'crop_augment_enable': True}, {'res_curriculum_enable': True}, {'danbooru_aug_enable': True},
    {'enable_bucketing': False}, {'bucket_strategy': 'random_crop'}, {'multi_resolution_mode': 'random'},
    {'anima_partition_execution': 'local'}, {'anima_partition_max_regions': 17},
    {'anima_partition_tile_budgets': [dict(max_tokens=4096, weight=float('inf'))]},
    {'anima_partition_tile_budgets': [dict(max_tokens=4096, weight=1)] * 2},
])
def test_invalid_contracts_reject_at_configuration(change):
    with pytest.raises(ValueError, match='tile_budget|tile budget'):
        validate_training_options(settings(**change), method='full_finetune')


def test_api_and_yaml_roundtrip():
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import _build_train_section

    request = dict(settings(**mix_settings()), base_model_path='synthetic.safetensors',
                   training_method='full_finetune', total_steps=1)
    with patch('core.model_loader.ModelLoader.detect_model_type', return_value='anima'):
        config = TrainingRunCreateRequest(**request).model_dump()
    build = lambda params: _build_train_section(params, total_steps=1, epochs=None, train_unet=True,
                                               train_text_encoder=False, arch='anima')
    train = build(config)
    assert train['dit_partition_mode'] == 'tile_budget'
    assert train['anima_partition_tile_budgets'] == request['anima_partition_tile_budgets']
    assert train['anima_partition_max_regions'] == 16
    assert train['anima_partition_full_frame_mix_probability'] == .5
    assert train['anima_partition_full_frame_mix_max_tokens'] == 9216
    assert 'anima_partition_tile_budgets' not in build(dict(config, dit_partition_mode='token_threshold'))
    with patch('core.model_loader.ModelLoader.detect_model_type', return_value='sdxl'):
        with pytest.raises(ValueError, match='requires Anima'):
            TrainingRunCreateRequest(**request)


def test_continue_existing_stagewise_cfg_experiment(tmp_path):
    from core.training.anima_experiments import Experiments

    reference = tmp_path / 'immutable.safetensors'
    reference.write_bytes(b'synthetic reference for digest validation')
    model = model_for_test(False)
    configure(model)
    config = settings(anima_cfg_penalty_enabled=True, anima_input_jitter_mode='mismatch',
                      anima_experiment_reference_path=str(reference))
    trainer = SimpleNamespace(arch=SimpleNamespace(name='anima'), trains_base_weights=True,
                              output_dir=tmp_path / 'run', cfg_null_drop_rate=lambda: .1,
                              transformer_original=model)
    trainer.config = dict(config, dit_partition_mode='token_threshold')
    previous = Experiments(trainer)
    previous.restore(None, reference)
    previous.draw('pair', 4)
    previous.draw('jitter', 4)
    previous.projections = {'example': 11}
    checkpoint = previous.state()

    trainer.config = config
    adaptive = Experiments(trainer)
    adaptive.restore(checkpoint)
    assert adaptive.projections == previous.projections
    assert torch.equal(adaptive.draw('pair', 4), previous.draw('pair', 4))
    assert torch.equal(adaptive.draw('jitter', 4), previous.draw('jitter', 4))
    state = adaptive.state()
    restored = Experiments(trainer)
    restored.restore(state)
    assert restored.counters == adaptive.counters
    assert state['contract']['partition']['plan']['tile_budgets'] == [[3500, 3], [1600, 1]]

    trainer.config = dict(config, anima_partition_max_regions=12)
    with pytest.raises(ValueError, match='changed across resume'):
        Experiments(trainer).restore(state)
    trainer.config = dict(config, anima_cfg_pair_probability=.9)
    with pytest.raises(ValueError, match='changed across resume'):
        Experiments(trainer).restore(checkpoint)

    trainer.config = dict(config, dit_partition_mode='token_threshold', **mix_settings())
    mixed = Experiments(trainer)
    mixed.restore(checkpoint)
    assert mixed.counters == checkpoint['counters']
    assert mixed.partition_contract['plan']['full_frame_mix'] == dict(probability=.5, max_tokens=9216)
    trainer.config = dict(config, dit_partition_mode='token_threshold')
    Experiments(trainer).restore(mixed.state())


def mix_settings():
    return dict(activation_dispatch_enable=True, anima_partition_full_frame_mix_probability=.5,
                anima_partition_full_frame_mix_max_tokens=9216)


@pytest.mark.parametrize('mode', ['token_threshold', 'tile_budget'])
def test_full_frame_mix_is_deterministic_within_the_band(mode):
    model = model_for_test(False)
    configure(model)
    config = settings(dit_partition_mode=mode, **mix_settings())
    trainer = owner(config, model)
    restored = owner(config, model)
    small = torch.empty(1, 4, 128, 128)
    large = torch.empty(1, 4, 192, 192)
    above = torch.empty(1, 4, 192, 196)
    selected = []
    state = random.getstate()
    for index in range(400):
        trainer._current_batch_position = restored._current_batch_position = index
        assert region_count(trainer, small) == 1
        assert region_count(trainer, above) > 1
        count = region_count(trainer, large)
        assert region_count(restored, large) == count
        selected.append(count == 1)
    assert .42 < sum(selected) / len(selected) < .58
    assert random.getstate() == state


@pytest.mark.parametrize('free,expected_regions', [(20., 1), (8., 2)])
def test_activation_dispatch_decides_mixed_full_frame_before_forward(monkeypatch, free, expected_regions):
    from core.training.arch.anima import AnimaArchHandler
    from core.training.base_trainer import BaseTrainer
    from iris_3b_activation_dispatch_test import owner as dispatch_owner, telemetry

    telemetry(monkeypatch, free=free)
    current = dispatch_owner(is_anima=True)
    current.arch = AnimaArchHandler()
    current.config = settings(dit_partition_mode='token_threshold', **mix_settings())
    current.config['anima_partition_full_frame_mix_probability'] = 1.
    current.activation_dispatch_seed_coef = .0001
    current.activation_dispatch_allow_batch_reduction = False
    current.transformer = model_for_test(False)
    configure(current.transformer)
    current.training_dtype = torch.bfloat16
    metrics = {}
    current.log_extra_metric = metrics.__setitem__
    clean = torch.empty(4, 4, 192, 192)
    assert region_count(current, clean) == 1
    cm, info = BaseTrainer._activation_dispatch_begin(current, clean)
    cm.__exit__(None, None, None)
    assert region_count(current, clean) == region_count(current, clean[:1]) == expected_regions
    assert info[4] is None
    assert info[-1].sequential == (expected_regions > 1)
    assert metrics['anima_full_frame_mix'] == (expected_regions == 1)
    assert metrics['anima_full_frame_mix_admission_split'] == (expected_regions > 1)
    current._current_batch_position = 1
    assert region_count(current, clean) == 1


def test_large_full_frame_uses_partition_checkpoint_policy_only():
    from core.models.anima.checkpointing import configure as configure_checkpointing
    from core.models.anima.partition_training import mixed_full_frame_checkpoint_scope

    model = model_for_test(True)
    configure(model)
    config = settings(dit_partition_mode='token_threshold', dit_gradient_checkpointing_blocks=4,
                      dit_partition_gradient_checkpointing_blocks=7, **mix_settings())
    config['anima_partition_full_frame_mix_probability'] = 1.
    configure_checkpointing(model, config)
    trainer = owner(config, model)
    active = lambda: sum(block.gradient_checkpoint_mode != 'none' for block in model.blocks)
    with mixed_full_frame_checkpoint_scope(trainer, torch.empty(1, 4, 128, 128)):
        assert active() == 4
    with mixed_full_frame_checkpoint_scope(trainer, torch.empty(1, 4, 192, 192)):
        assert active() == 7
    assert active() == 4


@pytest.mark.parametrize('change', [
    {'dit_partition_mode': 'fixed'}, {'anima_partition_execution': 'local'},
    {'activation_dispatch_enable': False}, {'anima_partition_full_frame_mix_probability': float('nan')},
    {'anima_partition_full_frame_mix_max_tokens': 4096}, {'anima_partition_full_frame_mix_max_tokens': None},
])
def test_incompatible_mix_settings_are_rejected(change):
    config = settings(**(dict(mix_settings(), dit_partition_mode='token_threshold') | change))
    with pytest.raises(ValueError, match='full-frame mix'):
        validate_training_options(config, method='full_finetune')
