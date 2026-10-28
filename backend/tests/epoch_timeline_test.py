"""Dataset-local counters and completed monitor boundaries are separate."""
from core.training.epoch_timeline import epoch_timeline, read_dataset_resets, PREFIX_BYTES


def test_unfinished_epoch_has_no_boundary():
    result = epoch_timeline([(0, 0, 1, 100)])
    assert result['epoch_boundaries'] == []
    assert result['epoch_context']['display_epoch'] == 1


def test_ordinary_resumes_do_not_increment_epoch():
    result = epoch_timeline([(0, 0, 1, 10), (1, 0, 11, 20), (2, 0, 21, 30)])
    assert result['epoch_boundaries'] == []
    assert result['epoch_context']['dataset_segment'] == 1
    assert result['epoch_context']['display_epoch'] == 1


def test_dataset_restart_keeps_local_budget_and_increments_display_epoch():
    result = epoch_timeline([(0, 0, 1, 100), (1, 0, 101, 120)],
                            [dict(resume_seq=1, step=100, local_epoch=1)])
    assert result['epoch_context'] == dict(display_epoch=2, dataset_epoch=1, dataset_segment=2, step=120)
    assert result['epoch_boundaries'] == [dict(epoch=0, step=100, display_epoch=1,
        next_epoch=2, kind='dataset_reset', segment=2)]


def test_natural_transition_after_reset_and_further_normal_resume():
    result = epoch_timeline([(0, 0, 1, 100), (1, 0, 101, 200), (1, 1, 201, 220), (2, 1, 221, 230)],
                            [dict(resume_seq=1, step=100, local_epoch=1)])
    assert [b['step'] for b in result['epoch_boundaries']] == [100, 200]
    assert result['epoch_context']['display_epoch'] == 3
    assert result['epoch_context']['dataset_epoch'] == 2


def test_repeated_resets_preserve_repeated_local_epoch_numbers():
    result = epoch_timeline([(0, 0, 1, 100), (1, 0, 101, 200), (2, 0, 201, 220)],
        [dict(resume_seq=1, step=100, local_epoch=1), dict(resume_seq=2, step=200, local_epoch=1)])
    assert [b['next_epoch'] for b in result['epoch_boundaries']] == [2, 3]
    assert result['epoch_context']['dataset_segment'] == 3


def test_rollback_prefers_active_session_not_stale_higher_step():
    result = epoch_timeline([(0, 0, 1, 100), (0, 1, 101, 200), (1, 0, 81, 95)], current_step=95)
    assert result['epoch_boundaries'] == []
    assert result['epoch_context']['display_epoch'] == 1
    assert result['epoch_context']['step'] == 95


def test_unproven_reset_is_not_invented():
    result = epoch_timeline([(0, 0, 1, 100)], [dict(resume_seq=1, step=100, local_epoch=1)])
    assert result['epoch_boundaries'] == []
    assert result['epoch_context']['dataset_segment'] == 1


def test_log_parser_requires_explicit_reset_and_metric_session(tmp_path):
    logs = tmp_path / 'logs'; logs.mkdir()
    (logs/'training_1.log').write_text('Mid-epoch resume: epoch 1, batch 1, step 10\nMetrics resume_seq = 1')
    path = logs/'training_2.log'
    path.write_text('Dataset changed with concept settings at a clean update seam; existing policy restarts dataset epoch bookkeeping at epoch 1.\n'
       'Concept settings changed at a verified fresh epoch boundary; starting epoch 1 with the new plan, keeping step 100 and optimizer.\n'
       'Metrics resume_seq = 2\nEpoch 1/20')
    expected = [dict(resume_seq=2, step=100, local_epoch=1)]
    assert read_dataset_resets(tmp_path) == expected
    with path.open('a') as stream:
        stream.write('\nEpoch 1/20 progress')
    assert read_dataset_resets(tmp_path) == expected
    path.write_text('Ordinary resume\nMetrics resume_seq = 2')
    assert read_dataset_resets(tmp_path) == []


def test_generic_reset_prefix_and_bounded_reads(tmp_path):
    logs = tmp_path/'logs'; logs.mkdir()
    path = logs/'training_1.log'
    path.write_text('global_step=30 and optimizer state, restarting epoch bookkeeping from a fresh boundary.\nMetrics resume_seq = 1')
    assert read_dataset_resets(tmp_path) == [dict(resume_seq=1, step=30, local_epoch=1)]
    path.write_text('x'*PREFIX_BYTES + '\nMetrics resume_seq = 2')
    assert read_dataset_resets(tmp_path) == []
    assert read_dataset_resets(tmp_path/'missing') == []


def test_sparse_metrics_use_last_observed_old_epoch_not_guessed_new_start():
    result = epoch_timeline([(0, 0, 1, 100), (0, 2, 220, 230)])
    assert result['epoch_boundaries'] == [dict(epoch=0, step=100, display_epoch=1,
        next_epoch=3, kind='epoch', segment=1)]
