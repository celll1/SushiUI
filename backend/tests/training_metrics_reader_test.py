"""Pure CPU sampling checks, including sparse/rollback fidelity and bounds."""
from datetime import datetime
from api.training_metrics_reader import SeriesSampler


def sampler(limit=10, end=1000):
    return SeriesSampler(limit, 1, end)


def test_sparse_points_are_not_selected_by_dense_loss_steps():
    series = sampler()
    for step in range(100, 1001, 100):
        series.add(step, 0, step / 1000, None)
    assert [p['step'] for p in series.finish()] == list(range(100, 1001, 100))


def test_dense_extrema_latest_and_rollback_endpoints_survive():
    series = sampler()
    for step in range(1, 1001):
        series.add(step, 0, -500 if step == 333 else 500 if step == 667 else 1, None)
        if 500 <= step <= 600:
            series.add(step, 1, 2, None)
    points = series.finish()
    keys = {(p['resume_seq'],p['step']) for p in points}
    assert {(0,1),(0,1000),(0,333),(0,667),(1,500),(1,600)} <= keys
    assert len(points) <= 2 * series.bins + 2 * len(series.edges)
    assert [(p['step'],p['resume_seq']) for p in points] == sorted((p['step'],p['resume_seq']) for p in points)


def test_invalid_values_are_omitted_but_zero_false_and_metadata_survive():
    series = sampler()
    for step, value in enumerate([None, float('nan'), float('inf'), 'bad', {}, 0, False],1):
        series.add(step, 2, value, datetime(2026,1,2))
    points = series.finish()
    assert [p['value'] for p in points] == [0, False]
    assert all(p['timestamp']=='2026-01-02T00:00:00' and p['resume_seq']==2 for p in points)


def test_tiny_budget_remains_bounded_with_session_anchors():
    series = sampler(limit=1)
    for step in range(1,1001):
        series.add(step,0,step,None)
    assert [p['step'] for p in series.finish()] == [1,1000]
