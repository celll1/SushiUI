"""Observe real CPU training, prefill and finite optimizer-update instrumentation."""

import json

from core.training import startup_timing


def test_real_tiny_training_finishes_timing_after_applied_update(tmp_path,monkeypatch):
    from concept_multiplier_ming_trainer_test import test_real_ming_multiplier_resume_matches_continuous
    rows=[]
    watch=startup_timing.StartupTiming(emit=rows.append)
    token=startup_timing._active.set(watch)
    try:
        test_real_ming_multiplier_resume_matches_continuous(tmp_path,monkeypatch,'swap_onthefly',False,False)
    finally:
        startup_timing._active.reset(token)
    events=[json.loads(row.split(' ',1)[1]) for row in rows]
    finished=[row for row in events if row['phase']=='first_optimizer_update']
    assert watch.finished and len(finished)==1
    assert finished[0]['step']>0 and finished[0]['event']=='completed'
    phases={row['phase'] for row in events}
    assert {'trainer_construct','model_components','optimizer_setup','concept_count_preview'}<=phases
    assert all('image_path' not in row for row in events)
