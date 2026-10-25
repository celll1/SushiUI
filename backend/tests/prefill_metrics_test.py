"""Bounded host summaries do not expose source paths or consume training RNG."""
import importlib.util
import json
from pathlib import Path

import pytest

from core.training import startup_timing
from core.training.prefill_metrics import prefill_workload,prefill_work,prefill_count,prefill_image


@pytest.mark.parametrize('failure',[None,KeyboardInterrupt])
def test_workload_reports_counts_geometry_and_preserves_exceptions(failure):
    rows=[];timing=startup_timing.StartupTiming(emit=rows.append);token=startup_timing._active.set(timing)
    def invoke():
        with prefill_workload('latent_swap_prefill'):
            for _ in range(2):prefill_image('private/source.png',1024,512)
            prefill_count('vae_cache_hits')
            with prefill_work('decode_wait'):pass
            if failure:raise failure('synthetic stop')
    try:
        if failure:
            with pytest.raises(failure):invoke()
        else:invoke()
    finally:startup_timing._active.reset(token)
    assert len(rows)==1 and 'private/source.png' not in rows[0]
    row=json.loads(rows[0].split(' ',1)[1]);data=row['workload']
    assert data['counts']['image_requests']==2 and data['counts']['target_pixels']==1024*512*2
    assert data['unique_sources']==1 and data['shapes']=={'1024x512':2}
    assert data['operations']['decode_wait']['calls']==1
    spec=importlib.util.spec_from_file_location('startup_report',Path(__file__).parents[2]/'tools/report_training_startup.py')
    report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
    assert report.summarize(rows)['workloads'][0]['counts']['image_requests']==2


def test_inactive_workload_and_shape_bound():
    token=startup_timing._active.set(None)
    try:
        with prefill_workload('off'):
            with prefill_work('off'):prefill_image('ignored',1,1)
    finally:startup_timing._active.reset(token)
    rows=[];timing=startup_timing.StartupTiming(emit=rows.append);token=startup_timing._active.set(timing)
    try:
        with prefill_workload('bounded'):
            for index in range(8193):prefill_image(index,1+index%65,1)
    finally:startup_timing._active.reset(token)
    data=json.loads(rows[0].split(' ',1)[1])['workload']
    assert data['unique_sources']==8192 and data['unique_sources_capped']
    assert len(data['shapes'])==65 and data['shapes']['other']>0
