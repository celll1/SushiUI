"""Collect the fixed planning restart profiles; CPU dry runs are not acceptance."""
import argparse
import json
import math
from pathlib import Path
import re

from collect_prefill_gpu import deterministic_equivalence,finite,numeric_gate,require


def collect(batch,receipts,logs,recompute,calibration=None,*,deterministic_controls=None):
    proof=deterministic_equivalence(deterministic_controls,recompute) if deterministic_controls is not None else None
    numerical={}
    require(batch['execute'] and batch['complete'],'Physical planning batch required')
    require(batch['lifecycle_posts']==0,'Planning batch changed production lifecycle')
    cases=batch['cases'];expected={'full_metadata-'+name for name in ('recompute','cold','restored')}|{'subset-cold','subset-restored'}
    require({row['label'] for row in cases}==expected and len(cases)==5,'Fixed planning matrix changed')
    for case in cases:
        receipt=receipts[case['label']];finite(receipt)
        require(case['state']=='passed' and case['exit_code']==0 and receipt['execute'] and receipt['complete'],'Incomplete planning case')
        require(receipt['planning_policy']==case['policy'] and receipt['hub_upload_disabled'],'Policy/upload isolation mismatch')
        require(receipt['planning_cache_suppressed']==(case['policy']=='recompute'),'Wrong cache policy')
        counts=re.findall(r'Named optimizer state load OK[^\n]*: (\d+) tensor\(s\) restored, (\d+) start fresh',logs[case['label']])
        require(counts and tuple(map(int,counts[-1]))==(942,0),'Named optimizer state not restored')
        require('Multiscale CNN epsilon=1e-10: 194 FP32 tensors' in logs[case['label']],'CNN epsilon scope changed')
        require(receipt['source_step']==recompute['source_step'] and receipt['optimizer_restored']==942,'Wrong protected source')
        require(receipt['plans'] and receipt['preview_counts'],'Missing plan/count proof')
        require(receipt['runtime_source_sha256']==recompute['runtime_source_sha256'],'Runtime sources differ')
        require(receipt['peak_vram_allocated']>0 and case['driver_samples'],'Missing memory measurements')
        events=receipt['planning_cache_events']
        if case['policy']=='restored':
            require(any(row==dict(kind='counts',status='hit') for row in events),'Warm counts missed')
            require(any(row==dict(kind='epoch',status='hit') for row in events),'Warm epoch missed')
            require(receipt.get('planning_cache_import'),'No imported cold payload')
        if case['case']=='full_metadata':
            require(receipt['metadata_boundary_reached'] and not receipt['updates'] and not receipt['encodings'],'Full metadata crossed pixel boundary')
        else:
            require(len(receipt['updates'])==2,'Missing actual updates')
            for field in ('initial_weights_hash','initial_optimizer_hash','input_hashes','updates'):
                require(receipt[field]==recompute[field],'Subset start/input/RNG/loss mismatch: '+field)
            keys=('method','output_hash','preprocessing_hash','rng_before','rng_after')
            summarize=lambda value:[{key:row[key] for key in keys} for row in value['encodings']]
            require(summarize(receipt)==summarize(recompute),'Subset encoding/RNG mismatch')
            require(receipt['concept_plan_state']==recompute['concept_plan_state'] and
                receipt['preview_counts']==recompute['preview_counts'],'Subset original plan/count mismatch')
            for field in ('numeric_comparison','optimizer_floating_storage_comparison'):
                require(field in receipt,'Missing numerical result')
                numerical.setdefault(case['label'],{})[field]=numeric_gate(receipt[field],
                    calibration[field] if calibration else dict(max_abs=0.,rms=0.),
                    equivalence=proof if case['policy']=='restored' else None)
    full=[receipts['full_metadata-'+name] for name in ('recompute','cold','restored')]
    require(all(row['plans']==full[0]['plans'] and row['preview_counts'][-1]==full[0]['preview_counts'][-1] for row in full),'Admitted full plan/count mismatch')
    require(all(row['concept_plan_state']==full[0]['concept_plan_state'] and row['evidence_identity']==full[0]['evidence_identity'] for row in full),'Full state or frozen metadata changed')
    subset=[receipts['subset-'+name] for name in ('cold','restored')]
    require(subset[0]['plans']==subset[1]['plans'] and subset[0]['preview_counts']==subset[1]['preview_counts'],'Subset plan mismatch')
    return dict(accepted=True,scope='Full scalar metadata to pixel boundary; actual two-update subset; no full-trajectory claim',
        numerical=numerical,deterministic_equivalence=proof,
        full_metadata={name:dict(elapsed_s=receipts['full_metadata-'+name]['elapsed_without_diagnostics_s'],
            peak_allocated=receipts['full_metadata-'+name]['peak_vram_allocated'],
            peak_reserved=receipts['full_metadata-'+name]['peak_vram_reserved'],
            host_memory=receipts['full_metadata-'+name]['host_memory'],
            phases=receipts['full_metadata-'+name]['startup_events'],
            cache_events=receipts['full_metadata-'+name]['planning_cache_events'],
            cache_bytes=receipts['full_metadata-'+name]['planning_cache_bytes']) for name in ('recompute','cold','restored')},
        subset={name:dict(first_update_s=receipts['subset-'+name]['first_update_elapsed_s'],
            numeric_comparison=receipts['subset-'+name].get('numeric_comparison'),
            optimizer_floating_storage=receipts['subset-'+name].get('optimizer_floating_storage_comparison')) for name in ('cold','restored')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deterministic-controls',type=Path)
    args=parser.parse_args();batch=json.loads(args.batch.read_text(encoding='utf-8'))
    rows={row['label']:json.loads(Path(row['receipt']).read_text(encoding='utf-8')) for row in batch['cases']}
    logs={row['label']:(args.batch.parent/(row['label']+'.log')).read_text(encoding='utf-8',errors='replace') for row in batch['cases']}
    calibration=json.loads(Path(batch['calibration_receipt']).read_text(encoding='utf-8')) if batch.get('calibration_receipt') else None
    controls=json.loads(args.deterministic_controls.read_text(encoding='utf-8')) if args.deterministic_controls else None
    result=collect(batch,rows,logs,json.loads(Path(batch['recompute_subset_receipt']).read_text(encoding='utf-8')),calibration,
        deterministic_controls=controls)
    if args.output.exists():raise FileExistsError(args.output)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('PLANNING_GPU_ACCEPTED')


if __name__=='__main__':main()
