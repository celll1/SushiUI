"""Validate fixed prefill receipts and separate quiet speed from diagnostic parity."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

from prefill_probe_support import BASELINE,PROFILES,METHODS


def require(condition,message):
    if not condition:raise ValueError(message)


def finite(value):
    if isinstance(value,float):require(math.isfinite(value),'Nonfinite receipt value')
    elif isinstance(value,dict):
        for item in value.values():finite(item)
    elif isinstance(value,list):
        for item in value:finite(item)


def phase_time(receipt):
    rows=[row for row in receipt['startup_events'] if row['event']=='end' and row['phase']=='initial_encoder_prefill']
    require(len(rows)==1,'Missing/duplicate combined prefill span')
    require(rows[0]['outcome']=='completed','Prefill did not complete')
    require(rows[0]['wall_s']>0,'Invalid prefill duration')
    return rows[0]['wall_s']


def numeric_gate(measured,calibration,*,equivalence=None):
    finite(measured);finite(calibration)
    require(all(calibration[key]>=0 for key in ('max_abs','rms')),'Negative calibration error')
    limits={key:max(floor,2*calibration[key]) for key,floor in (('max_abs',1e-7),('rms',1e-9))}
    passed=all(0<=measured[key]<=limits[key] for key in limits)
    if not passed:
        require(equivalence is not None and equivalence.get('weights_optimizer_bitwise') is True
            and equivalence.get('inputs_encoding_rng_loss_exact') is True,'Numeric error exceeds calibrated old/old bounds')
        require(0<=measured['rms']<=limits['rms'],'RMS exceeds calibrated old/old bounds')
        require(measured.get('elements',0)>0 and measured['max_abs']/math.sqrt(measured['elements'])<=measured['rms']*(1+1e-9),
            'Inconsistent numerical aggregate')
    return dict(measured=measured,old_old=calibration,limits=limits,independent_bound_passed=passed,
        acceptance='independent_bounds' if passed else 'deterministic_exact_control_and_strict_rms')


def deterministic_equivalence(controls,reference):
    require(set(controls)=={'baseline','telemetry','restored'},'Three targeted deterministic controls required')
    require(controls['baseline']['profile']=='baseline' and controls['telemetry']['profile']=='telemetry'
        and controls['restored']['profile']=='combined' and controls['restored'].get('planning_policy')=='restored',
        'Wrong deterministic control profiles')
    require(all(dict(kind=kind,status='hit') in controls['restored']['planning_cache_events'] for kind in ('counts','epoch')),
        'Deterministic restore did not use cached plans')
    baseline=controls['baseline']
    fields=('initial_weights_hash','initial_optimizer_hash','input_hashes','updates','runtime_source_sha256','evidence_identity','source_step')
    encode=lambda row:[{key:item[key] for key in ('method','output_hash','preprocessing_hash','rng_before','rng_after')} for item in row['encodings']]
    for name,row in controls.items():
        finite(row)
        require(row['complete'] and row['execute'] and row['detailed_payload_checks'],'Executed diagnostic controls required')
        flags=row.get('determinism_diagnostic',{})
        require(all(flags.get(key) is True for key in ('torch_algorithms','cudnn','flash_backward','not_speed_evidence'))
            and flags.get('production_defaults_changed') is False,'Deterministic kernel diagnostic missing')
        require(len(row['updates'])==2 and row['optimizer_restored']==942,'Control updates/state missing')
        require(all(row[key]==baseline[key]==reference[key] for key in fields),'Control source/input/RNG/loss changed')
        require(encode(row)==encode(baseline)==encode(reference),'Control encoder payload changed')
        for key in ('final_weights_hash','final_optimizer_hash'):
            require(isinstance(row[key],str) and len(row[key])==64 and row[key]==baseline[key],'Control learned payload not bitwise equal')
        if name!='baseline':
            require(row['numeric_comparison']['max_abs']==row['numeric_comparison']['rms']==0
                and row['optimizer_numeric_comparison']['max_abs']==0,'Control numerical comparison is not exact')
    return dict(scope='Same-source two-update deterministic controls; default backward max guard remains separately reported',
        weights_optimizer_bitwise=True,inputs_encoding_rng_loss_exact=True,production_defaults_changed=False,
        final_weights_hash=baseline['final_weights_hash'],final_optimizer_hash=baseline['final_optimizer_hash'])


def collect(batch,receipts,logs,*,deterministic_controls=None):
    finite(batch)
    require(batch.get('execute') and batch.get('complete'),'Physical completed batch required; plans/CPU dry runs are not GPU evidence')
    require(batch['baseline']==BASELINE and batch['lifecycle_posts']==0,'Batch source/lifecycle contract changed')
    cases=batch['cases'];labels=[row['label'] for row in cases]
    require(len(labels)==len(set(labels)),'Duplicate case labels')
    expected={'diagnostic-'+name for name in PROFILES}|{f'quiet-{i}-{name}' for i in range(3) for name in ('baseline','combined')}|{'micro','ownership'}
    require(set(labels) in (expected,expected|{'calibration-baseline'}),'Incomplete or expanded fixed GPU matrix')
    quiet_order=[row['label'] for row in cases if row['measurement']=='quiet']
    require(quiet_order==[f'quiet-{i}-{name}' for i in range(3) for name in (('baseline','combined') if i%2==0 else ('combined','baseline'))],
        'Quiet repetitions are not alternating as planned')
    old=receipts['diagnostic-baseline'];reference_source=old['runtime_source_sha256'];reference_evidence=old['evidence_identity']
    proof=deterministic_equivalence(deterministic_controls,old) if deterministic_controls is not None else None
    enc=lambda row:[{key:entry[key] for key in ('method','output_hash','preprocessing_hash','rng_before','rng_after')} for entry in row['encodings']]
    for row in cases:
        label=row['label'];receipt=receipts[label];finite(receipt)
        require(row['state']=='passed' and row['exit_code']==0 and receipt['complete'] and receipt['execute'],'Failed/incomplete GPU case: '+label)
        if label in ('micro','ownership'):
            require(receipt['allocated_after']==receipt['reserved_after']==0,'Synthetic CUDA allocations leaked')
            require(len(receipt['cases'])==(5 if label=='micro' else 6),'Incomplete micro/ownership cases')
            if label=='micro':require(all(case['exact'] for case in receipt['cases']),'Microcase parity failed')
            else:require(all(case['state_exact'] and case['next_update_finite'] for case in receipt['cases']),'Ownership state/update failed')
            continue
        require(receipt['profile']==row['profile'] and receipt['measurement']==row['measurement'],'Profile receipt mismatch')
        require(receipt.get('planning_cache_suppressed') is True,'Planning cache contaminated prefill attribution')
        profile=row['profile']
        require(receipt['profile_flags']==dict(baseline=profile=='baseline',decode=profile in ('decode','combined'),
            host_key=profile in ('key','combined'),workload=profile!='baseline'),'Wrong profile switches')
        require(receipt['baseline_binding']['ref']==BASELINE and receipt['baseline_binding']==old['baseline_binding'],'Baseline binding mismatch')
        require(set(receipt['baseline_binding']['methods'])==set(METHODS) and len(receipt['baseline_binding']['encoder_reuse_sha256'])==64,
            'Incomplete baseline method/cache dependency binding')
        require(receipt['runtime_source_sha256']==reference_source and receipt['evidence_identity']==reference_evidence,'Source/fixture/state changed across cases')
        require(receipt['source_step']==old['source_step'] and receipt['optimizer_restored']==942,'Source step/named optimizer mismatch')
        require(receipt['constructor_admission']['epsilon']==1e-10,'CNN epsilon not preserved')
        require(receipt['image_admission']==old['image_admission'] and len(receipt['image_admission'])>0 and
            all(item['rating']=='general' for item in receipt['image_admission']),'Image admission/bytes changed')
        require(len(receipt['updates'])==2 and all(math.isfinite(value) for update in receipt['updates'] for value in update.values()),'Missing/nonfinite updates')
        require(receipt['peak_vram_allocated']>0 and receipt['peak_vram_reserved']>=receipt['peak_vram_allocated'],'Invalid allocator peaks')
        require(receipt['host_memory']['peak_rss_bytes']>0 and len(row['driver_samples'])>0,'Missing host/driver memory samples')
        phase_time(receipt)
        require(receipt['first_update_elapsed_s']>0,'Missing first update timing')
        counts=re.findall(r'Named optimizer state load OK[^\n]*: (\d+) tensor\(s\) restored, (\d+) start fresh',logs[label])
        require(counts and tuple(map(int,counts[-1]))==(942,0),'Missing 942 restored/0 fresh evidence')
        require('Multiscale CNN epsilon=1e-10: 194 FP32 tensors' in logs[label],'Missing CNN FP32 ownership proof')
        if row['measurement']=='quiet':
            require(not receipt['detailed_payload_checks'] and receipt['initial_weights_hash'] is None,'Quiet case contains heavy payload diagnostics')
        else:
            require(receipt['detailed_payload_checks'],'Diagnostic case disabled checks')
            for key in ('initial_weights_hash','initial_optimizer_hash','input_hashes','updates'):
                require(receipt[key]==old[key] and receipt[key] is not None,'Input/start state/loss mismatch: '+key)
            require(enc(receipt)==enc(old),'Encoded payload or RNG stream changed')
            require(any(entry['method']=='encode_image' and entry['preprocessing_hash'] for entry in receipt['encodings']),
                'No processed-pixel/geometry proof')
            if profile!='baseline':
                workload=[entry['workload'] for entry in receipt['startup_events'] if entry['event']=='workload' and entry['phase']=='latent_swap_prefill']
                require(len(workload)==1,'Missing latent workload summary')
                counts=workload[0]['counts'];require(counts['image_requests']>0,'No image workload')
                require((counts.get('decode_submitted',0)>0)==(profile in ('decode','combined')),'Decode profile was not actually used')
                require((counts.get('vae_host_fingerprints',0)>0)==(profile in ('key','combined')),'Host-key profile was not actually used')
            require(len(receipt['input_hashes'])==2 and receipt['final_weights_hash']!=receipt['initial_weights_hash'],'Missing actual updates/input proofs')
            require(receipt['moment_parking'] and all(case['devices_exact'] and case['values_checked'] and case['values_exact'] for case in receipt['moment_parking']),
                'Moment parking was not checked exactly')
    differing=[name for name in PROFILES[1:] if receipts['diagnostic-'+name]['final_weights_hash']!=old['final_weights_hash']]
    calibration=receipts.get('calibration-baseline')
    require(not differing or calibration is not None,'Independent backward differs; old/old calibration is required')
    zeros=dict(max_abs=0.,rms=0.)
    numerical={}
    for name in PROFILES[1:]:
        receipt=receipts['diagnostic-'+name]
        scoped_proof=proof if name in ('telemetry','combined') else None
        bounds=numeric_gate(receipt['numeric_comparison'],calibration['numeric_comparison'] if calibration else zeros,equivalence=scoped_proof)
        floats=numeric_gate(receipt['optimizer_floating_storage_comparison'],calibration['optimizer_floating_storage_comparison'] if calibration else zeros,equivalence=scoped_proof)
        require(receipt['optimizer_numeric_comparison']['param_groups_exact'] and receipt['optimizer_numeric_comparison']['steps_exact'],
            'Optimizer groups or step counters changed')
        numerical[name]=dict(weights=bounds,optimizer_floating_storage=floats,
            raw_optimizer_storage=receipt['optimizer_numeric_comparison'],scope='Raw integer codes are informational, not dequantized moment error')
    quiet={}
    for name in ('baseline','combined'):
        values=[receipts[f'quiet-{i}-{name}'] for i in range(3)]
        quiet[name]=dict(prefill_s=statistics.median(phase_time(row) for row in values),
            first_update_s=statistics.median(row['first_update_elapsed_s'] for row in values),
            allocated_peak_bytes=max(row['peak_vram_allocated'] for row in values),
            reserved_peak_bytes=max(row['peak_vram_reserved'] for row in values),
            host_peak_rss_bytes=max(row['host_memory']['peak_rss_bytes'] for row in values),
            driver_peak_mib=max(sample['memory_mib'] for i in range(3) for sample in next(row for row in cases if row['label']==f'quiet-{i}-{name}')['driver_samples']))
    reductions={key:100*(1-quiet['combined'][key]/quiet['baseline'][key]) for key in ('prefill_s','first_update_s')}
    diagnostics={name:dict(prefill_s=phase_time(receipts['diagnostic-'+name]),
        first_update_s=receipts['diagnostic-'+name]['first_update_elapsed_s'],
        cuda_stream_spans_s=receipts['diagnostic-'+name]['cuda_stream_spans_s'],
        workloads=[row['workload'] for row in receipts['diagnostic-'+name]['startup_events'] if row['event']=='workload']) for name in PROFILES}
    return dict(accepted=True,baseline=BASELINE,cases=len(cases),quiet=quiet,reduction_percent=reductions,
        adoption=dict(prefill_median_improved=reductions['prefill_s']>0,first_update_median_improved=reductions['first_update_s']>0,production_adopted=False),
        diagnostic=diagnostics,numerical=numerical,deterministic_equivalence=proof,source_sha256=reference_source,evidence_identity=reference_evidence,
        scope='Matched admitted subset and two updates; not long-run training/quality or production recovery proof. Quiet times are raw host spans; driver includes other resident clients; CUDA spans include idle gaps.')


def markdown(result):
    lines=['# Prefill GPU comparison','',result['scope'],'',
        '| Quiet median / peak | Baseline | Combined |','|---|---:|---:|']
    for key in ('prefill_s','first_update_s','allocated_peak_bytes','reserved_peak_bytes','host_peak_rss_bytes','driver_peak_mib'):
        lines.append(f'| {key} | {result["quiet"]["baseline"][key]:.6f} | {result["quiet"]["combined"][key]:.6f} |')
    lines+=['','Diagnostic passes establish parity and attribution; their durations are not used for speed adoption.',
        'Independent backward is bounded by calibrated old/old errors; integer optimizer codes are not dequantized moment differences.','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--deterministic-controls',type=Path,help='Private JSON mapping baseline/telemetry/restored to executed diagnostic receipts')
    args=parser.parse_args()
    if args.output.exists() or args.output.with_suffix('.md').exists():raise FileExistsError('Fresh report paths required')
    batch=json.loads(args.batch.read_text(encoding='utf-8'))
    receipts={row['label']:json.loads(Path(row['receipt']).read_text(encoding='utf-8')) for row in batch['cases']}
    logs={row['label']:(args.batch.parent/(row['label']+'.log')).read_text(encoding='utf-8',errors='replace') for row in batch['cases']}
    controls=json.loads(args.deterministic_controls.read_text(encoding='utf-8')) if args.deterministic_controls else None
    result=collect(batch,receipts,logs,deterministic_controls=controls)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    args.output.with_suffix('.md').write_text(markdown(result),encoding='utf-8')
    print('PREFILL_GPU_ACCEPTED',result['cases'],result['reduction_percent'])


if __name__=='__main__':main()
