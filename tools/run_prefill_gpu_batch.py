"""Plan or sequentially run fixed prefill probes; never stops/resumes production."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

from prefill_probe_support import BASELINE,PROFILES


def api(path):
    with urlopen('http://127.0.0.1:8000/api/v1/'+path,timeout=45) as stream:return json.load(stream)


def ensure_idle(get=api):
    if get('training/active')['is_running']:raise RuntimeError('Training is active; this tool never stops it')
    if get('generation/status')['status'] not in ('idle','completed','error','cancelled'):
        raise RuntimeError('Generation is active')


def save(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');temporary.replace(path)


def build_cases(root,owner,evidence,output,*,execute=False):
    python=owner/'venv/Scripts/python.exe' if os.name=='nt' else owner/'venv/bin/python'
    reference=output/'diagnostic-baseline/trained-final.safetensors'
    cases=[]
    def profile(label,name,measurement='diagnostic',compare=False):
        folder=output/label
        command=[str(python),'-X','utf8',str(root/'tools/probe_prefill_gpu.py'),
            '--owner-root',str(owner),'--evidence',str(evidence),'--output',str(folder),
            '--case','subset','--profile',name,'--measurement',measurement]
        if execute:command.append('--execute')
        if execute and measurement=='diagnostic':
            if label=='diagnostic-baseline':command.append('--save-final')
            elif compare:command+=['--compare-final',str(reference)]
        cases.append(dict(label=label,profile=name,measurement=measurement,output=str(folder),command=command,
            receipt=str(folder/('receipt.json' if execute else 'preflight.json'))))
    for name in PROFILES:profile('diagnostic-'+name,name,compare=name!='baseline')
    for repeat in range(3):
        order=('baseline','combined') if repeat%2==0 else ('combined','baseline')
        for name in order:profile(f'quiet-{repeat}-{name}',name,'quiet')
    for label,tool in (('micro','probe_prefill_microcases.py'),('ownership','probe_initial_prefill_residency.py')):
        folder=output/label
        command=[str(python),'-X','utf8',str(root/'tools'/tool),'--output',str(folder/'receipt.json')]
        if execute:command.append('--execute')
        cases.append(dict(label=label,profile=label,measurement='diagnostic',output=str(folder),command=command,receipt=str(folder/'receipt.json')))
    return cases


def build_planning_cases(root,owner,evidence,output,*,execute=False):
    python=owner/('venv/Scripts/python.exe' if os.name=='nt' else 'venv/bin/python')
    cases=[]
    for scope,policies in (('full_metadata',('recompute','cold','restored')),('subset',('cold','restored'))):
        for policy in policies:
            label=f'{scope}-{policy}';folder=output/label
            measurement='quiet' if scope=='full_metadata' else 'diagnostic'
            command=[str(python),'-X','utf8',str(root/'tools/probe_planning_restore_gpu.py'),
                '--owner-root',str(owner),'--evidence',str(evidence/'full-evidence' if scope=='full_metadata' else evidence),
                '--output',str(folder),'--case',scope,'--planning-policy',policy,'--measurement',measurement]
            if policy=='restored':command+=['--planning-cache-from',str(output/f'{scope}-cold')]
            if execute:
                command.append('--execute')
                if scope=='subset':command+=['--compare-final',str(output.parent/'diagnostic-baseline/trained-final.safetensors')]
            cases.append(dict(label=label,profile='combined',policy=policy,case=scope,measurement=measurement,
                output=str(folder),command=command,receipt=str(folder/('receipt.json' if execute else 'preflight.json'))))
    return cases


def verify_physical_admission(owner,evidence,output,get=api):
    ensure_idle(get)
    if (evidence/'resume-request.json').exists():raise ValueError('Resume was already requested; use fresh protected evidence')
    protected=json.loads((evidence/'production-protected.json').read_text(encoding='utf-8'))
    if get('training/runs/185/status')['current_step']!=protected['step']:raise ValueError('Protected step is stale')
    if get('training/runs/185/params')!=protected['params']:raise ValueError('Production params changed')
    if get('training/runs/185/sample-config')['config']!=protected['sample']:raise ValueError('Production samples changed')
    if protected['params']['multiscale_optimizer_epsilon']!=1e-10:raise ValueError('CNN epsilon guard failed')
    if hashlib.sha256((evidence/'production-config-original.yaml').read_bytes()).hexdigest()!=protected['config_sha256']:
        raise ValueError('Protected YAML changed')
    metadata=json.loads((evidence/'metadata-sources.json').read_text(encoding='utf-8'))
    if not metadata.get('subset_only'):raise ValueError('Frozen subset metadata required')
    for row in metadata['records']:
        path=Path(row['path']).resolve()
        if not path.is_relative_to(evidence.resolve()):raise ValueError('Mutable/outside metadata source refused')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Frozen metadata SHA changed')
    ledger=json.loads((owner/'local/probe_inventory.json').read_text(encoding='utf-8'))
    roots=[Path(row['path']).resolve() for row in ledger['entries'].values() if row['state'] in ('protected','running','retained')]
    if not any(output.resolve().is_relative_to(root) for root in roots):raise ValueError('GPU output is not registered in inventory')
    for row in protected['files']:
        with Path(row['path']).open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=row['sha256']:raise ValueError('Protected source SHA changed')


def driver_sample():
    raw=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'],text=True).strip().split(',')
    return dict(utc=time.time(),memory_mib=int(raw[0].strip()),utilization_percent=int(raw[1].strip()))


def run_case(case,state,output,root,execute):
    if execute:ensure_idle()
    if Path(case['output']).exists():raise FileExistsError(case['output'])
    row=dict(case,state='running',started=time.time(),driver_samples=[])
    state['cases'].append(row);save(output/'batch.json',state)
    with (output/(case['label']+'.log')).open('x',encoding='utf-8') as log:
        process=subprocess.Popen(case['command'],cwd=root,stdout=log,stderr=subprocess.STDOUT)
        row['pid']=process.pid;save(output/'batch.json',state)
        try:
            while process.poll() is None:
                if execute:row['driver_samples'].append(driver_sample())
                save(output/'batch.json',state)
                try:process.wait(timeout=2.)
                except subprocess.TimeoutExpired:pass
        except BaseException:
            if os.name=='nt':subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],check=False,capture_output=True)
            else:process.terminate()
            process.wait();row['state']='interrupted';save(output/'batch.json',state);raise
    row.update(exit_code=process.returncode,ended=time.time(),state='passed' if process.returncode==0 else 'failed')
    if execute:row['driver_after']=driver_sample()
    save(output/'batch.json',state)
    if process.returncode:raise RuntimeError('Probe failed; outputs retained: '+case['label'])
    try:
        receipt=json.loads(Path(case['receipt']).read_text(encoding='utf-8'))
        if not receipt['complete']:raise ValueError('Incomplete child receipt')
    except (OSError,ValueError,KeyError) as error:
        row.update(state='failed',receipt_error=str(error));save(output/'batch.json',state);raise
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('owner-root','evidence','output'):parser.add_argument('--'+name,type=Path,required=True)
    mode=parser.add_mutually_exclusive_group();mode.add_argument('--execute',action='store_true');mode.add_argument('--cpu-dry-run',action='store_true')
    parser.add_argument('--include-planning',action='store_true')
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    if args.output.exists():raise FileExistsError('Fresh batch output required')
    if args.execute:verify_physical_admission(args.owner_root,args.evidence,args.output)
    args.output.mkdir(parents=True)
    cases=build_cases(root,args.owner_root,args.evidence,args.output,execute=args.execute)
    state=dict(schema_version=1,baseline=BASELINE,complete=False,execute=args.execute,cpu_dry_run=args.cpu_dry_run,
        owner_pid=os.getpid(),cases=[],plan=cases,started=time.time(),lifecycle_posts=0)
    save(args.output/'batch.json',state)
    if not args.execute and not args.cpu_dry_run:
        state['prepared']=True;save(args.output/'batch.json',state);print('PREFILL_BATCH_PLANNED',len(cases));return
    receipts={}
    for case in cases:
        if args.cpu_dry_run and case['measurement']=='quiet':continue
        receipts[case['label']]=run_case(case,state,args.output,root,args.execute)
    if args.execute and any(receipts['diagnostic-'+name]['final_weights_hash']!=receipts['diagnostic-baseline']['final_weights_hash'] for name in PROFILES[1:]):
        repeat=dict(cases[0]);repeat.update(label='calibration-baseline',output=str(args.output/'calibration-baseline'),
            receipt=str(args.output/'calibration-baseline/receipt.json'))
        command=list(cases[0]['command']);command.remove('--save-final')
        command[command.index('--output')+1]=repeat['output']
        command+=['--compare-final',str(args.output/'diagnostic-baseline/trained-final.safetensors')];repeat['command']=command
        receipts[repeat['label']]=run_case(repeat,state,args.output,root,True)
    if args.include_planning:
        folder=args.output/'planning';folder.mkdir()
        planned=build_planning_cases(root,args.owner_root,args.evidence,folder,execute=args.execute)
        planning=dict(complete=False,execute=args.execute,owner_pid=os.getpid(),cases=[],plan=planned,
            recompute_subset_receipt=str(args.output/'diagnostic-combined/receipt.json'),lifecycle_posts=0)
        save(folder/'batch.json',planning)
        state['planning_batch']=str(folder/'batch.json');save(args.output/'batch.json',state)
        planning_receipts={}
        for case in planned:
            if args.cpu_dry_run and case['case']=='full_metadata' and case['policy']!='cold':continue
            planning_receipts[case['label']]=run_case(case,planning,folder,root,args.execute)
        if args.execute and 'calibration-baseline' not in receipts and any(
                row['final_weights_hash']!=receipts['diagnostic-baseline']['final_weights_hash']
                for label,row in planning_receipts.items() if label.startswith('subset-')):
            repeat=dict(cases[0]);repeat.update(label='calibration-baseline',output=str(args.output/'calibration-baseline'),
                receipt=str(args.output/'calibration-baseline/receipt.json'))
            command=list(cases[0]['command']);command.remove('--save-final')
            command[command.index('--output')+1]=repeat['output']
            command+=['--compare-final',str(args.output/'diagnostic-baseline/trained-final.safetensors')];repeat['command']=command
            receipts[repeat['label']]=run_case(repeat,state,args.output,root,True)
        if 'calibration-baseline' in receipts:
            planning['calibration_receipt']=str(args.output/'calibration-baseline/receipt.json')
        planning.update(complete=True,ended=time.time());save(folder/'batch.json',planning)
    state.update(complete=True,ended=time.time());save(args.output/'batch.json',state)
    print('PREFILL_BATCH_COMPLETE',len(state['cases']),'CUDA' if args.execute else 'CPU_CONSTRUCTOR_ONLY')


if __name__=='__main__':main()
