"""Run isolated precision arms of the pinned one-image probe, sequentially on one GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


ARMS=(('fp32_fp32','fp32','fp32'),('fp32_fp16','fp32','fp16'),
      ('fp32_bf16','fp32','bf16'),('bf16_bf16_sr','bf16','bf16'))


def followup(args,root,commands):
    status=args.output/'precision_runs.json'
    while True:
        if status.exists():
            try:previous=json.loads(status.read_text(encoding='utf-8'))
            except json.JSONDecodeError:
                time.sleep(1);continue
            if previous.get('finished'):break
        time.sleep(5)
    if not all(row['complete'] for row in previous['arms'].values()):
        raise RuntimeError('Resolve incomplete primary arms before follow-up')
    result_path=args.output/'precision_followup.json'
    if result_path.exists():raise ValueError('Follow-up already exists')
    name='fp32_fp32_moments32'
    command=list(next(command for arm,command in commands if arm=='fp32_fp32'))
    command[command.index('--output')+1]=str(args.output/name)
    command[command.index('--weights-output')+1]=str(args.weights_directory/(name+'.safetensors'))
    command+=['--optimizer-state-bits','32']
    tasks=[(name,command)]
    for arm in [row[0] for row in ARMS]+[name]:
        tasks.append((arm+'_inference',[sys.executable,'-u',str(root/'examples/anima_one_image_precision_probe.py'),
            '--experiment',str(args.output/arm),'--companion',str(args.companion),
            '--output',str(args.output/arm/'inference_precision'),'--execute']))
    report={}
    for label,command in tasks:
        if label==name+'_inference' and not report[name]['complete']:continue
        print('START_FOLLOWUP',label,flush=True)
        started=time.time()
        with (args.output/(label+'.log')).open('w',encoding='utf-8') as stream:
            result=subprocess.run(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=False)
        log=(args.output/(label+'.log')).read_text(encoding='utf-8',errors='replace')
        report[label]=dict(complete=result.returncode==0,returncode=result.returncode,
                          elapsed=time.time()-started,out_of_memory='out of memory' in log.lower())
        result_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('END_FOLLOWUP',label,report[label],flush=True)
        if result.returncode and not (label==name and report[label]['out_of_memory']):
            raise RuntimeError(f'Failed follow-up: {label}; inspect its log')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','companion','params','selection','output','weights-directory'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--updates',type=int,default=1000)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--followup-only',action='store_true')
    parser.add_argument('--model-profile',choices=('pinned_swap','original_anima'),default='pinned_swap')
    parser.add_argument('--expected-source-sha256')
    parser.add_argument('--wait-for-swap-followup',type=Path)
    parser.add_argument('--evaluate-each-arm',action='store_true')
    parser.add_argument('--incremental-baseline',type=Path)
    parser.add_argument('--preflight-one-update',action='store_true')
    parser.add_argument('--only-arm',choices=tuple(row[0] for row in ARMS))
    args=parser.parse_args()
    if args.followup_only and args.only_arm:
        parser.error('Follow-up requires the complete precision matrix, not a single arm')
    root=Path(__file__).resolve().parents[1]
    if Path(sys.executable).resolve()!= (root/'venv/Scripts/python.exe').resolve():
        raise RuntimeError('Use the repository virtualenv')
    commands=[]
    order=ARMS if args.model_profile=='pinned_swap' else (ARMS[2],ARMS[0],ARMS[1],ARMS[3])
    if args.only_arm:order=tuple(row for row in order if row[0]==args.only_arm)
    for name,weight,compute in order:
        command=[sys.executable,'-u',str(root/'examples/anima_one_image_overfit_probe.py')]
        for key in ('checkpoint','companion','params','selection'):
            command+=['--'+key,str(getattr(args,key))]
        command+=['--output',str(args.output/name),'--weights-output',
            str(args.weights_directory/(name+'.safetensors')),'--updates',str(args.updates),
            '--weight-precision',weight,'--compute-precision',compute,'--matched-precision-noise','--execute']
        command+=['--model-profile',args.model_profile]
        if args.expected_source_sha256:command+=['--expected-source-sha256',args.expected_source_sha256]
        commands.append((name,command))
    if not args.execute:
        print(json.dumps(commands,indent=2));return
    if args.wait_for_swap_followup:
        print('WAITING_FOR_SWAP_FOLLOWUP',args.wait_for_swap_followup,flush=True)
        while True:
            try:ready=json.loads(args.wait_for_swap_followup.read_text(encoding='utf-8'))
            except (FileNotFoundError,json.JSONDecodeError):ready={}
            primary=all(ready.get(arm+'_inference',{}).get('complete') for arm,_,_ in ARMS)
            full=ready.get('fp32_fp32_moments32',{})
            extra=full.get('out_of_memory') or ready.get('fp32_fp32_moments32_inference',{}).get('complete')
            if primary and extra:break
            time.sleep(5)
    if args.followup_only:
        followup(args,root,commands);return
    if args.preflight_one_update:
        command=list(commands[0][1])
        command[command.index('--updates')+1]='1'
        command[command.index('--output')+1]=str(args.output.parent/'preflight')
        command[command.index('--weights-output')+1]=str(args.weights_directory/'preflight.safetensors')
        command+=['--smoke-no-generations']
        args.output.parent.mkdir(parents=True,exist_ok=True)
        print('START_PREFLIGHT',flush=True)
        with (args.output.parent/'preflight.log').open('w',encoding='utf-8') as stream:
            subprocess.run(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('PREFLIGHT_COMPLETE',flush=True)
    if (args.output/'precision_runs.json').exists():raise ValueError('Use a fresh trial directory')
    args.output.mkdir(parents=True,exist_ok=True)
    report=dict(started=time.time(),updates=args.updates,arms={})
    for name,command in commands:
        started=time.time()
        print('START_ARM',name,flush=True)
        with (args.output/(name+'.log')).open('w',encoding='utf-8') as stream:
            result=subprocess.run(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=False)
        text=(args.output/(name+'.log')).read_text(encoding='utf-8',errors='replace')
        completed=result.returncode==0 and (args.output/name/'overfit.json').exists()
        row=dict(returncode=result.returncode,elapsed=time.time()-started,complete=completed,
                 out_of_memory='out of memory' in text.lower())
        if completed:
            data=json.loads((args.output/name/'overfit.json').read_text(encoding='utf-8'))
            row['complete']=bool(data.get('complete'))
            row['updates_completed']=data['updates_completed']
        else:row['error_tail']=text[-5000:]
        report['arms'][name]=row
        (args.output/'precision_runs.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('END_ARM',name,json.dumps(row),flush=True)
        def incremental():
            if not args.incremental_baseline:return
            command=[sys.executable,str(root/'examples/anima_training_precision_incremental_report.py'),
                '--experiment',str(args.output/name),'--baseline',str(args.incremental_baseline),
                '--output',str(args.output.parent/'incremental'/name)]
            subprocess.run(command,cwd=root,check=True)
        if row['complete']:
            incremental()
            if args.evaluate_each_arm:
                command=[sys.executable,'-u',str(root/'examples/anima_one_image_precision_probe.py'),
                    '--experiment',str(args.output/name),'--companion',str(args.companion),
                    '--output',str(args.output/name/'inference_precision'),'--execute']
                with (args.output/(name+'_inference.log')).open('w',encoding='utf-8') as stream:
                    subprocess.run(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
                row['common_inference_complete']=True
                (args.output/'precision_runs.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
                incremental()
    report['complete']=all(row['complete'] or row['out_of_memory'] for row in report['arms'].values())
    report['finished']=time.time()
    (args.output/'precision_runs.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not report['complete']:raise RuntimeError('Inspect failed arms; non-OOM failures are not silently skipped')


if __name__=='__main__':main()
