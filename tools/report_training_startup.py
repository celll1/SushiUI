"""Summarize host startup spans from a worker log without touching the run."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


PREFIX = '##SUSHI_STARTUP## '


def summarize(lines):
    phases = defaultdict(list)
    ready = update = None
    events = 0
    workloads = []
    cache_events = []
    for number, line in enumerate(lines, 1):
        if PREFIX not in line:
            continue
        try:
            row = json.loads(line.split(PREFIX, 1)[1])
        except ValueError as error:
            raise ValueError(f'Invalid startup record at line {number}') from error
        events += 1
        if row['phase'] == 'worker_imports_and_config':
            ready = row
        elif row['phase'] == 'first_optimizer_update':
            update = row
        elif row['event'] == 'workload':
            workloads.append(dict(phase=row['phase'], **row['workload']))
        elif row['event'] == 'cache':
            cache_events.append(dict(phase=row['phase'],kind=row['kind'],status=row['status']))
        elif row['event'] == 'end':
            phases[row['phase']].append(row)
    return dict(events=events, worker_ready=ready, first_optimizer_update=update, workloads=workloads, cache_events=cache_events,
        duration_scope='Inclusive host wall/process CPU seconds; nested phases overlap; no CUDA synchronization',
        phases={phase:dict(calls=len(rows), wall_s=sum(row['wall_s'] for row in rows),
            process_cpu_s=sum(row['process_cpu_s'] for row in rows),
            failed_or_cancelled=sum(row['outcome']!='completed' for row in rows))
            for phase,rows in sorted(phases.items())})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    with args.log.open(encoding='utf-8',errors='replace') as handle:
        result=summarize(handle)
    text=json.dumps(result,indent=2,allow_nan=False)
    if args.output:args.output.write_text(text+'\n',encoding='utf-8')
    else:print(text)


if __name__=='__main__':main()
