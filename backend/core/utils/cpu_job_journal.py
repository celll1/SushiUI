"""Durable latest-job receipts without guessing whether a CPU thread survived."""
from contextlib import contextmanager
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import threading
from filelock import FileLock,Timeout
import psutil
from .cpu_job_status import write_status

FORMAT='moss-offline-cpu-job-v1'
TERMINAL={'completed','failed','cancelled'}
KINDS={'decoder':('moss-decoder-',{'source_path','vae_path','output_directory'}),
       'adapter':('moss-decoder-adapter-',{'source_path','target_path','adapter_path','output_directory'})}


def store_root():
    from config.settings import settings
    return Path(settings.outputs_dir).resolve()/'moss_offline_jobs'


def _paths(kind):
    if kind not in KINDS:raise ValueError('Unknown CPU journal kind')
    root=Path(store_root())
    if not root.is_absolute() or root.resolve()!=root:raise ValueError('CPU job journal refuses linked directories')
    root.mkdir(parents=True,exist_ok=True)
    path=root/(kind+'.json');lock=root/(kind+'.lock')
    if any(item.resolve()!=item for item in (path,lock)):raise ValueError('CPU job journal refuses linked files')
    return path,lock


@contextmanager
def locked(kind):
    _,path=_paths(kind)
    try:
        with FileLock(str(path),timeout=1):yield
    except Timeout as exc:raise RuntimeError('CPU job journal is busy; retry status') from exc


def _validate(kind,value):
    if not isinstance(value,dict) or set(value)!={'format','owner','job'} or value['format']!=FORMAT:
        raise ValueError('Invalid CPU job journal format')
    job=value['job'];owner=value['owner']
    if not isinstance(job,dict) or not isinstance(job.get('state'),str) or job['state'] not in TERMINAL|{'queued','running','cancelling'}:
        raise ValueError('Invalid CPU job journal state')
    job_id=job.get('job_id')
    if not isinstance(job_id,str) or re.fullmatch('[0-9a-f]{32}',job_id) is None:raise ValueError('Invalid CPU job journal identity')
    request=job.get('request')
    if (not isinstance(request,dict) or set(request)!=KINDS[kind][1]
            or any(not isinstance(path,str) or not path or not Path(path).is_absolute() for path in request.values())):
        raise ValueError('Invalid CPU job journal request')
    if (not isinstance(owner,dict) or set(owner)!={'pid','created','thread_name'}
            or type(owner['pid']) is not int or owner['pid']<1
            or type(owner['created']) not in (int,float) or not math.isfinite(owner['created']) or owner['created']<=0
            or owner['thread_name']!=KINDS[kind][0]+job_id):
        raise ValueError('Invalid CPU job journal owner')
    for key in ('phase','path','error'):
        if key in job and not isinstance(job[key],str):raise ValueError('Invalid CPU job journal text field')
    for key in ('current','total'):
        if key in job and (type(job[key]) is not int or job[key]<0):raise ValueError('Invalid CPU job journal counter')
    if 'recovered' in job and type(job['recovered']) is not bool:raise ValueError('Invalid CPU job journal recovery flag')
    if 'report' in job and not isinstance(job['report'],dict):raise ValueError('Invalid CPU job journal report')
    if job['state']=='completed' and (not isinstance(job.get('path'),str) or not Path(job['path']).is_absolute() or not isinstance(job.get('report'),dict)):
        raise ValueError('Invalid completed CPU job receipt')
    return value


def read(kind):
    path,_=_paths(kind)
    with path.open('rb') as stream:raw=stream.read(4*1024*1024+1)
    if len(raw)>4*1024*1024:raise ValueError('CPU job journal exceeds 4 MiB')
    def unique(pairs):
        value={}
        for key,item in pairs:
            if key in value:raise ValueError('Duplicate CPU job journal key')
            value[key]=item
        return value
    try:
        value=json.loads(raw,object_pairs_hook=unique)
        json.dumps(value,allow_nan=False)
    except (RecursionError,TypeError) as exc:raise ValueError('Invalid CPU job journal JSON') from exc
    return _validate(kind,value)


def save(kind,job,*,replace=False,owner=None):
    path,_=_paths(kind)
    if path.exists() and not replace and read(kind)['job']['job_id']!=job.get('job_id'):
        raise RuntimeError('CPU job journal changed while updating the worker')
    if owner is None:
        try:created=psutil.Process(os.getpid()).create_time()
        except psutil.Error as exc:raise ValueError('Cannot verify CPU worker process identity') from exc
        owner=dict(pid=os.getpid(),created=created,thread_name=KINDS[kind][0]+job['job_id'])
    value=_validate(kind,dict(format=FORMAT,owner=owner,job=deepcopy(job)))
    if len(json.dumps(value,allow_nan=False).encode('utf-8'))>4*1024*1024:raise ValueError('CPU job journal exceeds 4 MiB')
    write_status(path,value)


def owner_live(owner):
    try:
        process=psutil.Process(owner['pid'])
        if process.create_time()!=owner['created']:return False
        if not process.is_running() or process.status()==psutil.STATUS_ZOMBIE:return False
        if owner['pid']==os.getpid():
            return any(thread.name==owner['thread_name'] and thread.is_alive() for thread in threading.enumerate())
        return None
    except psutil.NoSuchProcess:return False
    except psutil.Error:return None


def restore(kind,current):
    path,_=_paths(kind)
    if not path.exists():
        if current.get('state')=='idle':return {'state':'idle'}
        return dict(state='unknown',error='CPU worker journal is missing')
    value=read(kind);job=dict(value['job'],recovered=True)
    if job['state'] in TERMINAL:return job
    live=owner_live(value['owner'])
    if live is False:
        job.update(state='failed',phase='interrupted',error='CPU worker stopped before recording a terminal result; inspect any published output before retrying')
        job.pop('current',None);job.pop('total',None)
        save(kind,job,owner=value['owner'])
        return job
    return dict(job,state='unknown',error='CPU worker thread cannot be controlled by this manager; wait for its durable terminal result')
