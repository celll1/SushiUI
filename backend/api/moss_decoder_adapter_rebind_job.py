"""One cancellable offline CPU export; loaded pipeline objects are never mutated."""
from copy import deepcopy
import threading
import uuid

_lock=threading.RLock()
_thread=None
_cancel=threading.Event()
_job={'state':'idle'}
TERMINAL={'idle','completed','failed','cancelled'}


def status():
    with _lock:return deepcopy(_job)


def start(options):
    global _thread,_job
    from core.models.moss_image.decoder_adapter_rebind import validate_paths
    with _lock:
        if _thread is not None and _thread.is_alive():raise RuntimeError('A MOSS decoder adapter rebind is already running')
        options={key:str(value) for key,value in validate_paths(**options).items()}
        _cancel.clear();job_id=uuid.uuid4().hex
        _job=dict(job_id=job_id,state='queued',phase='queued',request=deepcopy(options))
        result=deepcopy(_job)
        _thread=threading.Thread(target=_run,args=(deepcopy(options),),daemon=True,name='moss-decoder-adapter-'+job_id)
        try:_thread.start()
        except BaseException:
            _thread=None;_job=dict(job_id=job_id,state='failed',error='CPU worker could not start',request=deepcopy(options));raise
        return result


def cancel(job_id):
    with _lock:
        if _job.get('job_id')!=job_id:raise RuntimeError('Decoder adapter rebind job changed; refresh status before cancellation')
        if _job['state'] not in TERMINAL:
            _cancel.set();_job['state']='cancelling'
        return deepcopy(_job)


def _run(options):
    from core.models.moss_image.decoder_adapter_rebind import export_adapter,Cancelled
    def check():
        if _cancel.is_set():raise Cancelled('MOSS decoder adapter rebind cancelled')
    def update(value):
        with _lock:
            if value.get('state')=='running' and _cancel.is_set():value=dict(value,state='cancelling')
            if value.get('phase')!=_job.get('phase'):
                _job.pop('current',None);_job.pop('total',None)
            _job.update(value)
    try:
        check();update(dict(state='running',phase='verifying_codec_pair'))
        path,report=export_adapter(**options,cancel_check=check,progress=update)
        update(dict(state='completed',phase='completed',path=str(path),report=report))
    except Cancelled as error:update(dict(state='cancelled',phase='cancelled',error=str(error)))
    except BaseException as error:update(dict(state='failed',error=str(error) or type(error).__name__))
