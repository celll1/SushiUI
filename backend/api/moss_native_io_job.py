"""Run-scoped CPU migration workers with persistent, verified process identity."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import uuid
import psutil
from core.utils.cpu_job_status import write_status,now

_lock=threading.RLock()
_processes={}
TERMINAL={'completed','cancelled','failed'}


def _read(path):
    raw=Path(path).read_bytes()
    if len(raw)>1024*1024:raise ValueError('Native IO job document is too large')
    value=json.loads(raw)
    if not isinstance(value,dict):raise ValueError('Invalid native IO job document')
    return value


def _layout(output_dir):
    root=Path(output_dir).resolve();base=root/'exports'/'native_io'
    if base.resolve()!=base:raise ValueError('Native IO jobs refuse linked export directories')
    return root,base


def process_state(record):
    pid,created=record.get('pid'),record.get('process_created_at')
    if type(pid) is not int or pid<1 or type(created) not in (int,float) or not math.isfinite(created):return None
    try:
        process=psutil.Process(pid)
        if process.create_time()!=created:return False
        return process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:return False
    except psutil.AccessDenied:return None


def _latest(output_dir):
    root,base=_layout(output_dir);pointer=base/'latest.json'
    if not pointer.exists():return root,None,None
    job_id=_read(pointer).get('job_id')
    if not isinstance(job_id,str) or re.fullmatch('[0-9a-f]{32}',job_id) is None:raise ValueError('Invalid native IO job identity')
    folder=base/job_id
    if folder.resolve()!=folder:raise ValueError('Native IO jobs refuse linked job directories')
    return root,job_id,folder


def status(output_dir):
    try:
        root,job_id,folder=_latest(output_dir)
        if folder is None:
            with _lock:
                live=any(key[0]==str(root) and process.poll() is None for key,process in _processes.items())
            return dict(state='unknown' if live else 'idle',process_live=live,error='Worker status is missing') if live else dict(state='idle',process_live=False)
        value=_read(folder/'status.json')
        if value.get('job_id')!=job_id:raise ValueError('Native IO job status identity differs')
        with _lock:process=_processes.get((str(root),job_id))
        child=process_state(value)
        if process is not None:
            live=True if process.poll() is None or child is True else None if child is None else False
        else:
            launcher=process_state(_read(folder/'process.json')) if (folder/'process.json').is_file() else None
            live=True if child is True or launcher is True else False if child is False else None
            if value.get('state') in TERMINAL and value.get('pid') is None and launcher is None:live=False
        if live is False and value.get('state') not in TERMINAL:
            value=_read(folder/'status.json')
            if value.get('state') not in TERMINAL:value=dict(value,state='failed',error='CPU worker exited without a terminal result')
        if live is None:return dict(value,state='unknown',process_live=None,error='Cannot verify CPU worker liveness')
        if live and (folder/'cancel').exists() and value.get('state') not in TERMINAL:value=dict(value,state='cancelling')
        return dict(value,process_live=live,log_path=str(folder/'worker.log'))
    except (OSError,ValueError,KeyError) as exc:return dict(state='unknown',process_live=None,error=str(exc))


def busy(output_dir):
    root=Path(output_dir).resolve()
    with _lock:
        if any(key[0]==str(root) and process.poll() is None for key,process in _processes.items()):return True
    if not (root/'exports'/'native_io').exists():return False
    value=status(root)
    return value['process_live'] is not False or value['state'] in {'queued','running','cancelling','unknown'}


def require_idle(output_dir):
    if busy(output_dir):raise RuntimeError("Wait for this run's native IO CPU worker to exit")


def cancel(output_dir,job_id):
    with _lock:
        _,latest_id,folder=_latest(output_dir)
        if folder is None or latest_id!=job_id:raise RuntimeError('Native IO job changed; refresh its status before cancellation')
        value=status(output_dir)
        if value['state'] not in TERMINAL:(folder/'cancel').touch()
        return status(output_dir)


def _source(root,run_name,checkpoint,*,output_prediction=None):
    from api.training_export_job import latest_complete_checkpoint
    if checkpoint is None:source=latest_complete_checkpoint(root,run_name)
    else:
        if not isinstance(checkpoint,str) or Path(checkpoint).name!=checkpoint or any(c in checkpoint for c in '/\\:'):
            raise ValueError('Select a checkpoint basename inside this run')
        match=re.fullmatch(re.escape(run_name)+r'_step_(\d+)\.safetensors(?:\.index\.json)?',checkpoint)
        if match is None:raise ValueError('Select a complete step checkpoint belonging to this run')
        source=root/checkpoint;stem=f'{run_name}_step_{match.group(1)}'
        if not source.is_file() or not all((root/(stem+suffix)).is_file() for suffix in ('_state.json','_optimizer.pt')):
            raise FileNotFoundError('Selected checkpoint is incomplete')
    if source.resolve().parent!=root:raise ValueError('Native IO source must stay inside its run')
    from core.models.common.single_file_format import read_metadata
    metadata=read_metadata(str(source))
    from core.models.components.spatial_swap import read_declaration
    from core.rewiring.spec import read_checkpoint_metadata
    declaration=read_declaration(metadata)
    topology=read_checkpoint_metadata(metadata)
    from core.models.components.latent_adapter import uses_exposure_noise
    from core.models.components.native_codec_io import read as read_native
    native=read_native(metadata)
    native_clean=output_prediction=='sample' and declaration is None
    if (metadata.get('model_type')!='moss_image'
            or not native_clean and (not declaration or declaration.get('channel_io') not in (None,'target_channels_v1')
                or declaration.get('grid_transport') or declaration.get('output_prediction') is not None or uses_exposure_noise(declaration))
            or native is not None and not native_clean
            or any(key in metadata for key in ('moss_fp8_full','moss_schedule_free_artifact'))):
        raise ValueError('Native IO migration requires a calibrated legacy MOSS bridge on the target native grid')
    if output_prediction=='sample':
        if 'sushi.latent_refiner' in metadata or any(key.startswith('sushi.latent_refiner.') for key in metadata):
            raise ValueError('Clean prediction requires velocity IO without a velocity refiner')
    from core.models.moss_image.native_io_parent import alignment_grid
    if declaration is not None:alignment_grid(declaration,topology)
    return source


def start(run_id,run_name,output_dir,request):
    from core.training.training_process import resolve_venv_python
    root,base=_layout(output_dir)
    with _lock:
        require_idle(root)
        from api.moss_materialization_job import require_idle as require_materialization_idle
        require_materialization_idle(root)
        from api.param_defaults import MOSS_NATIVE_IO_DEFAULTS
        output_prediction=request.get('output_prediction',MOSS_NATIVE_IO_DEFAULTS['output_prediction'])
        if output_prediction not in ('velocity','sample'):raise ValueError('Invalid native IO output prediction')
        source=_source(root,run_name,request['checkpoint'],output_prediction=output_prediction)
        manifest=request['calibration_manifest'];ridge=request['ridge'];threads=request['cpu_threads']
        from api.param_defaults import MOSS_NATIVE_IO_DEFAULTS
        optimizer_state=request.get('optimizer_state',MOSS_NATIVE_IO_DEFAULTS['optimizer_state'])
        if optimizer_state not in ('fresh','shared'):raise ValueError('Invalid optimizer state policy')
        if (manifest is None)!=(ridge is None):raise ValueError('Supply manifest and ridge together')
        if output_prediction=='sample' and manifest is None:
            raise ValueError('Clean prediction requires manifest/ridge')
        if manifest is not None:
            manifest=Path(manifest).resolve()
            if not manifest.is_file():raise ValueError('Calibration manifest is missing')
        if type(threads) is not int or not 1<=threads<=64:raise ValueError('Invalid CPU thread count')
        python=resolve_venv_python();repo=Path(__file__).resolve().parents[2]
        job_id=uuid.uuid4().hex;folder=base/job_id;folder.mkdir(parents=True,exist_ok=False)
        queued=dict(state='queued',job_id=job_id,source=source.name,started_at=now())
        write_status(folder/'request.json',dict(request,source=str(source),run_id=run_id))
        write_status(folder/'status.json',queued);write_status(base/'latest.json',dict(job_id=job_id))
        command=[python,str(repo/'tools'/'convert_moss_image_native_io.py'),str(source),str(folder/'model'),
            '--job-status',str(folder/'status.json'),'--cancel-file',str(folder/'cancel'),'--cpu-threads',str(threads)]
        command+=['--optimizer-state',optimizer_state,'--output-prediction',output_prediction]
        if manifest is not None:command+=['--calibration-manifest',str(manifest),'--ridge',str(ridge)]
        try:
            with (folder/'worker.log').open('wb') as log:
                process=subprocess.Popen(command,cwd=repo,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8',OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads)),
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0) if os.name=='nt' else 0)
        except BaseException as exc:
            write_status(folder/'status.json',dict(queued,state='failed',error=str(exc),finished_at=now()))
            raise
        _processes[str(root),job_id]=process
        try:
            write_status(folder/'process.json',dict(pid=process.pid,process_created_at=psutil.Process(process.pid).create_time()))
        except (OSError,psutil.Error):pass
        def monitor():
            code=process.wait()
            try:
                value=_read(folder/'status.json')
                if value.get('state') not in TERMINAL and process_state(value) is False:
                    write_status(folder/'status.json',dict(value,state='failed',error=f'CPU worker exited with code {code}',finished_at=now()))
            finally:
                with _lock:_processes.pop((str(root),job_id),None)
        thread=threading.Thread(target=monitor,name=f'moss-native-io-{run_id}',daemon=True)
        try:thread.start()
        except RuntimeError:pass
        return dict(queued,process_live=True)
