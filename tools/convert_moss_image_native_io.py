"""Offline opt-in MOSS codec conversion to plain velocity or native clean IO."""
import argparse
import json
import os
from pathlib import Path
import sys


class Cancelled(RuntimeError):pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='Legacy MOSS Full checkpoint or shard index (saved U-Net/refiner supported)')
    parser.add_argument('output_dir',type=Path,help='New directory; the source is preserved')
    parser.add_argument('--calibration-manifest',type=Path,help='Versioned image/prompt manifest with separate train/validation splits')
    parser.add_argument('--ridge',type=float,help='Explicit relative ridge in (0,1]; requires a calibration manifest')
    parser.add_argument('--job-status',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--cancel-file',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--cpu-threads',type=int)
    parser.add_argument('--output-prediction',choices=('velocity','sample'),help='Plain velocity IO or calibrated target-channel clean prediction')
    parser.add_argument('--optimizer-state',choices=('fresh','shared'),help='Optional shared named moment seed for an explicit new-run warmstart')
    args=parser.parse_args()
    if (args.calibration_manifest is None)!=(args.ridge is None):parser.error('supply both --calibration-manifest and --ridge')
    if args.output_prediction=='sample' and (args.calibration_manifest is None or args.optimizer_state=='shared'):
        parser.error('clean prediction requires calibration manifest/ridge and fresh optimizer state')
    if (args.job_status is None)!=(args.cancel_file is None):parser.error('supply both job status and cancellation paths')
    if args.cpu_threads is not None and not 1<=args.cpu_threads<=64:parser.error('CPU threads must be in [1,64]')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    document={}
    torch=None
    if args.job_status is not None:
        folder=args.output_dir.resolve().parent
        if args.job_status.resolve().parent!=folder or args.cancel_file.resolve().parent!=folder:
            parser.error('job documents must stay beside the model output directory')
        import psutil
        from core.utils.cpu_job_status import write_status,now
        document=dict(state='running',phase='importing',job_id=folder.name,source=args.source.name,
            pid=os.getpid(),process_created_at=psutil.Process().create_time(),started_at=now())
    def update(**value):
        if args.job_status is None:return
        if value.get('phase',document.get('phase'))!=document.get('phase'):
            document.pop('current',None);document.pop('total',None)
        document.update(value);write_status(args.job_status,document)
    def cancel():
        if torch is not None and torch.cuda.is_initialized():raise RuntimeError('CPU worker initialized CUDA unexpectedly')
        if args.cancel_file is not None and args.cancel_file.exists():raise Cancelled('Native IO migration cancelled')
    try:
        update();cancel()
        import torch
        torch.cuda.get_device_capability=lambda *a,**k:(8,9)
        torch.cuda._lazy_init=lambda *a,**k:None
        torch._C._cuda_init=lambda *a,**k:None
        torch.cuda.is_available=lambda:False
        if args.cpu_threads is not None:torch.set_num_threads(args.cpu_threads)
        cancel()
        from core.models.moss_image.native_io_conversion import export_checkpoint
        path,report=export_checkpoint(args.source,args.output_dir,calibration_manifest=args.calibration_manifest,
            ridge=args.ridge,cancel_check=cancel,progress=lambda value:update(**value),
            **({} if args.optimizer_state is None else dict(optimizer_state=args.optimizer_state)),
            **({} if args.output_prediction is None else dict(output_prediction=args.output_prediction)))
        if torch.cuda.is_initialized():raise RuntimeError('CPU worker initialized CUDA unexpectedly')
        update(state='completed',phase='completed',path=str(path),
            **({} if 'optimizer_seed' not in report else dict(optimizer_seed_path=str(path.parent/report['optimizer_seed']['file']))),cuda_initialized=False,finished_at=now() if args.job_status is not None else None)
        print(json.dumps(dict(checkpoint=str(path),report=report),indent=2))
        return 0
    except (Cancelled,KeyboardInterrupt):
        update(state='cancelled',phase='cancelled',finished_at=now() if args.job_status is not None else None)
        return 130
    except BaseException as exc:
        update(state='failed',error=str(exc) or type(exc).__name__,finished_at=now() if args.job_status is not None else None)
        raise


if __name__=='__main__':
    raise SystemExit(main())
