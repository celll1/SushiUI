"""Offline, opt-in migration of a legacy MOSS codec bridge to plain native IO."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='Legacy flat MOSS Full checkpoint or shard index')
    parser.add_argument('output_dir',type=Path,help='New directory; the source is preserved')
    parser.add_argument('--calibration-manifest',type=Path,help='Versioned image/prompt manifest with separate train/validation splits')
    parser.add_argument('--ridge',type=float,help='Explicit relative ridge in (0,1]; requires a calibration manifest')
    args=parser.parse_args()
    if (args.calibration_manifest is None)!=(args.ridge is None):
        parser.error('supply both --calibration-manifest and --ridge')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    torch.cuda.get_device_capability=lambda *a,**k:(8,9)
    torch.cuda._lazy_init=lambda *a,**k:None
    torch._C._cuda_init=lambda *a,**k:None
    torch.cuda.is_available=lambda:False
    from core.models.moss_image.native_io_conversion import export_checkpoint
    path,report=export_checkpoint(args.source,args.output_dir,calibration_manifest=args.calibration_manifest,ridge=args.ridge)
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(checkpoint=str(path),report=report),indent=2))


if __name__=='__main__':
    main()
