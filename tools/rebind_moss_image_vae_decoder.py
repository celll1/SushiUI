"""Write a separate MOSS artifact with a proven decoder-only codec update."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-path',required=True)
    parser.add_argument('--vae-path',required=True)
    parser.add_argument('--output-directory',required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    torch.cuda.get_device_capability=lambda *a,**k:(8,9)
    torch.cuda._lazy_init=lambda *a,**k:None
    torch._C._cuda_init=lambda *a,**k:None
    torch.cuda.is_available=lambda:False
    from core.models.moss_image.decoder_rebind import export_checkpoint
    path,report=export_checkpoint(args.source_path,args.vae_path,args.output_directory)
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(path=str(path),report=report,cuda_initialized=False),indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
