"""Transfer MOSS adapter weights to a verified decoder-only target on CPU."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source-path','target-path','adapter-path','output-directory'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    torch.cuda.get_device_capability=lambda *a,**k:(8,9)
    torch.cuda._lazy_init=lambda *a,**k:None
    torch._C._cuda_init=lambda *a,**k:None
    torch.cuda.is_available=lambda:False
    from core.models.moss_image.decoder_adapter_rebind import export_adapter
    path,report=export_adapter(**vars(args))
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(path=str(path),report=report,cuda_initialized=False),indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
