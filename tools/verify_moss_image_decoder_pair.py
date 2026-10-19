"""Verify a MOSS decoder-only checkpoint pair on CPU without loading DiT/Qwen."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-path',required=True)
    parser.add_argument('--target-path',required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    torch.cuda.get_device_capability=lambda *a,**k:(8,9)
    torch.cuda._lazy_init=lambda *a,**k:None
    torch._C._cuda_init=lambda *a,**k:None
    torch.cuda.is_available=lambda:False
    from core.models.moss_image.decoder_rebind_verification import verify_pair
    report=verify_pair(args.source_path,args.target_path)
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(report=report,cuda_initialized=False),indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
