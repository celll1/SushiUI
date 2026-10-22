"""Bounded native MOSS Control CUDA checks; no server mutation or public API claim."""
import argparse,json,sys,time
from pathlib import Path

def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch,pytest
    assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>4*1024**3
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    with torch.device('cuda'):
        result=pytest.main(['-q',str(root/'backend/tests/moss_image_control_test.py'),'-x'])
    receipt=dict(scope='tiny native FP32 MOSS Control image-only residual training, checkpointing on/off, strict artifact reload, Euler/CFG/SLG, cancellation, step/block gating and FP32 branch computation under autocast; HTTP/shared dataset/official weights are covered by separate probes; U-Net Control remains pending',
        pytest_exit=result,seconds=time.monotonic()-started,device=torch.cuda.get_device_name(),torch_version=torch.__version__,
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True)
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
    sys.exit(result)

if __name__=='__main__':main()
