"""Bounded CUDA verification for native-codec MOSS bridge boundaries."""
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
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:
        raise RuntimeError('Requires 8 GiB currently free CUDA memory')
    torch.set_num_threads(1);torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    with torch.device('cuda'):
        result=pytest.main(['-q',str(root/'backend/tests/moss_image_codec_boundary_test.py'),'-k','not production_generation','-x'])
    receipt=dict(scope='tiny actual MOSS/AutoencoderKL CUDA native-codec boundaries: normalized codec packing/decode at 2x/8x/16x; independent affine flow oracle/gradients, native-state CFG/edit/Control, malformed-state rejection, estimated-noise FP32/BF16; public VAE swap calibration/export/reload remains pending',
        pytest_exit=result,seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),torch_version=torch.__version__,
        owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True)
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True)
    sys.exit(result)

if __name__=='__main__':main()
