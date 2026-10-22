"""Bounded MOSS mutable-block CPU/CUDA transfer and trainer integration probe."""
import argparse,json,sys,time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch,pytest
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('Requires 8 GiB free CUDA memory')
    torch.set_num_threads(1)
    import moss_image_block_offload_test as tests
    tests.test_mutable_native_backward_matches_resident_and_preserves_masters.__defaults__=(True,)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    result=pytest.main(['-q',str(root/'backend/tests/moss_image_block_offload_test.py'),str(root/'backend/tests/ringbuffer_partial_block_cuda_test.py'),str(root/'backend/tests/adamw8bit_ringbuffer_bias_correction_test.py'),'-x'])
    receipt=dict(scope='tiny actual MOSS mutable-block transfers, native/plain residual/parent/hybrid/parent-hybrid grids, resident learned corrections and GPU/CPU saved skips, forced swapped-tail checkpointing, resident update oracle, master residency, shared training/previews/save/resume with four fused optimizers; FP32 trainers plus FP32/BF16 partial-block kernel oracles and reload; not official-weight acceptance',
        pytest_exit=result,seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True);(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True);sys.exit(result)


if __name__=='__main__':main()
