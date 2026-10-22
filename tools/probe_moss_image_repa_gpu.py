"""Bounded CUDA MOSS REPA math, half-precision masters and mutable continuation."""
import argparse,json,sys,time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mutable',action='store_true')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch,pytest
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('Requires 8 GiB free CUDA memory')
    torch.set_num_threads(1)
    import moss_image_repa_test as tests
    tests.test_native_loss_and_all_gradients_match_independent_image_token_oracle.__defaults__=('cuda',)
    tests.test_checkpointed_real_profile_tap_preserves_grid_gradients_and_clears_replay.__defaults__=('cuda',)
    selection='cuda_repa_mutable' if args.mutable else 'native_loss_and_all or checkpointed_real_profile or cuda_half_precision'
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    result=pytest.main(['-q',str(root/'backend/tests/moss_image_repa_test.py'),'-k',selection,'-x'])
    try:after=owner_state()
    except Exception as exc:after={'error':str(exc)}
    receipt=dict(scope='tiny actual CUDA MOSS REPA: '+('eight Full/LoRA/ReLoRA/Control native/packed/parent/hybrid/swapped mutable preview/save/resume and projector comparisons' if args.mutable else 'two independent FP32 loss/all-gradient oracles, six topology checkpoint/grid/gradient comparisons and two FP16/BF16 FP32-master cases'),
        pytest_exit=result,seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),owner_before=before,owner_after=after)
    args.output.mkdir(parents=True);(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True);sys.exit(result or (2 if 'error' in after else 0))


if __name__=='__main__':main()
