"""Actual CUDA floating-base MOSS DoRA, generation and mutable continuation."""
import argparse,json,sys,time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume-only',action='store_true')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch,pytest
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:
        raise RuntimeError('Requires 8 GiB free CUDA memory')
    torch.set_num_threads(1)
    import moss_image_dora_test as tests
    tests.test_dora_control_and_streamed_production_operations.__defaults__=(True,)
    tests.test_dora_failure_restores_following_run.__defaults__=(True,)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    selection='cuda_dora_mutable' if args.resume_only else 'production_operations or failure_restores or cuda_dora'
    result=pytest.main(['-q',str(root/'backend/tests/moss_image_dora_test.py'),'-k',
        selection,'-x'])
    scope='22 actual tiny CUDA cases: floating-base DoRA with magnitude/factor persistence, FP16/BF16 updates/reload, four native/gated/parent/parent-hybrid production operations with Control/CFG/SLG and resident/streamed equality; failure cleanup; mutable native/parent-hybrid shared training, previews and exact optimizer continuation. No quantized-target DoRA or official quality acceptance.'
    if args.resume_only:scope='Two actual CUDA mutable DoRA training/preview/resume cases after final non-finite/overflow checkpoint guard; native and parent-hybrid grids.'
    receipt=dict(scope=scope,resume_only=args.resume_only,
        pytest_exit=result,seconds=time.monotonic()-started,
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True)
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True)
    sys.exit(result)


if __name__=='__main__':main()
