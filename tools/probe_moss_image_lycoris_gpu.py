"""Actual CUDA MOSS additive adapters: streamed inference and shared training."""
import argparse,json,sys,time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--training-only',action='store_true')
    mode.add_argument('--precision-only',action='store_true')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch,pytest
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:
        raise RuntimeError('Requires 8 GiB free CUDA memory')
    torch.set_num_threads(1)
    import moss_image_lycoris_test as tests
    tests.test_production_extended_adapters_streamed_operations.__defaults__=(True,)
    tests.test_extended_adapter_failure_restores_next_run.__defaults__=(True,)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    selection='cuda_extended' if args.training_only else 'production_extended or failure_restores or cuda_extended or cuda_low_precision'
    if args.precision_only:selection='cuda_low_precision'
    result=pytest.main(['-q',str(root/'backend/tests/moss_image_lycoris_test.py'),
        '-k',selection,'-x'])
    scope='50 actual tiny CUDA cases: LoHa/LoKr FP16/BF16 update/reload on floating and ConvRot bases; four production operations with Control/CFG/SLG, resident/streamed equality on native/packed/gated/parent-hybrid grids; cancellation and failure cleanup; shared mutable LoHa/LoKr training, saved previews and optimizer continuation on native/packed/parent-hybrid grids. Not official-weight quality acceptance.'
    if args.training_only:scope='Six actual CUDA LoHa/LoKr mutable training + saved preview + exact continuation cases on native/packed/parent-hybrid grids; final centralized transfer-capability preflight.'
    if args.precision_only:scope="Eight actual CUDA FP16/BF16 LoHa/LoKr updates and FP32 factor-preserving inference reloads on native/ConvRot bases; nonzero factors expose precision errors above the rounding floor."
    receipt=dict(scope=scope,
        selection=selection,training_only=args.training_only,precision_only=args.precision_only,pytest_exit=result,seconds=time.monotonic()-started,
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True)
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True)
    sys.exit(result)


if __name__=='__main__':main()
