"""Actual CUDA MOSS crop-decode loss, perceptual gradients and mutable continuation."""
import argparse,json,sys,time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--training-previews',action='store_true')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch,pytest
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('Requires 8 GiB free CUDA memory')
    torch.set_num_threads(1)
    import moss_image_crop_decode_test as tests
    tests.test_full_crop_loss_and_gradients_match_independent_decoder.__defaults__=('cuda',)
    tests.test_random_unpacked_crop_and_context_halo_match_native_decode.__defaults__=('cuda',)
    tests.test_real_perceptual_and_color_metrics_have_finite_model_gradients.__defaults__=('cuda',)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    selection='cuda_crop_mutable_training_resume' if args.training_previews else 'full_crop_loss or random_unpacked or real_perceptual'
    result=pytest.main(['-q',str(root/'backend/tests/moss_image_crop_decode_test.py'),'-k',selection,'-x'])
    try:after=owner_state()
    except Exception as exc:after={'error':str(exc)}
    receipt=dict(scope='tiny actual CUDA MOSS crop decode: '+('eight native/packed/parent/hybrid/swapped Full/LoRA/ReLoRA/Control mutable preview/save/resume cases' if args.training_previews else '16 independent decoder loss/gradient and halo oracles, real LPIPS and color loss gradients'),
        pytest_exit=result,seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),owner_before=before,owner_after=after)
    args.output.mkdir(parents=True);(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True);sys.exit(result or (2 if 'error' in after else 0))


if __name__=='__main__':main()
