"""Actual CUDA stage oracles, adapted production operations and mutable previews."""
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
    import moss_image_guidance_test as tests
    tests.test_native_sigma_stage_cfg_oracle.__defaults__=('cuda',)
    tests.test_snr_guidance_is_per_image.__defaults__=('cuda',)
    tests.test_signed_quantile_clips_final_cfg_slg_velocity.__defaults__=('cuda',)
    tests.test_advanced_guidance_production_streaming.__defaults__=(True,)
    tests.test_adaptive_unity_rows_preserve_conditional_prediction.__defaults__=('cuda',)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    selection='cuda_guidance_preview_resume' if args.training_previews else 'native_sigma_stage or snr_guidance or signed_quantile or advanced_guidance_production or adaptive_unity_rows'
    result=pytest.main(['-q',str(root/'backend/tests/moss_image_guidance_test.py'),'-k',selection,'-x'])
    try:after=owner_state()
    except Exception as exc:after={'error':str(exc)}
    receipt=dict(scope='tiny actual CUDA advanced CFG; '+('six mutable native/parent-hybrid Full preview/save/resume cases' if args.training_previews else '28 stage/SNR/signed-velocity/unity oracles and 36 resident/streamed LoRA+Control+SLG production cases across four operations, native/packed/parent-hybrid bases'),
        pytest_exit=result,seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),owner_before=before,owner_after=after)
    args.output.mkdir(parents=True);(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True);sys.exit(result or (2 if 'error' in after else 0))


if __name__=='__main__':main()
