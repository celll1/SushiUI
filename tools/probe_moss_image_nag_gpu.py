"""Actual CUDA MOSS attention-output NAG and shared trainer preview continuation."""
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
    import moss_image_nag_test as tests
    tests.test_attention_pair_matches_independent_true_length_queries.__defaults__=('cuda',)
    tests.test_model_nag_variable_text_lengths_and_restoration.__defaults__=(True,)
    tests.test_native_stage_cutoff_and_disabled_identity.__defaults__=('cuda',)
    tests.test_nag_adapted_production_streaming.__defaults__=(True,)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    selection='cuda_nag_mutable_preview_resume' if args.training_previews else 'attention_pair or variable_text_lengths or native_stage_cutoff or adapted_production'
    result=pytest.main(['-q',str(root/'backend/tests/moss_image_nag_test.py'),'-k',selection,'-x'])
    try:after=owner_state()
    except Exception as exc:after={'error':str(exc)}
    receipt=dict(scope='tiny actual CUDA MOSS NAG: '+('two native/parent-hybrid Full mutable preview/save/resume cases' if args.training_previews else 'independent true-length attention oracles, native/packed/parent/hybrid models with Control, stage cutoffs/no-op identity, all four resident/streamed production operations with LoRA/Control/CFG/SLG'),
        pytest_exit=result,seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),owner_before=before,owner_after=after)
    args.output.mkdir(parents=True);(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True);sys.exit(result or (2 if 'error' in after else 0))


if __name__=='__main__':main()
