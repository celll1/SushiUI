"""Actual CUDA MOSS flow-solver oracles and adapted production image operations."""
import argparse,json,sys,time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--training-previews',action='store_true');mode.add_argument('--native-parity',action='store_true')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch,pytest
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('Requires 8 GiB free CUDA memory')
    torch.set_num_threads(1)
    import moss_image_sampling_test as tests
    tests.test_all_flow_solvers_recover_exact_clean_oracle.__defaults__=('cuda',)
    tests.test_production_all_operations_with_parent_hybrid_lora_control_streaming.__defaults__=(True,)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    if args.native_parity:
        import moss_image_runtime_test as reference
        original=reference.fixture
        def fixture():
            model,positive,negative=original()
            return model.to('cuda'),positive.to('cuda'),negative.to('cuda')
        reference.fixture=fixture
        result=pytest.main(['-q',str(root/'backend/tests/moss_image_runtime_test.py'),'-k','euler_cfg_and_slg_match_upstream','-x'])
    else:
        selection='cuda_new_solver_previews' if args.training_previews else 'exact_clean_oracle or production_all_operations'
        result=pytest.main(['-q',str(root/'backend/tests/moss_image_sampling_test.py'),'-k',selection,'-x'])
    detail='mutable parent-hybrid Full previews/save/resume and per-image solver metadata, all six samplers and three schedules' if args.training_previews else 'six native Euler upstream CUDA CFG/SLG output comparisons' if args.native_parity else '180 actual tiny CUDA cases: six flow samplers, three native-snapped schedules, one/two/five-step exact-clean oracle and partial starts, four production image operations with LoRA/Control/parent-hybrid/CFG/SLG, resident/streamed image equality, seeded stochastic steps and cleanup; not official-weight quality acceptance'
    receipt=dict(scope=detail,pytest_exit=result,seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True);(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True);sys.exit(result)


if __name__=='__main__':main()
