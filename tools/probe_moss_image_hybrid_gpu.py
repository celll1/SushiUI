"""Actual MOSS hybrid CUDA updates, checkpoint/skip storage and shared LoRA/Control."""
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
    import moss_image_hybrid_test as tests
    tests.test_hybrid_preserves_baseline_then_trains_every_added_parameter.__defaults__=('cuda',)
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    for cls in (LoRATrainer,ControlNetTrainer,FullParameterTrainer):
        original=cls.__init__
        def patched(self,*values,_original=original,**kwargs):
            kwargs['device']='cuda'
            return _original(self,*values,**kwargs)
        cls.__init__=patched
    captures=[]
    from core.training import checkpoint_runtime
    original_capture=checkpoint_runtime.capture_runtime
    def capture(trainer,**kwargs):
        value=original_capture(trainer,**kwargs)
        assert value['torch_device']=='cuda' and value['torch_cuda'].numel()>0
        captures.append(value['torch_cuda'].numel())
        return value
    checkpoint_runtime.capture_runtime=capture
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    result=pytest.main(['-q',str(root/'backend/tests/moss_image_hybrid_test.py'),'-k','preserves_baseline or parent_hybrid_lora or inherited_hybrid_control or parent_hybrid_full_training','-x'])
    receipt=dict(scope='tiny actual MOSS CUDA: 24 FP32/BF16 native/parent zero-addition parity and three-update all-added-parameter gradient/optimizer cases, checkpoint off/on and GPU/CPU/recomputed skips; floating/ConvRot-materialized parent Full and parent LoRA and native/parent Control shared update/preview/reload/unload/resume; not official-weight quality acceptance',pytest_exit=result,runtime_captures=len(captures),cuda_rng_state_bytes=sorted(set(captures)),seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name(),owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True);(args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True);sys.exit(result)


if __name__=='__main__':main()
