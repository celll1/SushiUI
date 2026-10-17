"""Run bounded tiny real-model CUDA continuation/ReLoRA checks without server mutation."""
import sys,json,time,argparse
from pathlib import Path

def main():
    ROOT=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(ROOT/'backend'),str(ROOT/'backend/tests'),str(ROOT/'tools')]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh probe output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch
    assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>8*1024**3
    torch.set_num_threads(1)
    from core.training.lora_trainer import LoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    for cls in (LoRATrainer,FullParameterTrainer,ControlNetTrainer):
        original=cls.__init__
        def patched(self,*args,_original=original,**kwargs):
            kwargs['device']='cuda'
            return _original(self,*args,**kwargs)
        cls.__init__=patched
    from core.training import checkpoint_runtime
    original_capture=checkpoint_runtime.capture_runtime
    captures=[]
    def record(trainer,**kwargs):
        value=original_capture(trainer,**kwargs)
        assert value['torch_device']=='cuda' and value['torch_cuda'].numel()>0
        captures.append(value['torch_cuda'].numel())
        return value
    checkpoint_runtime.capture_runtime=record
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    import pytest
    result=pytest.main(['-q',str(ROOT/'backend/tests/moss_image_trainer_test.py'),str(ROOT/'backend/tests/moss_image_training_public_test.py'),str(ROOT/'backend/tests/moss_image_control_training_test.py'),'-k','test_shared_checkpoint_weight_and_optimizer_continuation or test_relora_shared_dataset_loop_exports_merged_updates or test_relora_postmerge_continuation or test_control_shared_dataset_and_continuation','-x'])
    receipt=dict(scope='actual tiny MOSS/Qwen/Flux2 shared LoRA, Full and paired Control FP32 CUDA stochastic continuation, ordinary and MNT2/GAS4 plus epoch-boundary; native FP32 ReLoRA merge/export and post-merge continuation with seven rejection cases',
        pytest_exit=result,runtime_captures=len(captures),cuda_rng_state_bytes=sorted(set(captures)),
        seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),torch_version=torch.__version__,owner_before=before,owner_after=owner_state())
    output=args.output;output.mkdir(parents=True)
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
    sys.exit(result)

if __name__=='__main__':main()
