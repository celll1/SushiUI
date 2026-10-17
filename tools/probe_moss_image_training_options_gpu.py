"""Bounded CUDA proof for partial MOSS checkpointing and parent ReLoRA."""
import argparse,json,sys,time,gc
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch,pytest
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:
        raise RuntimeError('Requires 8 GiB currently free CUDA memory')
    torch.set_num_threads(1);torch.cuda.reset_peak_memory_stats()
    started=time.monotonic();file=str(root/'backend/tests/moss_image_checkpoint_options_test.py')
    with torch.device('cuda'):
        core=pytest.main(['-q',file,'-k','checkpoint_gradients_and_replay','-x'])
    gc.collect();torch.cuda.empty_cache()
    shared=None;captures=[]
    if core==0:
        from core.training.lora_trainer import LoRATrainer
        original=LoRATrainer.__init__
        def patched(self,*values,**kwargs):
            kwargs['device']='cuda'
            return original(self,*values,**kwargs)
        LoRATrainer.__init__=patched
        from core.training import checkpoint_runtime
        original_capture=checkpoint_runtime.capture_runtime
        def capture(trainer,**kwargs):
            value=original_capture(trainer,**kwargs)
            assert value['torch_device']=='cuda' and value['torch_cuda'].numel()>0
            captures.append(value['torch_cuda'].numel())
            return value
        checkpoint_runtime.capture_runtime=capture
        shared=pytest.main(['-q',file,str(root/'backend/tests/moss_image_parent_relora_test.py'),
            '-k','(shared_parent_lora or parent_relora) and not public_http','-x'])
    result=core or shared or 0
    receipt=dict(scope='tiny real native MOSS: 24 FP32 CUDA selective-checkpoint output/gradient/replay cases over native, gated residual and parent grids; 11 shared parent LoRA/ReLoRA update, preview, cumulative reload, post-merge continuation and rejection cases; not official-weight quality acceptance',
        core_exit=core,shared_exit=shared,pytest_exit=result,runtime_captures=len(captures),cuda_rng_state_bytes=sorted(set(captures)),
        seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),torch_version=torch.__version__,owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True)
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True)
    sys.exit(result)

if __name__=='__main__':main()
