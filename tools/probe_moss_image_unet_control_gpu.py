"""Bounded CUDA proof for MOSS equipped U-Net Control and shared continuation."""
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
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('Requires 8 GiB currently free CUDA memory')
    torch.set_num_threads(1);torch.cuda.reset_peak_memory_stats()
    started=time.monotonic();file=str(root/'backend/tests/moss_image_unet_control_test.py')
    with torch.device('cuda'):
        core=pytest.main(['-q',file,'-k','grid_replay_and_artifact','-x'])
    gc.collect();torch.cuda.empty_cache()
    shared=None
    if core==0:
        from core.training.controlnet_trainer import ControlNetTrainer
        original=ControlNetTrainer.__init__
        def patched(self,*values,**kwargs):
            kwargs['device']='cuda'
            return original(self,*values,**kwargs)
        ControlNetTrainer.__init__=patched
        shared=pytest.main(['-q',str(root/'backend/tests/moss_image_control_training_test.py'),'-k','unet_shared_continuation or parent_shared_continuation','-x'])
    result=core or shared or 0
    receipt=dict(scope='tiny native MOSS equipped residual U-Net Control: six CUDA variable-grid, parent-token prefix, teacher-replay, checkpoint, artifact and frozen-body cases; four shared paired-data continuation/preview cases including MNT2/GAS4; not official-weight quality acceptance',
        core_exit=core,shared_exit=shared,pytest_exit=result,seconds=time.monotonic()-started,
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),torch_version=torch.__version__,owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True)
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
    sys.exit(result)

if __name__=='__main__':main()
