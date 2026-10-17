"""Bounded CUDA proof for native MOSS parent IO and shared Full continuation."""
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
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:raise RuntimeError('Requires8 GiB currently free CUDA memory')
    torch.set_num_threads(1);torch.cuda.reset_peak_memory_stats()
    started=time.monotonic();file=str(root/'backend/tests/moss_image_parent_grid_test.py')
    with torch.device('cuda'):
        core=pytest.main(['-q',file,'-k','initial_identity_learning or layout_matches_native','-x'])
    gc.collect();torch.cuda.empty_cache()
    shared=None
    if core==0:
        from core.training.full_parameter_trainer import FullParameterTrainer
        original=FullParameterTrainer.__init__
        def patched(self,*values,**kwargs):
            kwargs['device']='cuda'
            return original(self,*values,**kwargs)
        FullParameterTrainer.__init__=patched
        shared=pytest.main(['-q',file,'-k','full_shared_training or pending_gradient_continuation','-x'])
    result=core or shared or 0
    receipt=dict(scope='tiny real native MOSS parent IO: five FP32 CUDA packing/batch/prefix/checkpoint/reload cases; three actual shared Full train/export/resume cases including packed-base materialization, native preview alignment and MNT2/GAS4 pending-gradient continuation; not official Full-weight acceptance',
        core_exit=core,shared_exit=shared,pytest_exit=result,seconds=time.monotonic()-started,
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),torch_version=torch.__version__,owner_before=before,owner_after=owner_state())
    args.output.mkdir(parents=True)
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
    sys.exit(result)

if __name__=='__main__':main()
