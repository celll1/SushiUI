"""Bounded actual MOSS Full VAE swap, adapter and continuation CUDA checks."""
import argparse,json,sys,time
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root/'backend'),str(root/'backend/tests'),str(root/'tools')]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scope',choices=('swap','native_bundle'),default='swap')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    from probe_moss_image_gpu import owner_state
    before=owner_state()
    import torch,pytest
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<8*1024**3:
        raise RuntimeError('Requires 8 GiB currently free CUDA memory')
    torch.set_num_threads(1)
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    for cls in (FullParameterTrainer,LoRATrainer,ControlNetTrainer):
        original=cls.__init__
        def patched(self,*values,_original=original,**kwargs):
            kwargs['device']='cuda'
            return _original(self,*values,**kwargs)
        cls.__init__=patched
    from core.training import checkpoint_runtime
    original_capture=checkpoint_runtime.capture_runtime
    captures=[]
    def capture(trainer,**kwargs):
        value=original_capture(trainer,**kwargs)
        assert value['torch_device']=='cuda' and value['torch_cuda'].numel()>0
        captures.append(value['torch_cuda'].numel())
        return value
    checkpoint_runtime.capture_runtime=capture
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    testfile='moss_image_vae_swap_test.py' if args.scope=='swap' else 'moss_image_native_bundle_test.py'
    result=pytest.main(['-q',str(root/'backend/tests'/testfile),'-k','not public_http','-x'])
    receipt=dict(test_scope=args.scope,scope='tiny actual MOSS/Qwen/Flux2 to AutoencoderKL paired Full swaps: channel contraction/expansion, scale2/16, bundled/locator restoration without native VAE folder, previews and production generation, parent IO resume, MNT2/GAS4 pending gradients, inherited LoRA/ReLoRA/Control and strict corrupt artifact refusal; FP32; not official-weight quality acceptance',
        pytest_exit=result,runtime_captures=len(captures),cuda_rng_state_bytes=sorted(set(captures)),seconds=time.monotonic()-started,
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
        device=torch.cuda.get_device_name(),torch_version=torch.__version__,owner_before=before,owner_after=owner_state())
    if args.scope=='native_bundle':receipt['scope']='tiny actual native MOSS Full single/sharded bundled Flux2 codec: BN/FP32 identity, train/preview/export/production generation/resume and inherited LoRA without original VAE directory, strict corrupt payload rejection; not official-weight acceptance'
    args.output.mkdir(parents=True)
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt),flush=True)
    sys.exit(result)

if __name__=='__main__':main()
