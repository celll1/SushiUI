"""Bounded official MOSS LoRA image-dataset GPU integration probe, without server mutation."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from probe_moss_image_gpu import owner_state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--image',type=Path,action='append',required=True)
    parser.add_argument('--prompt',required=True)
    parser.add_argument('--size',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    before=owner_state()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    from core.training.lora_trainer import LoRATrainer
    from api.arch_capabilities import TRAINING_UNSUPPORTED
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<32*1024**3:
        raise RuntimeError('Probe requires32 GiB currently free CUDA memory')
    if any(not image.is_file() for image in args.image):raise FileNotFoundError('Probe image is missing')
    output=args.output.resolve()
    if output.exists():raise FileExistsError('Use a fresh output directory')
    output.mkdir(parents=True)
    # The public gate remains closed; this isolated process exercises its staged handler.
    TRAINING_UNSUPPORTED['moss_image']={}
    trainer=LoRATrainer(model_path=args.checkpoint,output_dir=str(output/'run'),device='cuda',
        lora_rank=4,lora_alpha=4,lora_dtype='fp32',weight_dtype='bf16',training_dtype='bf16',
        vae_dtype='fp32',mixed_precision=True,attention_backend='native',
        train_config={'seed':17,'gradient_checkpointing':True,'latent_encoding_mode':'swap_onthefly',
                      'text_encoding_mode':'swap_onthefly'})
    def digest():
        values={key.replace('.original_module.','.') : value for key,value in trainer.transformer.state_dict().items()
                if '.lora_down.' not in key and '.lora_up.' not in key}
        result=hashlib.sha256()
        for key in sorted(values):
            result.update(key.encode());result.update(values[key].detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        return result.hexdigest()
    try:
        initial=digest()
        from PIL import Image
        items=[]
        for image in args.image:
            with Image.open(image) as decoded:width,height=decoded.size
            items.append(dict(image_path=str(image.resolve()),caption=args.prompt,width=width,height=height))
        dataset=SimpleNamespace(unique_id='moss-official-gpu-probe',dataset_root=output,items=items,
            reload_for_epoch=lambda **kwargs:None)
        progress=[]
        def callback(**event):
            owner_state()
            if event.get('phase')=='training':
                progress.append(event)
                print(json.dumps(event),flush=True)
        torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        trainer.train([dataset],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,
            sample_every_n_steps=0,sample_prompts=[],enable_bucketing=False,base_resolutions=[args.size],
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',progress_callback=callback)
        torch.cuda.synchronize()
        seconds=time.monotonic()-started
        final=digest()
        assert initial==final and trainer._optimizer_update_step==2
        checkpoints=list(trainer.output_dir.glob('*step_000002.safetensors'))
        assert len(checkpoints)==1
        receipt=dict(scope='official packed Base DiT+Qwen+VAE, real LoRATrainer image-dataset2 updates; standalone process, public methods still gated',
            checkpoint=args.checkpoint,images=[image.name for image in args.image],prompt=args.prompt,size=args.size,
            steps=2,rank=4,seed=17,optimizer='AdamW',gradient_checkpointing=trainer.transformer.gradient_checkpointing,
            applied_updates=trainer._optimizer_update_step,progress=progress,
            frozen_sha256_before=initial,frozen_sha256_after=final,seconds=seconds,
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
            device=torch.cuda.get_device_name(),torch_version=torch.__version__,owner_before=before,owner_after=owner_state(),
            adapter_file=checkpoints[0].name,adapter_bytes=checkpoints[0].stat().st_size)
        (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt),flush=True)
    finally:
        for key in ('transformer','text_encoder','vae'):
            module=getattr(trainer,key,None)
            if module is not None:module.to('cpu')
        gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
