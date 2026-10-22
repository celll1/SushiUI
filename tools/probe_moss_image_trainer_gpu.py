"""Bounded official MOSS LoRA/Control image-dataset GPU probe, without server mutation."""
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
    parser.add_argument('--control-image',type=Path,action='append')
    parser.add_argument('--prompt',required=True)
    parser.add_argument('--size',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--unet',action='store_true')
    parser.add_argument('--guidance-weight',type=float,required=True)
    parser.add_argument('--sample-size',type=int,required=True)
    parser.add_argument('--sample-steps',type=int,required=True)
    parser.add_argument('--crop-decode-loss-enable',action='store_true')
    parser.add_argument('--crop-decode-loss-weight',type=float)
    parser.add_argument('--crop-decode-loss-margin-cells',type=int)
    parser.add_argument('--crop-decode-loss-out-cells',type=int)
    parser.add_argument('--crop-decode-loss-metric')
    parser.add_argument('--crop-decode-loss-snr-range')
    parser.add_argument('--regularization-type',choices=('snr','energy','both'))
    for name in ('snr','energy'):
        parser.add_argument('--'+name+'-regularization-weight',type=float)
        parser.add_argument('--'+name+'-penalty-mode')
        parser.add_argument('--'+name+'-timestep-adaptive',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--energy-normalize-by-pixels',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--debug-latents',action='store_true')
    parser.add_argument('--debug-latents-every',type=int)
    parser.add_argument('--debug-latent-view',choices=('latent','pixel'))
    parser.add_argument('--convergence-diagnostics-enable',action='store_true')
    parser.add_argument('--convergence-diagnostics-interval',type=int)
    parser.add_argument('--repa-enable',action='store_true')
    for key in ('repa-encoder-source','repa-tagger-model-dir','repa-siglip2-repo'):
        parser.add_argument('--'+key)
    for key in ('repa-align-depth','repa-encoder-resolution','repa-profile-steps'):
        parser.add_argument('--'+key,type=int)
    for key in ('repa-weight','repa-proj-lr-factor'):
        parser.add_argument('--'+key,type=float)
    args=parser.parse_args()
    repa={key:getattr(args,key) for key in ('repa_encoder_source','repa_tagger_model_dir','repa_siglip2_repo','repa_align_depth','repa_encoder_resolution','repa_profile_steps','repa_weight','repa_proj_lr_factor') if getattr(args,key) is not None}
    if args.repa_enable:repa['repa_enable']=True
    diagnostics={key:getattr(args,key) for key in ('debug_latents_every','convergence_diagnostics_interval') if getattr(args,key) is not None}
    for key in ('debug_latents','convergence_diagnostics_enable'):
        if getattr(args,key):diagnostics[key]=True
    debug_config={} if args.debug_latent_view is None else {'qwen_debug_latent_view':args.debug_latent_view}
    regularization={key:getattr(args,key) for key in ('regularization_type','snr_regularization_weight','snr_penalty_mode','snr_timestep_adaptive','energy_regularization_weight','energy_penalty_mode','energy_timestep_adaptive','energy_normalize_by_pixels') if getattr(args,key) is not None}
    crop={key:getattr(args,key) for key in ('crop_decode_loss_weight','crop_decode_loss_margin_cells','crop_decode_loss_out_cells','crop_decode_loss_metric','crop_decode_loss_snr_range') if getattr(args,key) is not None}
    if args.crop_decode_loss_enable:crop['crop_decode_loss_enable']=True
    before=owner_state()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    from core.training.lora_trainer import LoRATrainer
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<32*1024**3:
        raise RuntimeError('Probe requires32 GiB currently free CUDA memory')
    if any(not image.is_file() for image in args.image):raise FileNotFoundError('Probe image is missing')
    if args.control_image:
        if args.unet:raise ValueError('MOSS Control U-Net acceptance is pending')
        if len(args.control_image)!=len(args.image) or any(not image.is_file() for image in args.control_image):
            raise ValueError('Supply one existing control image per target')
    output=args.output.resolve()
    if output.exists():raise FileExistsError('Use a fresh output directory')
    output.mkdir(parents=True)
    method=dict(lora_rank=4,lora_alpha=4,lora_dtype='fp32')
    factory=LoRATrainer
    if args.control_image:
        from core.training.controlnet_trainer import ControlNetTrainer
        factory=ControlNetTrainer
        method=dict(controlnet_type='lllite',lllite_rank=4)
    trainer=factory(model_path=args.checkpoint,output_dir=str(output/'run'),device='cuda',
        **method,weight_dtype='bf16',training_dtype='bf16',
        vae_dtype='fp32',mixed_precision=True,attention_backend='native',
        train_config={'seed':17,'gradient_checkpointing':True,'latent_encoding_mode':'swap_onthefly',
                      'text_encoding_mode':'swap_onthefly','bucket_strategy':'resize',
                      'controlnet_type':'lllite' if args.control_image else None,
                      'dit_rewiring_mode':'configure' if args.unet else 'inherit',
                      'moss_image_max_sequence_length':512,'guidance_loss_weight':args.guidance_weight,
                      'guidance_loss_mix_mode':'blend','sample_every':1 if args.sample_size else 0,**crop,**regularization,**diagnostics,**debug_config,**repa})
    def digest():
        values={key.replace('.original_module.','.') : value for key,value in trainer.transformer.state_dict().items()
                if '.lora_down.' not in key and '.lora_up.' not in key and not key.startswith('rewiring_preservation.')}
        result=hashlib.sha256()
        for key in sorted(values):
            result.update(key.encode());result.update(values[key].detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        return result.hexdigest()
    def vae_digest():
        result=hashlib.sha256()
        for key,value in sorted(trainer.vae.state_dict().items()):
            result.update(key.encode());result.update(value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
        return result.hexdigest()
    crop_metrics=[];regularization_metrics=[];diagnostic_metrics=[];repa_metrics=[]
    native_metric=trainer.log_extra_metric
    def metric(name,value):
        if name.startswith('diag_'):diagnostic_metrics.append(dict(name=name,value=float(value.detach().cpu() if torch.is_tensor(value) else value)))
        if name=='repa_loss' or name.startswith('repa_profile_'):repa_metrics.append(dict(name=name,value=float(value.detach().cpu() if torch.is_tensor(value) else value)))
        if name in ('snr_regularization_loss','energy_regularization_loss'):regularization_metrics.append(dict(name=name,value=float(value.detach().cpu() if torch.is_tensor(value) else value)))
        if name.startswith('crop_decode_'):crop_metrics.append(dict(name=name,value=float(value.detach().cpu() if torch.is_tensor(value) else value)))
        return native_metric(name,value)
    trainer.log_extra_metric=metric
    try:
        initial=digest()
        vae_initial=vae_digest()
        from PIL import Image
        items=[]
        for index,image in enumerate(args.image):
            with Image.open(image) as decoded:width,height=decoded.size
            items.append(dict(image_path=str(image.resolve()),caption=args.prompt,width=width,height=height,
                reference_images=[str(args.control_image[index].resolve())] if args.control_image else []))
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
        checkpoint_calls=[]
        import torch.utils.checkpoint as checkpoint_module
        native_checkpoint=checkpoint_module.checkpoint
        def record_checkpoint(*values,**kwargs):
            checkpoint_calls.append(1)
            return native_checkpoint(*values,**kwargs)
        checkpoint_module.checkpoint=record_checkpoint
        prompts=[{'positive':args.prompt,'negative':'',**({'condition_image_path':str(args.control_image[0].resolve())} if args.control_image else {})}]
        trainer.train([dataset],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,
            sample_every_n_steps=1 if args.sample_size else 0,sample_prompts=prompts,
            sample_width=args.sample_size or args.size,sample_height=args.sample_size or args.size,
            sample_steps=args.sample_steps,sample_guidance_scale=3.,sample_seed=14,
            enable_bucketing=False,base_resolutions=[args.size],
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',progress_callback=callback,**crop,**diagnostics)
        torch.cuda.synchronize()
        seconds=time.monotonic()-started
        final=digest()
        vae_final=vae_digest()
        assert vae_initial==vae_final
        assert initial==final and trainer._optimizer_update_step==2 and checkpoint_calls
        sample_files=list((trainer.output_dir/'samples').glob('*.webp')) if args.sample_size else []
        if args.sample_size:assert len(sample_files)>=2
        gates={name:float(value.gate.detach()) for name,value in getattr(trainer.transformer,'rewiring_preservation',SimpleNamespace(regions={})).regions.items()}
        if args.unet:assert gates and any(value!=0 for value in gates.values())
        checkpoints=list(trainer.output_dir.glob('*step_000002.safetensors'))
        assert len(checkpoints)==1
        receipt=dict(scope='official packed DiT+Qwen+VAE shared image-dataset2 updates with optional Control, output-preserving U-Net, guidance and native samples; standalone process',
            training_method='controlnet' if args.control_image else 'lora',
            control_images=[path.name for path in args.control_image or []],
            checkpoint=args.checkpoint,images=[image.name for image in args.image],prompt=args.prompt,size=args.size,
            steps=2,rank=4,seed=17,optimizer='AdamW',unet=args.unet,unet_gates=gates,
            guidance_weight=args.guidance_weight,sample_size=args.sample_size,sample_steps=args.sample_steps,
            sample_files=[file.name for file in sample_files],checkpoint_calls=len(checkpoint_calls),gradient_checkpointing=trainer.transformer.gradient_checkpointing,
            applied_updates=trainer._optimizer_update_step,progress=progress,
            frozen_sha256_before=initial,frozen_sha256_after=final,vae_sha256_before=vae_initial,vae_sha256_after=vae_final,
            repa_options=repa,repa_metrics=repa_metrics,repa_sidecars=[file.name for file in trainer.output_dir.glob("*.repa.safetensors")],
            crop_options=crop,crop_metrics=crop_metrics,regularization_options=regularization,regularization_metrics=regularization_metrics,diagnostics_options={**diagnostics,**debug_config},diagnostic_metrics=diagnostic_metrics,
            debug_files=sorted(str(file.relative_to(trainer.output_dir)) for file in (trainer.output_dir/'debug').rglob('*') if file.is_file()),
            diagnostic_files=sorted(str(file.relative_to(trainer.output_dir)) for file in (trainer.output_dir/'samples').glob('*_diag*') if file.is_file()),seconds=seconds,
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
            device=torch.cuda.get_device_name(),torch_version=torch.__version__,owner_before=before,owner_after=owner_state(),
            adapter_file=checkpoints[0].name,adapter_bytes=checkpoints[0].stat().st_size)
        (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt),flush=True)
    finally:
        for key in ('transformer','text_encoder','vae','controlnet'):
            module=getattr(trainer,key,None)
            if module is not None:module.to('cpu')
        gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
