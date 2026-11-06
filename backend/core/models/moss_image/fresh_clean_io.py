"""MOSS text/packed-state wiring for the shared fresh clean-readout fit."""
import torch


def calibrate_clean_readout(trainer,datasets):
    from core.models.components.fresh_clean_io import fit_readout
    from core.models.components.native_io_calibration import NativeImageReadout
    from core.models.components.vae_registry import _pack_2x2,_unpack_2x2
    from core.training.ops.moss_image_ops import encode_prompt
    from core.training.optimizer_residency import park_optimizer_state
    from core.training.base_trainer import all_optimizers
    model,encoder=trainer.transformer,trainer.text_encoder
    pair=model.vae_latent_bridge
    images=getattr(pair,'_clean_calibration_images',())
    if not images:raise ValueError('Fresh MOSS clean readout requires paired calibration images')
    captions={item['image_path']:item.get('caption') or item.get('raw_caption') or ''
        for dataset in datasets for item in dataset.items if item.get('image_path')}
    roots=[value for value in (model,encoder) if value is not None]
    devices=[(root,next(root.parameters()).device) for root in roots]
    modes=[(module,module.training) for root in roots for module in root.modules()]
    device=torch.device(trainer.device);contexts=[]
    rng_devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    try:
        with torch.random.fork_rng(devices=rng_devices),park_optimizer_state(all_optimizers(trainer),list(encoder.parameters())):
            model.to('cpu').eval();encoder.to(device).eval()
            with torch.no_grad():
                for path,_ in images:
                    trainer._check_stop_requested()
                    contexts.append(encode_prompt(trainer,captions[path]))
            encoder.to('cpu')
            if device.type=='cuda':torch.cuda.empty_cache()
            model.to(device).eval()
            generator=torch.Generator(device=device).manual_seed(1729)
            def examples():
                for (_,clean),condition in zip(images,contexts):
                    clean=clean.to(device=device,dtype=trainer.training_dtype)
                    for fraction in (.05,.25,.5,.75,1.):
                        trainer._check_stop_requested()
                        noise=torch.randn(clean.shape,generator=generator,device=device,dtype=clean.dtype)
                        yield (1-fraction)*clean+fraction*noise,clean.new_tensor([fraction]),condition
            def predict(network,state,sigma,condition):
                text,mask=condition
                text=text.to(device=device,dtype=trainer.training_dtype)
                if text.ndim==2:text=text[None]
                mask=mask.to(device)
                if mask.ndim==1:mask=mask[None]
                with torch.autocast(device.type,dtype=trainer.training_dtype,enabled=trainer.training_dtype!=torch.float32):
                    value=network(_pack_2x2(state),sigma*1000,text,mask).sample
                return _unpack_2x2(value)
            layout=NativeImageReadout.from_alignment(pair.declaration,patch=2,channel_order='outer')
            receipt=fit_readout(model,examples(),predict,readout=model.final_linear_video,layout=layout,ridge=.01)
            print(f"{getattr(trainer,'log_prefix','[MOSS]')} Clean readout ready: {receipt['samples']} patch rows; output R absent")
    finally:
        contexts.clear()
        for root,previous in devices:root.to(previous)
        for module,training in modes:module.training=training
