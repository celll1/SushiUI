"""Offline clean-head initialization; no source predictor survives calibration."""
import torch
from core.models.components.fresh_clean_io import flat_calibration


def fit_readout(model, examples, predict, *, ridge):
    from core.models.components.fresh_clean_io import fit_readout as fit_native
    from core.models.components.native_io_calibration import NativeImageReadout
    layout=NativeImageReadout.from_alignment(model.vae_latent_bridge.declaration,
        patch=model.patch_spatial,channel_order='inner')
    return fit_native(model,examples,predict,readout=model.final_layer.linear,layout=layout,ridge=ridge)


def calibrate_clean_readout(trainer, datasets):
    from core.training.ops.anima_ops import encode_prompt
    from core.training.optimizer_residency import park_optimizer_state
    from core.training.base_trainer import all_optimizers
    model, te = trainer.transformer, trainer.text_encoder
    pair = model.vae_latent_bridge
    images = getattr(pair, '_clean_calibration_images', ())
    if not images:
        raise ValueError('Fresh clean-head calibration requires the paired native image samples')
    print(f"{getattr(trainer, 'log_prefix', '[Anima]')} Calibrating R-free clean readout: {len(images)} images, five noise levels")
    captions = {item['image_path']: item.get('caption') or item.get('raw_caption') or ''
                for dataset in datasets for item in dataset.items if item.get('image_path')}
    roots = [root for root in (model, te) if root is not None]
    devices = [(root, next(root.parameters()).device) for root in roots]
    modes = [(module, module.training) for root in roots for module in root.modules()]
    device, contexts = torch.device(trainer.device), []
    rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=rng_devices), park_optimizer_state(
                all_optimizers(trainer), [] if te is None else list(te.parameters())):
            model.to('cpu').eval()
            if te is not None:
                te.to(device).eval()
            with torch.no_grad():
                for path, _ in images:
                    trainer._check_stop_requested()
                    contexts.append({name:value.detach().cpu() for name,value in
                                     encode_prompt(trainer, captions[path]).items()})
            if te is not None:
                te.to('cpu')
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            model.to(device).eval()
            generator = torch.Generator(device=device).manual_seed(1729)

            def examples():
                for (_, clean), condition in zip(images, contexts):
                    clean = clean.to(device=device, dtype=trainer.training_dtype)
                    if clean.ndim == 4:
                        clean = clean.unsqueeze(2)
                    for fraction in (.05, .25, .5, .75, 1.):
                        trainer._check_stop_requested()
                        noise = torch.randn(clean.shape, device=device, dtype=clean.dtype, generator=generator)
                        yield (1-fraction)*clean+fraction*noise, clean.new_tensor([fraction]), condition

            def predict(network, state, sigma, condition):
                cond = {name:value[None].to(device) for name,value in condition.items()}
                with torch.autocast(device.type, dtype=trainer.training_dtype,
                                    enabled=trainer.training_dtype != torch.float32):
                    text_args = dict(target_input_ids=cond['t5_input_ids'],
                        target_attention_mask=cond['t5_attn_mask'], source_attention_mask=cond['source_mask'])
                    return network(x=state, timesteps=sigma, context=cond['prompt_embeds'],
                        padding_mask=state.new_zeros(state.shape[0], 1, *state.shape[-2:]),
                        **(text_args if hasattr(network, 'llm_adapter') else {}))

            receipt = fit_readout(model, examples(), predict, ridge=.01)
            print(f"{getattr(trainer, 'log_prefix', '[Anima]')} Clean readout ready: {receipt['samples']} patch rows; output R absent")
    finally:
        contexts.clear()
        for root, previous in devices:
            root.to(previous)
        for module, training in modes:
            module.training = training
