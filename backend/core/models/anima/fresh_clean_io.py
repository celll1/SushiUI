"""Offline clean-head initialization; no source predictor survives calibration."""
from contextlib import contextmanager

import torch


@contextmanager
def flat_calibration(model):
    """Fit native patch rows before enabling parent phases or pooled intervals."""
    spec = getattr(model, '_residual_unet_spec', None)
    lift = getattr(model, 'token_lift_io', None)
    parent = getattr(model, 'parent_token_io', None)
    pair = model.vae_latent_bridge
    if not getattr(pair, '_pending_clean_initialization', False):
        raise ValueError('Clean calibration is only valid for an uninitialized fresh swap')
    try:
        model._residual_unet_spec = None
        if lift is not None:
            model.token_lift_io = None
        if parent is not None:
            model.parent_token_io = None
        pair._calibrating_velocity = True
        yield
    finally:
        model._residual_unet_spec = spec
        if lift is not None:
            model.token_lift_io = lift
        if parent is not None:
            model.parent_token_io = parent
        pair.__dict__.pop('_calibrating_velocity', None)


@torch.no_grad()
def fit_readout(model, examples, predict, *, ridge):
    from core.models.components.native_io_calibration import CleanReadoutCalibration, NativeImageReadout
    layout = NativeImageReadout.from_alignment(model.vae_latent_bridge.declaration,
        patch=model.patch_spatial, channel_order='inner')
    fit = CleanReadoutCalibration(layout)
    features = {}
    hook = model.final_layer.linear.register_forward_pre_hook(
        lambda module, args: features.update(hidden=args[0].detach()))
    try:
        with flat_calibration(model):
            for state, sigma, condition in examples:
                velocity = predict(model, state, sigma, condition)
                fit.add(features.pop('hidden'), state, velocity, sigma, kind='eps_minus_x0')
        coefficient = fit.finish(ridge)
    finally:
        hook.remove()
    pair = model.vae_latent_bridge
    if not torch.isfinite(coefficient).all():
        raise ValueError('Fresh clean-head initialization produced nonfinite coefficients')
    d = model.model_channels
    model.final_layer.linear.weight.copy_(coefficient[:, :d].to(model.final_layer.linear.weight))
    pair.output_time.copy_(coefficient[:, d:].to(pair.output_time))
    pair.output_halo.zero_()
    pair.output_bias.zero_()
    pair.__dict__.pop('_clean_source_residual', None)
    pair.__dict__.pop('_clean_calibration_images', None)
    pair.__dict__.pop('_pending_clean_initialization', None)
    return dict(samples=fit.fit.samples, ridge=ridge, prediction='sample_v1', output_R=False)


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
