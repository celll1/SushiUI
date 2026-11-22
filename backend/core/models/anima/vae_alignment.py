"""Anima image boundaries; padding-mask channels stay outside the codec bridge."""
def latent_geometry(model):
    pair=getattr(model,"vae_latent_bridge",None)
    if pair is not None:
        return pair.declaration["new_scale"],pair.declaration["new_channels"]
    from core.models.components.native_codec_io import declaration
    native = declaration(model)
    if native is not None:
        return native['scale'], native['channels']
    return 8,int(model.in_channels)


def generation_token_stride(model):
    return latent_geometry(model)[0]*model.patch_spatial


def generation_canvas_stride(model):
    """Pixel multiple whose token grid also divides every pooled U-Net region."""
    from math import lcm
    from core.models.components.latent_adapter import model_grid_alignment
    return generation_token_stride(model)*lcm(*model_grid_alignment(model, model.patch_spatial))


def initialize_swap(trainer,resolved,*,handler):
    from core.models.components.latent_io import resize_latent_io
    from core.models.components.wiring import ANIMA_LATENT_IO
    from core.models.components.spatial_swap import initialize_image_swap
    from core.training.adapters.base_adapter import reject_quantized_base
    from core.rewiring.spec import rebase_spec
    from .residual_unet import native_config,restore_topology
    model=trainer.transformer
    from core.models.components.target_channel_io import predicts_clean
    if predicts_clean(model):
        raise ValueError('Changing the VAE of a clean-prediction checkpoint requires explicit clean-head recalibration')
    if model.patch_temporal!=1 or model.patch_spatial!=2 or not model.concat_padding_mask:
        raise ValueError("Anima VAE swap requires native image patches and padding-mask input")
    reject_quantized_base(model,model_label="Anima VAE swap")
    def resize(channels):
        topology=getattr(model,"_residual_unet_spec",None)
        report=resize_latent_io(model,ANIMA_LATENT_IO,channels)
        if topology is not None:
            restore_topology(model,rebase_spec(topology,native_config(model)))
        return report
    from core.models.components.gaussian_alignment import POLICY
    source_wiring=handler.resolve_wiring(trainer)
    noise_policy=(POLICY if resolved.scale_factor>source_wiring.vae_scale_factor
                  and resolved.latent_channels>=model.in_channels else None)
    passthrough="full" if resolved.latent_channels>model.in_channels else None
    from core.models.components.latent_adapter import NOISE_ESTIMATE, NOISE_OUTPUT_ESTIMATE
    noise_estimate=NOISE_ESTIMATE if noise_policy is not None else None
    noise_output=NOISE_OUTPUT_ESTIMATE if noise_policy is not None else None
    from .residual_unet import default_topology
    preset_requested = (getattr(model, '_residual_unet_spec', None) is None
        and trainer.config.get('dit_rewiring_mode') == 'configure'
        and trainer.config.get('dit_rewiring_spec') == default_topology(native_config(model)))
    report = initialize_image_swap(trainer,resolved,handler=handler,model=model,
        old_channels=model.in_channels,source_wiring=source_wiring,
        patch_size=2,resize=resize,pending_key="_anima_vae_calibration_source",
        topology_config=lambda:native_config(model),noise_policy=noise_policy,
        passthrough=passthrough,noise_estimate=noise_estimate,noise_output=noise_output)
    if preset_requested and getattr(model, 'vae_latent_bridge', None) is not None:
        trainer.config['dit_rewiring_spec'] = default_topology(native_config(model),
            alignment=model.vae_latent_bridge.declaration)
    return report


def split_passthrough_io(model):
    """Give full-passthrough latent IO its own Parameters; checkpoints keep merged weights."""
    pair=getattr(model,"vae_latent_bridge",None)
    if pair is None or pair.declaration.get("passthrough")!="full":
        return False
    from core.models.components.split_linear import SplitLinear
    old,width=pair.declaration["old_channels"],model.in_channels
    phases=model.patch_spatial**2*model.patch_temporal
    if not isinstance(model.x_embedder.proj[1],SplitLinear):
        # Input columns are (c r m n); output rows are (p1 p2 t C).
        model.x_embedder.proj[1]=SplitLinear(model.x_embedder.proj[1],
            [c*phases+k for c in range(old,width) for k in range(phases)],axis=1)
    if not isinstance(model.final_layer.linear,SplitLinear):
        model.final_layer.linear=SplitLinear(model.final_layer.linear,
            [k*width+c for k in range(phases) for c in range(old,width)],axis=0)
    if (getattr(model, '_residual_unet_spec', None) or {}).get('parent_grid'):
        from core.rewiring.parent_grid import install
        install(model, model._residual_unet_spec, 'anima')
    return True


def calibrate(trainer,datasets):
    import torch
    from core.models.components.spatial_swap import calibrate_images
    pending=hasattr(trainer,'_anima_vae_calibration_source')
    fresh_clean = getattr(getattr(trainer.transformer, 'vae_latent_bridge', None), '_pending_clean_initialization', False)
    if (pending or fresh_clean) and getattr(trainer,'use_ema',False) and getattr(trainer,'_ema_step_counter',0)!=0:
        raise ValueError('Fresh Anima codec calibration requires an unstarted EMA initializer')
    @torch.no_grad()
    def complete():
        if not getattr(trainer,'use_ema',False):return
        model=trainer.transformer
        pair=model.vae_latent_bridge
        changed={id(p) for p in pair.parameters()}
        changed.update((id(model.x_embedder.proj[1].weight),id(model.final_layer.linear.weight)))
        for name,param in trainer._ema_param_order:
            if id(param) in changed:
                shadow=trainer.ema_shadow[name]
                shadow.copy_(param.detach().to(shadow))
    calibrate_images(trainer,datasets,model=trainer.transformer,pending_key="_anima_vae_calibration_source")
    if pending or fresh_clean:
        from .fresh_clean_io import calibrate_clean_readout
        calibrate_clean_readout(trainer, datasets)
        complete()


def noise_kwargs(model, noise):
    from core.models.components.latent_adapter import NOISE_OUTPUT_ESTIMATE
    pair=getattr(model,"vae_latent_bridge",None)
    if (getattr(pair,"noise_alignment",None) is None or
            getattr(pair,"declaration",{}).get("noise_output")==NOISE_OUTPUT_ESTIMATE):
        return {}
    if noise is None or noise.ndim not in (4,5):
        raise ValueError("Aligned Anima requires its actual image exposure noise")
    return {"alignment_noise":noise.unsqueeze(2) if noise.ndim==4 else noise}


def partition_noise_estimate(model, full, box, sigma):
    """A tile's noise estimate, cropped from the full canvas so it matches unpartitioned training."""
    pair=getattr(model,"vae_latent_bridge",None)
    if ((getattr(pair,"noise_alignment",None) is None and
            getattr(pair, 'declaration', {}).get('channel_io') is None) or
            pair.declaration.get("noise_estimate") is None or box is None):
        return None
    if full is None:
        raise ValueError("Estimated Anima partition noise requires the full noisy canvas")
    if sigma.ndim==2 and sigma.shape[1]==1:
        sigma=sigma[:,0]
    estimate=pair.noise_prior.estimate(full,sigma)
    return estimate[...,2*box.top:2*box.bottom,2*box.left:2*box.right]


def map_image(model, value, *, sigma=None, output=False, noise=None, x_t=None, estimate=None):
    pair=getattr(model,"vae_latent_bridge",None)
    if pair is None:
        from core.models.components.native_codec_io import declaration
        native = declaration(model)
        if native is not None and (value.ndim != 5 or value.shape[1:3] != (native['channels'], 1)):
            raise ValueError('Native codec IO requires its declared [B,C,1,H,W] diffusion state')
        return value
    if pair.declaration.get('channel_io') == 'target_channels_v1':
        if value.ndim != 5 or value.shape[1:3] != (pair.channels, 1):
            raise ValueError('Target-channel projection requires the declared native image latent')
        return value
    if value.ndim!=5 or value.shape[2]!=1:
        raise ValueError("Anima spatial VAE swap requires a single image frame")
    image=value.squeeze(2)
    if sigma is not None and sigma.ndim==2 and sigma.shape[1]==1:
        sigma=sigma[:,0]
    if noise is not None:
        if noise.ndim!=5 or noise.shape[2]!=1:
            raise ValueError("Aligned Anima noise requires a single image frame")
        noise=noise.squeeze(2)
    if estimate is not None:
        estimate=estimate.squeeze(2)
    if output:
        if x_t is not None:
            if x_t.ndim!=5 or x_t.shape[2]!=1:
                raise ValueError("Aligned Anima output requires the current single-frame external x_t")
            x_t=x_t.squeeze(2)
        image=pair.flow_velocity(image,convention="eps_minus_x0",noise=noise,x_t=x_t,sigma=sigma,
                                 estimate=estimate)
    else:
        image=pair.flow_state(image,sigma,noise=noise,estimate=estimate)
    return image.unsqueeze(2)
