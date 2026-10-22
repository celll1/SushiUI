"""Shared image swap artifacts and bounded paired calibration."""
import json
from dataclasses import replace

import torch

from .latent_adapter import (
    SpatialAlignmentPair, NormalizedImageVAE, PairedSpatialCalibration,
    ImageCodecContract, SpatialSwapPlan, validate_declaration,
)
from .vae_registry import normalize

NAME = "vae_latent_bridge"
META_KEY = "component.vae.alignment"


def image_token_stride(vae, architecture, patch_size):
    from core.models.component_registry import _WIRING_BY_ARCH
    scale = getattr(vae, "spatial_scale_factor", _WIRING_BY_ARCH[architecture].vae_scale_factor)
    if type(scale) is not int or scale < 1 or type(patch_size) is not int or patch_size < 1:
        raise ValueError("Image token stride requires positive codec and patch scales")
    return scale * patch_size


def encode_image(module, pixels, *, generator=None):
    """Preserve legacy unclamped sampling; normalized facades own their posterior."""
    if isinstance(module, NormalizedImageVAE):
        return module.encode(pixels).latent_dist.sample(generator=generator)
    from .vae_registry import normalize
    value = module.encoder(pixels)
    if module.quant_conv is not None:
        value = module.quant_conv(value)
    mean, logvar = value.chunk(2, dim=1)
    noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
    return normalize(mean + (logvar * .5).exp() * noise, module)


def read_declaration(metadata):
    raw = (metadata or {}).get(META_KEY)
    if raw is None:
        return None
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > 65536:
        raise ValueError("Invalid spatial VAE alignment metadata")
    return dict(validate_declaration(json.loads(raw)))


def artifact_metadata(model):
    from .native_codec_io import metadata as native_metadata
    native = native_metadata(model)
    pair = getattr(model, NAME, None)
    if pair is None:
        return native
    if not pair.ready:
        raise ValueError("Cannot save an uncalibrated spatial VAE swap")
    return {META_KEY: json.dumps(pair.declaration, sort_keys=True, allow_nan=False)}


def install(model, declaration):
    if declaration is not None:
        if declaration.get('channel_io') == 'target_channels_v1':
            if type(model).__name__=='MOSSImageTransformer':
                from core.models.moss_image.target_channel_io import MossTargetChannelIO
                model.add_module(NAME,MossTargetChannelIO(declaration,model.config.dim))
            else:
                from core.models.anima.target_channel_io import AnimaTargetChannelIO
                model.add_module(NAME, AnimaTargetChannelIO(declaration, model.model_channels, model.patch_spatial))
        else:
            model.add_module(NAME, SpatialAlignmentPair(declaration))
        if declaration.get('hidden_grid') is not None and hasattr(model, 'down_blocks') and hasattr(model, 'up_blocks'):
            from core.rewiring.parent_unet import install as install_parent_unet
            install_parent_unet(model, declaration['hidden_grid'])


def validate_loaded(model):
    from core.rewiring.preservation import validate_loaded as validate_preservation
    validate_preservation(model)
    pair = getattr(model, NAME, None)
    if pair is not None and not pair.ready:
        raise ValueError("Saved spatial VAE alignment is not calibrated")


def restored_image_codec(module, resolved, declaration):
    validate_declaration(declaration)
    from .grid_transport import native_declaration
    native = native_declaration(declaration)
    if (resolved.latent_channels, resolved.scale_factor, resolved.norm, resolved.norm_pack, resolved.ndim) != (
            native["new_channels"], native["new_scale"], native["norm"],
            native["norm_pack"], native["ndim"]):
        raise ValueError("Saved image codec disagrees with its spatial alignment")
    return NormalizedImageVAE(module, declaration), replace(resolved, state_dict=None)


def initialize_image_swap(trainer, resolved, *, handler, model, old_channels,
                          source_wiring, patch_size, resize, pending_key, topology_config=None,
                          noise_policy=None, passthrough=None, noise_estimate=None, noise_output=None,
                          source_patch_size=None, input_projection=None):
    """Install calibrated codec views and bridges before optimizer construction."""
    from core.models.common.module_identity import module_fingerprint
    from core.models.common.vae_source import normalization_config
    from core.models.components.latent_io import ResizeReport
    codec = ImageCodecContract.from_resolved(resolved)
    old = trainer.vae
    target = resolved.load_module(torch_dtype=trainer.vae_dtype).requires_grad_(False).eval()
    identity = module_fingerprint(old)
    if identity == module_fingerprint(target) and normalization_config(old.config) == normalization_config(target.config):
        return ResizeReport((), old_channels, old_channels, old_channels, 0, 0)
    declaration = codec.declaration(source=resolved.source, source_identity=identity,
        target_identity=resolved.latent_hash, old_channels=old_channels, old_scale=source_wiring.vae_scale_factor,
        passthrough=passthrough)
    if noise_policy is not None:
        declaration["noise_policy"] = noise_policy
        if noise_estimate is not None:
            declaration["noise_estimate"] = noise_estimate
        if noise_output is not None:
            declaration["noise_output"] = noise_output
            declaration["version"] = 2
    from math import isqrt
    from .grid_transport import align_declaration
    source_patch = source_patch_size or isqrt(source_wiring.latent_io.pack_elems)
    declaration = align_declaration(declaration, trainer.config,
        source_patch=source_patch, target_patch=patch_size)
    from api.param_defaults import TRAINING_DEFAULTS
    channel_policy = trainer.config.get('vae_swap_channel_policy', TRAINING_DEFAULTS['vae_swap_channel_policy'])
    if channel_policy not in ('auto', 'target', 'legacy'):
        raise ValueError('Unknown VAE swap channel policy')
    if channel_policy == 'legacy':
        raise ValueError('Legacy VAE-swap channel layouts are restore-only; use target for a fresh swap')
    from .native_channel_basis import select_declaration, ProjectionSeed, bind_seed, projection_spec
    declaration=select_declaration(declaration,trainer.config,architecture=handler.name)
    seed = None
    if declaration.get('channel_io') == 'native_channel_basis_v1':
        spec=projection_spec(model,source_wiring,handler.name)
        seed=ProjectionSeed.capture(model,spec,old_channels)
    refiner_seed=None
    if seed is not None and handler.name=='sensenova' and 'fm_refiner' in model.fm_modules:
        refiner_spec=spec.replace(in_module='fm_modules.fm_refiner.stem',out_module='fm_modules.fm_refiner.out',in_repeat=2)
        refiner_seed=ProjectionSeed.capture(model,refiner_spec,old_channels)
    direct = handler.name in ('anima','moss_image')
    source_weights = None;source_global=None
    if direct:
        declaration = dict(declaration, channel_io='target_channels_v1', output_prediction='sample_v1')
        if declaration.get('noise_policy') is not None:
            declaration['output_noise_disabled'] = True
        declaration.pop('passthrough', None)
        if handler.name=='moss_image':source_global=getattr(model,'moss_partition_global_adapter',None)
        projections=(model.video_embedder,model.final_linear_video) if handler.name=='moss_image' else (model.x_embedder.proj[1],model.final_layer.linear)
        source_weights=tuple(layer.weight.detach().float().cpu().clone() for layer in projections)
    plan = SpatialSwapPlan.build(declaration, patch_size=patch_size)
    finish_topology = None
    if trainer.config.get("dit_rewiring_spec") is not None:
        if topology_config is None:
            raise ValueError("Explicit VAE-swap topology requires an architecture native-config provider")
        from core.rewiring.training import prepare_topology_io_rebase
        finish_topology = prepare_topology_io_rebase(
            trainer.config, handler.name, topology_config(), declaration=declaration)
    report = resize(plan.backbone_channels)
    if declaration.get('version') == 3:
        from .latent_io import seed_passthrough_input, _resolve
        spec = source_wiring.latent_io
        projection = input_projection() if input_projection is not None else _resolve(model, spec.in_module)[2]
        if spec is not None:
            spec = spec.replace(pack_elems=patch_size**2)
        seed_passthrough_input(projection, spec, declaration)
    if finish_topology is not None:
        finish_topology(topology_config())
    install(model, declaration)
    getattr(model, NAME).to(dtype=trainer.weight_dtype)
    if seed is not None:
        bind_seed(getattr(model,NAME),seed,trainer=trainer)
        if refiner_seed is not None:bind_seed(getattr(model,NAME),refiner_seed)
    if direct:
        import weakref
        pair = getattr(model, NAME)
        pair._pending_clean_initialization = True
        pair._source_weights, pair._model_ref = source_weights, weakref.ref(model)
        if source_global is not None:
            from core.models.moss_image.target_channel_io import allocate_global
            allocate_global(model,source_global,declaration)
            pair.__dict__['_source_global']=source_global
    setattr(trainer, pending_key, (old.to("cpu").requires_grad_(False).eval(), source_wiring))
    trainer.vae = NormalizedImageVAE(target, declaration)
    trainer.vae_identity = replace(resolved, state_dict=None)
    trainer.vae_latent_channels = declaration["new_channels"]
    trainer.wiring = handler.resolve_wiring(trainer)
    if declaration.get('hidden_grid') is not None and topology_config is not None:
        from core.rewiring.parent_grid import configure_swap
        configure_swap(model, trainer.config, handler.name, declaration, topology_config)
        trainer.wiring = handler.resolve_wiring(trainer)
    return report


def map_packed_image(pair, states, grid, *, sigma=None, output=False, patch_size=2,
                     channel_order="outer", convention="eps_minus_x0", noise=None, x_t=None):
    """The spatial bridge changes neither grid size nor packing order."""
    height, width = grid
    batch, tokens, packed = states.shape
    p = patch_size
    if height < 1 or width < 1 or tokens != height*width or packed % (p*p):
        raise ValueError("Packed image alignment requires a rectangular divisible grid")
    if channel_order not in ("outer", "inner"):
        raise ValueError("Packed image alignment requires an explicit channel order")
    if channel_order == "inner":
        states = states.reshape(batch,tokens,p,p,-1).permute(0,1,4,2,3).reshape(batch,tokens,packed)
    image = states.reshape(batch,height,width,packed//(p*p),p,p).permute(0,3,1,4,2,5)
    image = image.reshape(batch,packed//(p*p),height*p,width*p)
    def external_image(value, label):
        if value is None:
            return None
        if value.ndim != 3 or value.shape[:2] != (batch,tokens) or value.shape[-1] != pair.declaration["new_channels"]*p*p:
            raise ValueError(f"Packed alignment {label} must share the external image grid")
        if channel_order == "inner":
            value = value.reshape(batch,tokens,p,p,-1).permute(0,1,4,2,3).reshape(batch,tokens,-1)
        value = value.reshape(batch,height,width,-1,p,p).permute(0,3,1,4,2,5)
        return value.reshape(batch,pair.declaration["new_channels"],height*p,width*p)
    noise = external_image(noise, "noise")
    x_t = external_image(x_t, "x_t")
    image = (pair.flow_velocity(image, convention=convention, noise=noise, x_t=x_t, sigma=sigma) if output
             else pair.flow_state(image, sigma, noise=noise))
    states = image.reshape(batch,image.shape[1],height,p,width,p).permute(0,2,4,1,3,5)
    if channel_order == "inner":
        states = states.permute(0,1,2,4,5,3)
    return states.reshape(batch,tokens,-1)


def calibrate_images(trainer, datasets, *, model, pending_key,
                     target_observer=None, on_complete=None):
    pending = getattr(trainer, pending_key, None)
    if pending is None:
        return
    from api.param_defaults import TRAINING_DEFAULTS, VAE_SWAP_CALIBRATION_RESOLUTIONS
    from PIL import Image, ImageOps
    import numpy as np
    from core.training.optimizer_residency import encoder_refill_residency, park_optimizer_state
    from core.training.base_trainer import all_optimizers
    count = trainer.config.get("vae_swap_calibration_samples", TRAINING_DEFAULTS["vae_swap_calibration_samples"])
    side = trainer.config.get("vae_swap_calibration_resolution", TRAINING_DEFAULTS["vae_swap_calibration_resolution"])
    if type(count) is not int or not 2 <= count <= 256 or side not in VAE_SWAP_CALIBRATION_RESOLUTIONS:
        raise ValueError("Invalid VAE spatial calibration count/resolution")
    paths = list(dict.fromkeys(item["image_path"] for dataset in datasets for item in dataset.items
                               if item.get("image_path")))
    if not paths:
        raise ValueError("Spatial VAE calibration requires training images")
    paths = [paths[i] for i in torch.linspace(0, len(paths)-1, min(count, len(paths))).long().tolist()]
    old, source_spec = pending
    pair = getattr(model, NAME)
    from .latent_adapter import calibration_source_side, calibration_canvas_side
    side = calibration_canvas_side(side, pair.declaration, source_pack=source_spec.vae_norm_pack)
    source_side = calibration_source_side(side, pair.declaration)
    fit = PairedSpatialCalibration(pair, ridge=1e-2)
    if getattr(trainer,"is_lens",False):
        # Lens's mxfp4 allocations are released only by discarding the encoder.
        trainer.move_text_encoder_to_cpu()
    text_modules = [module for module in (getattr(trainer, "text_encoder", None),
                    getattr(trainer, "text_encoder_2", None)) if module is not None]
    text_devices = [next(module.parameters()).device for module in text_modules]
    text_parameters = [parameter for module in text_modules for parameter in module.parameters()]
    callback = getattr(trainer, "_vae_alignment_progress_callback", None)
    # A private stream samples target statistics without altering training RNG.
    statistic_generator = (torch.Generator(device=trainer.device).manual_seed(0)
                           if target_observer is not None else None)

    def encode(module, path, source=False):
        with Image.open(path) as image:
            image_side = source_side if source else side
            pixels = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (image_side, image_side))
            pixels = torch.from_numpy(np.array(pixels).copy()).permute(2, 0, 1).float()/127.5-1
        pixels = pixels[None].to(device=trainer.device, dtype=trainer.vae_dtype)
        if source and source_spec.latent_ndim == 5:
            pixels = pixels.unsqueeze(2)
        posterior = module.encode(pixels).latent_dist
        z = posterior.mode()
        if not source and target_observer is not None:
            target_observer(posterior.sample(generator=statistic_generator).cpu())
        if source:
            z = normalize(z, module, source_spec)
            if z.ndim == 5:
                if z.shape[2] != 1:
                    raise ValueError("Image calibration codec changed the independent frame count")
                z = z.squeeze(2)
        return z.cpu()

    with encoder_refill_residency(trainer, text=False, vae=True), park_optimizer_state(
            all_optimizers(trainer), text_parameters):
        for module in text_modules:
            module.to("cpu")
        try:
            old.to(trainer.device)
            paired = []
            with torch.no_grad():
                for i, path in enumerate(paths):
                    trainer._check_stop_requested()
                    paired.append(encode(old, path, source=True))
                    if callback:
                        callback(phase="latent_cache", step=i+1, total=2*len(paths))
            old.to("cpu")
            if torch.device(trainer.device).type == "cuda":
                torch.cuda.empty_cache()
            trainer.vae.to(trainer.device)
            prior = getattr(pair, "noise_prior", None)
            targets = []
            with torch.no_grad():
                for i, (path, legacy) in enumerate(zip(paths, paired)):
                    trainer._check_stop_requested()
                    target = encode(trainer.vae, path)
                    fit.add(legacy, target)
                    if prior is not None or getattr(pair, '_pending_clean_initialization', False):
                        targets.append(target)
                    if callback:
                        callback(phase="latent_cache", step=len(paths)+i+1, total=2*len(paths))
            fit.finish()
            if prior is not None:
                prior.capture(targets)
            if getattr(pair, '_pending_clean_initialization', False):
                pair._clean_calibration_images = list(zip(paths, targets))
            if on_complete is not None:
                on_complete()
            delattr(trainer, pending_key)
        finally:
            old.to("cpu")
            trainer.vae.to("cpu")
            for module, device in zip(text_modules, text_devices):
                module.to(device)
