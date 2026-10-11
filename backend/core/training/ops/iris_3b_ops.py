"""Iris training hooks over the native discrete pixel-flow contract."""

from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from api.param_defaults import TRAINING_DEFAULTS

from core.models.iris_3b.vendor.flow.transport import RectifiedFlow
from core.models.iris_3b.runtime import sample
from core.models.iris_3b.guidance import CONTROL_KEYS, resolve_guidance, requires_negative
from core.training.mnt import training_noise_like


def load_components(trainer, *, resuming=False):
    from core.models.iris_3b.training_contract import (validate_training_options,
        validate_training_components, resolve_training_attention_impl)
    from core.training.ops.training_method import resolve_training_method
    validate_training_components(dict(trainer.config, training_method=resolve_training_method(trainer)))
    validate_training_components({key: getattr(trainer, key, TRAINING_DEFAULTS[key])
                                  for key in ('train_text_encoder', 'train_image_encoder')})
    train_te = (getattr(trainer,"train_text_encoder",TRAINING_DEFAULTS["train_text_encoder"]) or
                trainer.config.get("train_text_encoder",TRAINING_DEFAULTS["train_text_encoder"]))
    validate_training_options(dict(trainer.config,training_method=resolve_training_method(trainer),
        blocks_to_swap=trainer.blocks_to_swap,
        train_unet=getattr(trainer,"train_unet",trainer.config.get("train_unet",TRAINING_DEFAULTS["train_unet"])),
        use_pinned_memory=getattr(trainer,"use_pinned_memory",trainer.config.get("use_pinned_memory",TRAINING_DEFAULTS["use_pinned_memory"])),
        train_text_encoder=train_te,
        train_image_encoder=(getattr(trainer, "train_image_encoder", False) or trainer.config.get("train_image_encoder", False))))
    trainer.train_text_encoder = train_te
    from core.models.iris_3b.training_quantization import preflight_fp8_resume
    preflight_fp8_resume(trainer)
    requested = getattr(trainer, "_attention_impl_requested", None)
    resolved = resolve_training_attention_impl(
        trainer.config if requested is None else dict(trainer.config, attention_impl=requested))
    trainer.attention_impl = trainer.config["attention_impl"] = resolved
    from core.models.iris_3b.training_contract import resolve_training_attention_backend
    selected=resolve_training_attention_backend(trainer.config,
        requested=getattr(trainer,"_attention_backend_requested",None),
        legacy=getattr(trainer,"_use_flash_attention_requested",False))
    trainer.attention_backend=trainer.config["attention_backend"]=selected
    trainer.use_flash_attention=trainer.config["use_flash_attention"]=selected!="native"
    trainer.noise_process,trainer.prediction_target = "flow","velocity"
    from core.models.iris_3b.loader import load_components as load
    reference_requested = (trainer.config.get('use_reference_images', TRAINING_DEFAULTS['use_reference_images']) or
                           trainer.config.get('train_vision_encoder', TRAINING_DEFAULTS['train_vision_encoder']))
    reference_options = {}
    if reference_requested:
        from core.models.iris_3b.loader import load_reference_training_components as load
        reference_options['vision_encoder_path'] = trainer.config.get(
            'vision_encoder_path', TRAINING_DEFAULTS['vision_encoder_path'])
        reference_options['max_reference_tokens'] = trainer.config.get(
            'iris_reference_max_tokens', TRAINING_DEFAULTS['iris_reference_max_tokens'])
        reference_options['preserve_checkpoint_vision'] = resuming and trainer.config.get(
            'train_vision_encoder', TRAINING_DEFAULTS['train_vision_encoder'])

    from core.models.iris_3b.attention import validate_selection
    validate_selection(trainer.attention_backend)
    from core.models.iris_3b.relora_artifacts import resume_base
    selected_path=resume_base(trainer)
    from core.models.iris_3b.partition_global import preflight_configuration
    preflight_configuration(selected_path,trainer.config,method=resolve_training_method(trainer),resuming=resuming)
    from core.models.iris_3b.checkpointing import block_limit,configure
    from core.models.iris_3b.partition_training import config_value
    partition_depth=config_value(trainer.config,"gradient_checkpointing_blocks")
    if partition_depth is not None:
        from core.models.iris_3b.loader import inspect_package
        if partition_depth>inspect_package(selected_path)[0].model.depth:
            raise ValueError("Iris partition checkpoint depth exceeds trunk depth")
    if block_limit(trainer.config) is not None:
        from core.models.iris_3b.loader import inspect_package
        block_limit(trainer.config,inspect_package(selected_path)[0].model.depth)
    if trainer.config.get('tread_enable',TRAINING_DEFAULTS['tread_enable']):
        from core.models.iris_3b.loader import inspect_package
        from core.models.iris_3b.training_contract import validate_token_routing
        validate_token_routing(dict(trainer.config,blocks_to_swap=trainer.blocks_to_swap),
                               inspect_package(selected_path)[0].model.depth)
        if not trainer.config.get('tread_drop_ratio',TRAINING_DEFAULTS['tread_drop_ratio']):
            trainer.tread_config=None
    if trainer.config.get("blockskip_enable",TRAINING_DEFAULTS["blockskip_enable"]):
        from core.models.iris_3b.blockskip import validate as validate_blockskip
        from core.models.iris_3b.loader import inspect_package
        validate_blockskip(trainer.config,inspect_package(selected_path)[0].model.depth)
    from core.models.iris_3b.training_memory import validate_configuration,stage_model
    groups = getattr(trainer, 'num_optimizer_groups',
                     trainer.config.get('num_optimizer_groups', TRAINING_DEFAULTS['num_optimizer_groups']))
    if trainer.blocks_to_swap or groups:
        from core.models.iris_3b.loader import inspect_package
        validate_configuration(trainer,inspect_package(selected_path)[0].model)
    components = load(selected_path, dtype=trainer.weight_dtype,
                      text_encoder_path=trainer.config.get("text_encoder_path") or None,
                      text_encoder_base_path=trainer.model_path, **reference_options)
    if reference_requested:
        trainer.config['iris_reference_max_tokens'] = components['reference_recipe']['max_reference_tokens']
    from core.models.iris_3b.residual_unet import configure_training_topology
    resume=getattr(trainer,'resume_from_checkpoint',None)
    options={}
    if resume and getattr(trainer,'_manages_own_resume',False) and resolve_training_method(trainer) != 'controlnet':
        from core.rewiring.artifacts import read_artifact_topology
        from core.training.lora_trainer import resolve_lora_resume_checkpoint
        checkpoint = resolve_lora_resume_checkpoint(trainer, resume)
        if checkpoint is not None:
            options['resume_spec'] = read_artifact_topology(checkpoint)
    configure_training_topology(components['transformer'],trainer.config,
        resuming=bool(resume and Path(trainer.model_path).resolve()==Path(resume).resolve()),**options)
    from core.rewiring.training import validate_loaded_hybrid_training
    validate_loaded_hybrid_training(trainer,components['transformer'])
    if trainer.config.get("blockskip_enable",TRAINING_DEFAULTS["blockskip_enable"]) and getattr(components["transformer"],"_residual_unet_spec",None):
        raise ValueError("Iris folded BlockSkip with residual/hybrid topology is pending")
    from core.models.iris_3b.training_quantization import apply_fp8_training_base
    apply_fp8_training_base(trainer,components["transformer"],components["config"])
    from core.models.iris_3b.partition_global import configure_training as configure_global
    configure_global(trainer,components["transformer"],resuming=resuming)
    trainer.iris_3b_config = components["config"]
    trainer.iris_3b_encoder = components["text_encoder"]
    trainer.iris_text_cache_identity = text_cache_identity(trainer.iris_3b_encoder.cfg)
    decoder_identity = getattr(trainer.iris_3b_encoder, "_iris_decoder_checkpoint_identity", "")
    if decoder_identity:
        trainer.iris_text_cache_identity = sha256(
            (trainer.iris_text_cache_identity + decoder_identity).encode()).hexdigest()
    trainer.transformer = stage_model(trainer,components["transformer"].train())
    trainer.transformer_original = trainer.transformer
    trainer.transformer_uncond = None
    trainer.text_encoder = trainer.iris_3b_encoder.decoder
    trainer.text_encoder_2 = trainer.tokenizer_2 = trainer.t5_tokenizer = None
    trainer.tokenizer = components["tokenizer"]
    trainer.vae = trainer.unet = None
    trainer.scheduler = trainer.noise_scheduler = None
    trainer.vae_latent_channels = 3
    trainer.layer_offload_conductor = None
    trainer.transformer.activation_checkpointing = "full" if trainer.gradient_checkpointing else "none"
    configure(trainer.transformer,dict(trainer.config,blocks_to_swap=trainer.blocks_to_swap))
    offload = trainer.transformer._iris_checkpoint_offload
    if offload is not None:
        if trainer.gradient_checkpointing:
            print(f"{trainer.log_prefix} Iris checkpoint input offload: {offload}")
        else:
            print(f"{trainer.log_prefix} Iris checkpoint input offload disabled: gradient checkpointing is off")
    setup_attention_backend(trainer)


def setup_attention_backend(trainer):
    from core.models.iris_3b.attention import install_attention
    chunk=trainer.config.get("qwen_full_kv_query_chunk_tokens",TRAINING_DEFAULTS["qwen_full_kv_query_chunk_tokens"])
    install_attention(trainer.transformer,trainer.attention_backend,query_chunk_tokens=chunk)


def text_cache_identity(cfg):
    digest = sha256(b"iris-qwen3vl-template-v1")
    digest.update(json.dumps(asdict(cfg), sort_keys=True).encode())
    root = Path(cfg.pretrained)
    files = sorted(path for path in root.rglob("*") if path.is_file() and
                   path.suffix in (".safetensors", ".json", ".model", ".txt"))
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024*1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def encode_prompts(trainer, prompts, *, requires_grad=False, reference_image_paths=None,
                   cfg_null=None, cancelled=None):
    from core.models.iris_3b.training_references import (load_rows, has_trainable_conditioner,
        route_decoder_gradients, routing_enabled, validate_routed_gradient_path)
    encoder = trainer.iris_3b_encoder
    encoder.device = next(encoder.decoder.parameters()).device
    trainable = requires_grad and has_trainable_conditioner(encoder)
    if cancelled is None and hasattr(trainer, '_check_stop_requested'):
        def cancelled():
            trainer._check_stop_requested()
            return False
    with load_rows(encoder, prompts, reference_image_paths, cfg_null, cancelled=cancelled) as (captions, rows):
        routed = trainable and rows is not None and routing_enabled(trainer)
        with route_decoder_gradients(trainer, routed):
            encode = encoder.encode_training if trainable else encoder.encode
            if rows is None:
                encoded = encode(captions)
            else:
                if next(encoder.vision.parameters()).device != encoder.device:
                    raise ValueError('Iris Vision and decoder must share conditioning residency')
                encoded = encode(captions, rows, cancelled=cancelled)
        if routed:
            validate_routed_gradient_path(trainer, encoded.embeddings)
        if cancelled is not None and cancelled():
            from core.models.iris_3b.runtime import IrisCancelled
            raise IrisCancelled('Iris conditioning cancelled')
        states = encoded.embeddings if trainable else encoded.embeddings.detach().cpu()
        masks = encoded.mask.detach().cpu()
        return [(states[index:index+1], masks[index]) for index in range(len(captions))]


def encode_prompt(trainer, prompt, *, requires_grad=False, reference_image_paths=None, cfg_null=False):
    return encode_prompts(trainer, [prompt], requires_grad=requires_grad,
                          reference_image_paths=[reference_image_paths], cfg_null=[cfg_null])[0]


def _validate_pixels(trainer, pixels):
    if pixels.ndim != 4 or pixels.shape[1] != 3:
        raise ValueError("Iris training requires RGB [B,3,H,W]")
    patch = trainer.iris_3b_config.model.patch_size
    if pixels.shape[-2] % patch or pixels.shape[-1] % patch:
        raise ValueError(f"Iris training pixels must align to patch stride {patch}")


def vae_encode(trainer, pixels, **kwargs):
    _validate_pixels(trainer, pixels)
    return pixels.to(device="cpu", dtype=trainer.training_dtype)


def _flow(trainer, pixels):
    tokens = pixels.shape[-2] * pixels.shape[-1] // trainer.iris_3b_config.model.patch_size**2
    cached = getattr(trainer, "_iris_training_flow", None)
    if cached is None or cached[0] != tokens:
        cached = (tokens, RectifiedFlow(trainer.iris_3b_config.flow, tokens=tokens))
        trainer._iris_training_flow = cached
    return cached[1]


def discrete_training_indices(trainer, images, times):
    times = times.to(device=trainer.device, dtype=torch.float32)
    if times.shape != (images.shape[0],) or not torch.isfinite(times).all() or (times < 0).any() or (times > 1).any():
        raise ValueError("Iris timestep sampler requires finite [B] values in [0,1]")
    count = trainer.iris_3b_config.flow.num_train_timesteps
    return (times * count).long().clamp(max=count-1)


def prepare_training_pair(trainer, images, times):
    flow = _flow(trainer, images)
    if times is None and getattr(trainer, "timestep_sampler", None) is not None:
        times = trainer.timestep_sampler.sample(images.shape[0], trainer.device)
    if times is None:
        indices = flow.sample_timesteps(images.shape[0], device=trainer.device)
    else:
        indices = discrete_training_indices(trainer, images, times)
    noise = training_noise_like(trainer, images)
    noisy, model_time = flow.schedule.add_noise(images, noise, indices)
    sigma = flow.schedule.sigma_at(indices).view(-1,1,1,1)
    return noisy, model_time, noise, sigma


def train_step(trainer, ctx):
    from core.models.iris_3b.full_vision_training import validate_conditioning
    validate_conditioning(trainer, ctx.text_embeddings)
    cfg = trainer.iris_3b_config
    images = ctx.latents.to(device=trainer.device, dtype=trainer.training_dtype)
    _validate_pixels(trainer, images)
    embeddings = ctx.text_embeddings.to(device=trainer.device, dtype=trainer.weight_dtype)
    mask = ctx.attention_mask.to(trainer.device)
    from core.models.iris_3b.control_training import control_context,loss_reduction
    control=control_context(trainer,ctx,images)
    reducer=loss_reduction(trainer,ctx,images)
    noisy, model_time, noise, sigma = prepare_training_pair(trainer, images, ctx.timesteps)
    from core.models.iris_3b.training_guidance import condition,teacher_prediction,objective,log_metrics
    declaration,mix,selected=condition(trainer,sigma.flatten(),ctx.cfg_drop_mask)
    null_prediction=teacher_prediction(trainer,noisy,model_time,selected,control_context=control) if declaration is not None else None
    depth = getattr(trainer.transformer, "_repa_tap_depth", None)
    capture = (int(depth)+1,) if getattr(trainer, "repa_enable", False) and ctx.repa_pixels is not None and depth is not None else ()
    precision = torch.autocast(device_type=torch.device(trainer.device).type, dtype=trainer.training_dtype) if trainer.mixed_precision else nullcontext()
    with precision:
        output = trainer.transformer(noisy.to(trainer.weight_dtype), model_time,
                                     embeddings, y_mask=mask, capture=capture,
                                     **({"control_context":control} if control is not None else {}),
                                     **({"block_skip_config":trainer.block_skip_config}
                                        if getattr(trainer,"block_skip_config",None) else {}),
                                     **({"tread_config":trainer.tread_config}
                                        if getattr(trainer,"tread_config",None) else {}),
                                     **({"blockskip_config":dict(trainer.config,blockskip_enable=True)}
                                        if getattr(trainer,"blockskip_config",None) else {}))
    prediction = output.x.float()
    target = (noise-images).float()
    loss,per_item,metrics=objective(trainer,prediction,target,null_prediction,sigma.flatten(),declaration,mix,selected,loss_reducer=reducer)
    if declaration is None and reducer is None:loss=F.mse_loss(prediction,target)
    if declaration is not None:log_metrics(trainer,metrics,selected)
    trainer.stash_cfg_null_per_sample_loss(prediction, target)
    trainer._last_loss_per_sample=per_item.detach()
    pred_loss = loss.detach()
    pred_x0 = noisy.float()-sigma*prediction
    if reducer is not None:reducer.monitor(trainer,prediction,target,pred_x0,images,sigma)
    recon_items=(pred_x0-images.float()).square().flatten(1).mean(1)
    recon = F.mse_loss(pred_x0,images.float())
    weight = float(getattr(trainer, "reconstruction_loss_weight", 0.) or 0.)
    loss = (1-weight)*loss + weight*recon if weight else loss
    if getattr(trainer,"_collect_concept_sample_loss",False):
        trainer._pending_concept_sample_loss=((1-weight)*per_item+weight*recon_items).detach()
    for regularizer in (getattr(trainer, "snr_regularization_loss", None),
                        getattr(trainer, "energy_regularization_loss", None)):
        if regularizer is not None:
            loss = loss + regularizer(pred_x0, images.float(), sigma.flatten())
    from core.training.ops.crop_decode_loss import compute_crop_decode_loss
    aux,_ = compute_crop_decode_loss(trainer,prediction,noisy,sigma.flatten(),images,
        "flow","velocity",None,predicted_latent=pred_x0,main_loss=loss,pixel_space=True)
    if aux is not None:loss = loss + aux
    if capture:
        from core.training.repa import apply_repa_loss
        trainer._ensure_repa_on_device()
        tap = output.features[capture[0]]
        patch = cfg.model.patch_size
        loss = apply_repa_loss(trainer, loss, tap, ctx.repa_pixels,
                              images.shape[-2]//patch, images.shape[-1]//patch)
    if getattr(trainer, "convergence_diagnostics_enable", False):
        trainer.capture_predicted_latent(pred_x0.detach())
    if ctx.debug_save_path is not None:
        destination = Path(ctx.debug_save_path)
        destination.mkdir(parents=True, exist_ok=True)
        torch.save({"model_type":"iris_3b", "vae_type":"none", "is_latent":False,
                    "latents":images[:1].detach().cpu(), "noisy_latents":noisy[:1].detach().cpu(),
                    "predicted_latent":pred_x0[:1].detach().cpu(), "predicted_velocity":prediction[:1].detach().cpu(),
                    "timestep":float(sigma[0].detach().cpu()), "loss":float(pred_loss),
                    "recon_loss":float(recon.detach())}, destination/"debug_latents.pt")
    return loss, pred_loss, recon.detach()


def _sample_model_to(trainer, model, device):
    from core.training.mutable_model_residency import move_with_mutable_conductors
    conductors=getattr(trainer,"_layer_offload_conductors",lambda:())()
    if not move_with_mutable_conductors(model,device,conductors):model.to(device)


def generate_sample(trainer, ctx):
    from core.models.iris_3b.sampling_schedule import validate_schedule
    validate_schedule(ctx.schedule_type)
    from core.models.iris_3b.nag import NAG_KEYS, resolve_nag
    guidance = resolve_guidance({key: getattr(ctx, key) for key in CONTROL_KEYS})
    guidance.update(resolve_nag({key:getattr(ctx,key) for key in NAG_KEYS}))
    encoder, model = trainer.iris_3b_encoder, trainer.transformer
    encoder_device = next(encoder.decoder.parameters()).device
    was_training = model.training
    encoder_training = encoder.decoder.training
    reference_model = getattr(encoder, 'reference_model', None)
    reference_training = reference_model.training if reference_model is not None else None
    vision_training = encoder.vision.training if reference_model is not None else None
    model_device = next(model.parameters()).device
    try:
        if reference_model is not None:
            reference_model.eval()
        encoder.decoder.eval()
        def cancelled():
            trainer._check_stop_requested()
            return False
        from core.models.iris_3b.conditioning import encode_conditioning
        positive, negative, nag_negative = encode_conditioning(encoder, encoder.cfg,
            dict(prompt=ctx.prompt, negative_prompt=ctx.negative_prompt, cfg_scale=ctx.guidance_scale),
            guidance, "cpu" if getattr(trainer, "_text_encoding_mode", None) == "cpu_prefetch" else trainer.device,
            cache_enabled=False, reference_image_paths=ctx.reference_image_paths, cancelled=cancelled)
        _sample_model_to(trainer,model,trainer.device)
        model.eval()
        def progress(completed, total, clean):
            if ctx.step_progress_callback is not None:
                ctx.step_progress_callback(completed, total)
        from core.models.iris_3b.control_sampling import sample_control
        with sample_control(trainer,ctx) as control_options:
            output = sample(model, trainer.iris_3b_config, positive, negative,
                width=ctx.width, height=ctx.height, steps=ctx.num_inference_steps,
                cfg_scale=ctx.guidance_scale, seed=ctx.seed, sampler=ctx.sampler,
                device=trainer.device, step_callback=progress,
                cancelled=cancelled, guidance=guidance, nag_negative=nag_negative,
                attention_type=trainer.attention_backend, schedule_type=ctx.schedule_type,**control_options)
        from core.pipeline_backends.iris_3b import pixels_to_image
        image = pixels_to_image(output)
        if ctx.reference_image_paths:
            image._iris_reference_recipe_sha256 = encoder.conditioning_recipe_sha256()
        return image
    finally:
        encoder.to(encoder_device)
        if reference_model is not None:
            reference_model.train(reference_training)
            encoder.vision.train(vision_training)
        encoder.decoder.train(encoder_training)
        _sample_model_to(trainer,model,model_device)
        model.train(was_training)
