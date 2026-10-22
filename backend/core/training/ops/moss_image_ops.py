"""MOSS native flow loss and encoding seams for the shared trainer."""
from contextlib import nullcontext
from api.param_defaults import TRAINING_DEFAULTS
import torch
from core.training.mnt import training_noise_like
from core.models.moss_image.reference_buffer import serialized
from core.models.moss_image.conditioning import encode_prompts,encode_images,decode_latents


@serialized
def encode_prompt(trainer,prompt,*,requires_grad=False):
    device=next(trainer.text_encoder.parameters()).device
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    embeds,mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,[prompt],device=device,
        max_sequence_length=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']),requires_grad=requires_grad)
    return (embeds,mask[0]) if requires_grad else (embeds.detach().cpu(),mask[0].detach().cpu())


def vae_encode(trainer,image_tensor,**_kwargs):
    if image_tensor.ndim==3:image_tensor=image_tensor.unsqueeze(0)
    return encode_images(trainer.vae,image_tensor,sample=True)


def vae_decode(trainer,latents,**_kwargs):
    return decode_latents(trainer.vae,latents)


def train_step(trainer,ctx):
    clean=ctx.latents.to(device=trainer.device,dtype=torch.float32)
    from core.models.moss_image.vae_alignment import latent_geometry
    if clean.ndim!=4 or clean.shape[1]!=latent_geometry(trainer.transformer)[0]:
        raise ValueError('MOSS training requires packed BCHW latents matching the model')
    if not torch.isfinite(clean).all():raise ValueError('MOSS clean latents must be finite')
    sigma=ctx.timesteps
    if sigma is None:
        sampler=getattr(trainer,'timestep_sampler',None)
        sigma=sampler.sample(clean.shape[0],trainer.device) if sampler is not None else torch.rand(clean.shape[0],device=trainer.device)
    sigma=sigma.to(device=trainer.device,dtype=torch.float32)
    if sigma.shape!=(clean.shape[0],) or not torch.isfinite(sigma).all() or torch.any((sigma<0)|(sigma>1)):
        raise ValueError('MOSS timesteps must be finite [B] noise fractions in [0,1]')
    weight=float(trainer.reconstruction_loss_weight)
    if not 0<=weight<=1:raise ValueError('MOSS reconstruction loss weight must be in [0,1]')
    noise=training_noise_like(trainer,clean)
    if not torch.isfinite(noise).all():raise ValueError('MOSS training noise must be finite')
    fraction=sigma[:,None,None,None]
    noisy=(1-fraction)*clean+fraction*noise
    from core.models.components.target_channel_io import predicts_clean
    clean_head=predicts_clean(trainer.transformer)
    target=clean if clean_head else noise-clean
    embeds=ctx.text_embeddings.to(device=trainer.device,dtype=trainer.training_dtype)
    mask=ctx.attention_mask.to(device=trainer.device) if ctx.attention_mask is not None else None
    control=getattr(trainer,'controlnet',None)
    images=None
    if control is not None:
        if not ctx.use_condition_images or ctx.condition_images is None:
            raise ValueError('MOSS Control training requires aligned paired condition images')
        images=ctx.condition_images.to(device=trainer.device,dtype=torch.float32)
        control.to(trainer.device)
    trainer._moss_partition_last_receipt=None
    def forward(noisy,time,embeds,mask,indices=None):
        extra={} if control is None else dict(control=control,control_images=images if indices is None else images[indices])
        if clean_head:extra['return_clean_prediction']=True
        from core.models.moss_image.partition import region_count,execute
        if region_count(trainer,noisy)>1:
            return execute(trainer,noisy,time,embeds,mask,control=control,images=None if images is None else images if indices is None else images[indices])
        return trainer.transformer(noisy,time,embeds,mask,**extra).sample.float()
    precision=torch.autocast(device_type=torch.device(trainer.device).type,dtype=trainer.training_dtype) if trainer.mixed_precision else nullcontext()
    from core.training import guidance_loss as guidance
    plan=guidance.plan(trainer,sigma,ctx.cfg_drop_mask)
    null_prediction=None
    if plan is not None:
        def forward_null(indices):
            from core.models.moss_image.vision_training import active as vision_active
            if getattr(trainer,'train_text_encoder',TRAINING_DEFAULTS['train_text_encoder']) or vision_active(trainer):
                from core.models.moss_image.text_adapters import null_rows
                null,null_mask=null_rows(trainer,len(indices),trainer.device,trainer.training_dtype)
            else:null,null_mask=guidance.null_rows(trainer,len(indices),trainer.device,trainer.training_dtype)
            with precision:
                return forward(noisy[indices],sigma[indices]*1000,null,null_mask,indices)
        null_prediction=guidance.null_prediction(plan,noisy,forward_null)
    # Native inference passes scheduler time (1000*sigma), not the unit noise fraction.
    from core.models.moss_image.repa import capture as capture_repa
    repa_active=bool(getattr(trainer,'repa_enable',False) and ctx.repa_pixels is not None)
    from core.models.moss_image.training_depth import training_forward
    with training_forward(trainer), capture_repa(trainer.transformer,clean.shape[0],repa_active) as repa_capture, precision:
        prediction=forward(noisy,sigma*1000,embeds,mask)
    if repa_active:
        from core.training.repa import take_repa_tap
        repa_tap=take_repa_tap(trainer)
    if not torch.isfinite(prediction).all():raise ValueError('MOSS training prediction is nonfinite')
    spatial_loss=None
    if getattr(trainer,'_is_outpaint_mode',False):
        if ctx.loss_weight_map is None:raise ValueError('MOSS outpaint requires its aligned raw-codec loss maps')
        from core.models.moss_image.control_outpaint import reduce_error
        loss_maps=ctx.loss_weight_map.to(device=trainer.device,dtype=torch.float32)
        spatial_loss=lambda value,truth:reduce_error(trainer,value,truth,loss_maps)
    per_item=(prediction-target).square().flatten(1).mean(1) if spatial_loss is None else spatial_loss(prediction,target)
    if plan is not None:
        guided=guidance.loss(trainer,plan,prediction,target,null_prediction,sigma,reduction='none',sample_mse=spatial_loss)
        if guided is not None:per_item=guided
    prediction_loss=per_item.mean()
    from core.training.ops.crop_decode_loss import crop_decode_loss_active,crop_decode_or_x0_capture_needed
    crop_active=crop_decode_loss_active(trainer)
    snr_regularization_loss=getattr(trainer,'snr_regularization_loss',None)
    energy_regularization_loss=getattr(trainer,'energy_regularization_loss',None)
    with torch.set_grad_enabled(weight>0 or crop_active or snr_regularization_loss is not None or energy_regularization_loss is not None):
        from core.training.ops.x0_recovery import predict_x0
        from core.training.arch.moss_image import MossImageArchHandler
        recovered=prediction if clean_head else predict_x0('flow','velocity',noisy,prediction,sigma,
            velocity_sign=MossImageArchHandler.velocity_sign)
        per_item_recon=((recovered-clean).square().flatten(1).mean(1) if spatial_loss is None
                        else spatial_loss(recovered,clean))
        reconstruction=per_item_recon.mean()
    if spatial_loss is not None:
        from core.models.moss_image.control_outpaint import metrics
        metrics(trainer,prediction,target,recovered,clean,sigma,loss_maps)
    loss=(1-weight)*prediction_loss+weight*reconstruction
    if snr_regularization_loss is not None or energy_regularization_loss is not None:
        from core.models.components.vae_registry import _unpack_2x2
        # SNR channel variance must use the physical grid, not packed phase channels.
        estimate=_unpack_2x2(recovered).contiguous();truth=_unpack_2x2(clean).contiguous()
        for name,module in (('snr',snr_regularization_loss),('energy',energy_regularization_loss)):
            if module is None:continue
            penalty=module(estimate,truth,sigma)
            if not torch.isfinite(penalty):raise ValueError(f'MOSS {name} regularization is nonfinite')
            loss=loss+penalty
            if hasattr(trainer,'log_extra_metric'):trainer.log_extra_metric(name+'_regularization_loss',penalty.detach())
    if crop_decode_or_x0_capture_needed(trainer):
        from core.models.components.vae_registry import _unpack_2x2
        from core.training.ops.crop_decode_loss import compute_crop_decode_loss
        # Native packing is undone before shared normalization and crop geometry.
        with torch.autocast(device_type=torch.device(trainer.device).type,enabled=False):
            auxiliary,_=compute_crop_decode_loss(trainer,_unpack_2x2(prediction),_unpack_2x2(noisy),sigma,
                _unpack_2x2(clean),'flow','sample' if clean_head else 'velocity',trainer.noise_scheduler,
                velocity_sign=MossImageArchHandler.velocity_sign,predicted_latent=_unpack_2x2(recovered),
                main_loss=loss,gradient_reference=prediction)
        if auxiliary is not None:loss=loss+auxiliary
    if repa_active:
        from core.training.repa import apply_repa_loss
        trainer._ensure_repa_on_device()
        loss=apply_repa_loss(trainer,loss,repa_tap,ctx.repa_pixels,*repa_capture.grid)
    from core.models.moss_image.training_debug import capture
    capture(trainer,ctx,clean=clean,noisy=noisy,prediction=prediction,target=target,recovered=recovered,sigma=sigma,
        per_item=(1-weight)*per_item+weight*per_item_recon,reconstruction=per_item_recon,loss=loss,
        null_prediction=null_prediction,plan=plan)
    if getattr(trainer,'_collect_concept_sample_loss',False):
        trainer._pending_concept_sample_loss=((1-weight)*per_item+weight*per_item_recon).detach()
    trainer._last_loss_per_sample=per_item.detach()
    return loss,prediction_loss.detach(),reconstruction.detach()


def load_components(trainer):
    from core.models.moss_image.training_options import preflight_trainer
    preflight_trainer(trainer)
    from core.models.moss_image.regularization import configure as configure_regularization
    configure_regularization(trainer,trainer.config)
    from core.models.moss_image.loader import load_components as native_load
    from core.models.components.wiring import MOSS_IMAGE_WIRING
    from core.models.moss_image.residual_unet import configure_training_topology
    components=native_load(trainer.model_path,torch_dtype=trainer.weight_dtype)
    from core.models.moss_image.training_options import checkpoint_block_count
    model=components['transformer']
    trainer._moss_native_base=getattr(model,'_residual_unet_spec',None) is None
    model._training_gradient_checkpointing_blocks=checkpoint_block_count(trainer.config,len(model.layers))
    trainer.moss_full_dequantized_from_int8=bool(getattr(components['transformer'],'_moss_full_dequantized_from_int8',False))
    from core.training.vae_swap import resolve_vae_swap_source
    refiner_request=trainer.config.get('latent_refiner',TRAINING_DEFAULTS['latent_refiner'])
    refiner_active=refiner_request=='attach' or (getattr(model,'latent_detail_refiner',None) is not None
        and refiner_request not in ('off','detach'))
    from core.models.moss_image.fp8_ownership import refiner_only
    parent_requested=(trainer.config.get('dit_rewiring_spec') or {}).get('parent_grid')
    transitioning=trainer.config.get('dit_structure_transition',TRAINING_DEFAULTS['dit_structure_transition'])
    if parent_requested and refiner_only(trainer.config) and not transitioning:
        resolved=configure_training_topology(model,trainer.config,install=False)
        parent_requested=resolved!=getattr(model,'_residual_unet_spec',None)
    needs_floating=(resolve_vae_swap_source(trainer.config)
        or transitioning or parent_requested
        or refiner_active and not refiner_only(trainer.config))
    if getattr(trainer,'trains_base_weights',False) and needs_floating and trainer.config.get('full_finetune_dequantize_int8_base'):
        from core.models.common.convrot_int8_linear import materialize_convrot_linears
        trainer.moss_full_dequantized_from_int8=bool(materialize_convrot_linears(components['transformer'],trainer.weight_dtype)) or trainer.moss_full_dequantized_from_int8
    for name in ('transformer','text_encoder','tokenizer','vae','scheduler'):setattr(trainer,name,components[name])
    from core.models.moss_image.checkpointing import configure as configure_checkpointing
    configure_checkpointing(trainer)
    trainer.transformer_original=trainer.transformer
    trainer.transformer_uncond=None
    trainer.unet=None
    trainer.text_encoder_2=None
    trainer.tokenizer_2=None
    trainer.t5_tokenizer=None
    trainer.noise_scheduler=trainer.scheduler
    trainer.moss_image_component_paths=components['component_paths']
    trainer.moss_image_provenance=components['provenance']
    trainer.moss_full_text_record=components.get('full_text_record')
    trainer._moss_external_source=components.get('external_vision_source')
    trainer._moss_external_expected=components.get('external_vision_record')
    trainer._moss_reference_inherited_recipe=components.get('reference_training_recipe')
    from core.models.moss_image.external_training import bootstrap
    bootstrap(trainer)
    from core.models.moss_image.vision_training import active as vision_active
    if not trainer.train_text_encoder and not vision_active(trainer):
        from core.models.moss_image.full_text import bind_frozen_conditioner
        bind_frozen_conditioner(trainer)
    trainer.vae_dtype=torch.float32
    trainer.vae_latent_channels=trainer.vae.config.latent_channels
    trainer.wiring=MOSS_IMAGE_WIRING.replace(te_out_dim=trainer.transformer.config.text_dim,
        latent_channels=trainer.vae_latent_channels)
    from core.training.vae_swap import apply_latent_space
    apply_latent_space(trainer,components.get('declared_vae'))
    if getattr(trainer,'vae_identity',None) is None and components.get('codec_identity') is not None:
        trainer.vae_identity=components['codec_identity']
        trainer.base_vae_identity=components['codec_identity']
    if components.get('declared_vae') is not None:
        from core.models.moss_image.vae_alignment import restore_run_topology_config
        restore_run_topology_config(trainer)
    configure_training_topology(trainer.transformer,trainer.config,
        resuming=bool(getattr(trainer,'resume_from_checkpoint',None)) and not getattr(trainer,'_manages_own_resume',False),
        pending_adapter_resume=bool(getattr(trainer,'_manages_own_resume',False)))
    from core.training.arch.moss_image import MossImageArchHandler
    trainer.wiring=MossImageArchHandler(None).resolve_wiring(trainer)
    from core.models.moss_image.local_refiner import configure_training as configure_refiner
    configure_refiner(trainer)
    from core.models.moss_image.partition_global import configure_training as configure_global
    configure_global(trainer)
    for name in ('transformer','text_encoder','vae'):getattr(trainer,name).requires_grad_(False).eval()
    from core.models.moss_image.fp8_base import configure_training as configure_fp8
    configure_fp8(trainer)
    trainer.layer_offload_conductor=None
    setup_attention_backend(trainer)
    from core.models.moss_image.vision_adapters import configure as configure_visual_adapters
    configure_visual_adapters(trainer)


def setup_attention_backend(trainer):
    from core.models.moss_image.attention import install_attention
    install_attention(trainer.transformer,trainer.attention_backend,training=True,
        query_chunk_tokens=trainer.config.get('qwen_full_kv_query_chunk_tokens'))


def setup_block_swap(trainer):
    from core.models.moss_image.block_offload import setup_training_block_swap
    setup_training_block_swap(trainer)


def generate_sample(trainer,ctx,*,step_progress_callback=None):
    from dataclasses import replace
    from core.models.moss_image.training_sampling import generate_sample as native_sample
    return native_sample(trainer,replace(ctx,step_progress_callback=step_progress_callback))
