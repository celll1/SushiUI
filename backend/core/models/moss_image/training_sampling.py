"""Native trainer previews with isolated RNG and reversible component residency."""
from contextlib import nullcontext
import numpy as np
from PIL import Image
import torch
from api.param_defaults import MOSS_IMAGE_OPTIONS
from .conditioning import encode_prompts, decode_latents
from .reference_buffer import serialized
from .block_offload import move_component
from .runtime import sample_latents
from .vendor.pipeline_moss_image import MOSSImageScheduler


def preview_ancestral_seed(seed,sampler):
    from .sampling import STOCHASTIC
    if sampler not in STOCHASTIC:return seed
    from core.training.sample_occurrence import stable_seed
    value=stable_seed('moss-preview-ancestral-v1',seed)%(2**31)
    return value if value!=seed else (value+1)%(2**31)


@serialized
@torch.no_grad()
def generate_sample(trainer, ctx):
    from .residual_unet import spatial_alignment
    control=getattr(trainer,'controlnet',None)
    from .reference_training import active,load_images,_processor
    if ctx.reference_image_path and not active(trainer):
        raise ValueError('MOSS reference previews require use_reference_images=true')
    if ctx.condition_image_path and control is None:
        raise ValueError('MOSS condition previews require a Control module')
    reference_extra={};reference_receipt=None;external_images=None;external=False
    if ctx.reference_image_path:
        images,rows=load_images([ctx.reference_image_path])
        processor,receipt=_processor(trainer)
        from .external_vision import FORMAT as EXTERNAL_PROCESSOR
        external=receipt['format']==EXTERNAL_PROCESSOR
        if external:
            external_images=images
            from .external_training import active as mutable_external,live_receipt
            if mutable_external(trainer):receipt=live_receipt(trainer)
        else:reference_extra=dict(reference_images=[images],processor=processor)
        reference_receipt=dict(format=EXTERNAL_PROCESSOR if external else 'qwen-native-images-v1',branches=['positive'],encoded=True,images=rows,processor=receipt)
    from .sampling import validate_sampling,training_schedule
    schedule=training_schedule(ctx.schedule_type)
    validate_sampling(ctx.sampler,schedule)
    from .guidance import normalize_guidance,needs_negative
    guidance=normalize_guidance({'sample_'+key:getattr(ctx,key) for key in (
        'cfg_schedule_type','cfg_schedule_min','cfg_schedule_max','cfg_schedule_power',
        'cfg_rescale_snr_alpha','dynamic_threshold_percentile','dynamic_threshold_mimic_scale')},training=True)
    from .nag import normalize_nag,enabled as nag_enabled,KEYS as NAG_KEYS
    nag=normalize_nag({'sample_'+key:getattr(ctx,key) for key in NAG_KEYS},training=True)
    modules=(trainer.transformer,trainer.text_encoder,trainer.vae)+(() if control is None else (control,))
    devices=[next(module.parameters()).device for module in modules]
    modes=[(child,child.training) for module in modules for child in module.modules()]
    device=torch.device(trainer.device)
    rng_devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    from .vae_alignment import latent_geometry
    _,stride=latent_geometry(trainer.transformer)
    ah,aw=spatial_alignment(trainer.transformer)
    width=((ctx.width+stride*aw-1)//(stride*aw))*stride*aw
    height=((ctx.height+stride*ah-1)//(stride*ah))*stride*ah
    def cancelled():trainer._check_stop_requested()
    def progress(index,total,_clean):
        cancelled()
        if ctx.step_progress_callback is not None:ctx.step_progress_callback(index,total)
    try:
        with torch.random.fork_rng(devices=rng_devices):
            for module in modules:module.eval()
            move_component(trainer.transformer,'cpu');trainer.vae.to('cpu')
            te_device='cpu' if getattr(trainer,'_text_encoding_mode','')=='cpu_prefetch' else device
            trainer.text_encoder.to(te_device)
            if external:
                from .external_reference import encode
                positive,positive_mask=encode(trainer,[ctx.prompt],[external_images])
            else:
                positive,positive_mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,[ctx.prompt],
                    device=te_device,max_sequence_length=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']),**reference_extra)
            negative,negative_mask=None,None
            if needs_negative(ctx.guidance_scale,guidance):
                negative,negative_mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,[ctx.negative_prompt],
                    device=te_device,max_sequence_length=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']))
            nag_negative,nag_negative_mask=None,None
            if nag_enabled(nag):
                nag_negative,nag_negative_mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,[nag['nag_negative_prompt'] or ctx.negative_prompt],
                    device=te_device,max_sequence_length=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']))
            trainer.text_encoder.to('cpu')
            if nag_negative is not None:nag_negative,nag_negative_mask=nag_negative.to(device),nag_negative_mask.to(device)
            move_component(trainer.transformer,device)
            extra={}
            if control is not None:
                if control.conditioning_mode=='outpaint':
                    from .control_outpaint import preview_condition
                    pixels,control_receipt=preview_condition(trainer,ctx,width,height)
                else:
                    if ctx.condition_image_path:
                        from core.training.image_preprocessing import flatten_to_rgb
                        with Image.open(ctx.condition_image_path) as image:condition=flatten_to_rgb(image).copy()
                    else:
                        from .control_conditions import sample_condition
                        condition=sample_condition(trainer,ctx.width,ctx.height)
                    if condition is None:raise ValueError('MOSS Control preview requires a condition image')
                    condition=condition.convert('RGB').resize((width,height),Image.Resampling.LANCZOS)
                    pixels=torch.from_numpy(np.array(condition,dtype=np.float32)/255).permute(2,0,1)[None]
                    control_receipt=dict(conditioning_mode=control.conditioning_mode,input_channels=control.input_channels)
                pixels=pixels.to(device)
                control.to(device)
                extra=dict(control=control,control_images=pixels)
            options=dict(MOSS_IMAGE_OPTIONS)
            options['uncond_skip_layers']=[i for i in options['uncond_skip_layers'] if i<len(trainer.transformer.layers)]
            precision=torch.autocast(device_type=device.type,dtype=trainer.training_dtype,cache_enabled=False) if trainer.mixed_precision else nullcontext()
            ancestral_seed=preview_ancestral_seed(ctx.seed,ctx.sampler)
            actual=dict(requested_schedule_type=ctx.schedule_type,seed=ctx.seed,ancestral_seed=ancestral_seed,
                ancestral_seed_policy='moss-preview-ancestral-v1',width=width,height=height)
            if reference_receipt is not None:actual['external_references' if external else 'native_references']=reference_receipt
            if control is not None:actual['control_condition']=control_receipt
            with precision:
                latent=sample_latents(trainer.transformer,MOSSImageScheduler(shift=options['shift']),
                    positive.to(device),positive_mask.to(device),negative=None if negative is None else negative.to(device),
                    negative_mask=None if negative_mask is None else negative_mask.to(device),
                    height=height,width=width,steps=ctx.num_inference_steps,cfg=ctx.guidance_scale,
                    sampler=ctx.sampler,schedule_type=schedule,receipt=actual,guidance=guidance,nag=nag,nag_negative=nag_negative,nag_negative_mask=nag_negative_mask,ancestral_generator=torch.Generator('cpu').manual_seed(ancestral_seed),
                    generator=torch.Generator('cpu').manual_seed(ctx.seed),uncond_skip_layers=options['uncond_skip_layers'],
                    slg_layers=options['slg_layers'],slg_scale=options['slg_scale'],slg_start=options['slg_start'],
                    slg_stop=options['slg_stop'],progress=progress,cancel_check=cancelled,**extra)
            move_component(trainer.transformer,'cpu');trainer.vae.to(device)
            decoded=decode_latents(trainer.vae,latent).float().clamp(-1,1)
            pixels=((decoded[0]+1)*127.5).round().byte().permute(1,2,0).cpu().numpy()
            image=Image.fromarray(np.asarray(pixels))
            image._moss_sampling_actual=actual
            return image
    finally:
        failures=[]
        for module,original_device in zip(modules,devices):
            try:move_component(module,original_device)
            except Exception as exc:failures.append(exc)
        for module,mode in modes:module.training=mode
        if failures:raise RuntimeError('MOSS preview residency restoration failed') from failures[0]
