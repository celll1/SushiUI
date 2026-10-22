"""Core-weighted sequential Iris region backward under one full-canvas noise draw."""
from contextlib import contextmanager,nullcontext,ExitStack
from dataclasses import replace
import math
import time
import torch
from api.param_defaults import TRAINING_DEFAULTS
from core.training.partition import PartitionBox,PartitionRegion
from core.training.partition.core import validate_partition_regions
from .partition import IrisPartitionAdapter,IrisPartitionInput


def config_value(options,name):
    canonical,legacy='dit_partition_'+name,'qwen_partition_'+name
    a,b=options.get(canonical),options.get(legacy)
    if a is not None and b is not None and a!=b:raise ValueError(f'{canonical} conflicts with {legacy}')
    return a if a is not None else b if b is not None else TRAINING_DEFAULTS[canonical]


def validate_options(options):
    for name in ('training_enabled','profile','global_adapter_enabled'):
        if type(config_value(options,name)) is not bool:raise ValueError(f'Iris dit_partition_{name} requires a boolean')
    if config_value(options,'mode') not in ('fixed','token_threshold'):raise ValueError('Iris partition mode requires fixed or token_threshold')
    if type(config_value(options,'fixed_count')) is not int or config_value(options,'fixed_count') not in (2,4):raise ValueError('Iris partition count requires 2 or 4')
    for name in ('full_frame_max_tokens','global_rank','global_tokens'):
        value=config_value(options,name)
        if type(value) is not int or value<1:raise ValueError(f'Iris dit_partition_{name} requires a positive integer')
    halo=config_value(options,'halo_tokens')
    if type(halo) is not int or halo<0 or halo%2:raise ValueError('Iris partition halo requires a nonnegative even integer')
    if type(config_value(options,'seed')) is not int:raise ValueError('Iris partition seed requires an integer')
    lo,hi=config_value(options,'split_ratio_min'),config_value(options,'split_ratio_max')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in (lo,hi)) or not 0<lo<=.5<=hi<1:
        raise ValueError('Iris partition split ratios require 0 < min <= .5 <= max < 1')
    checkpoint=config_value(options,'gradient_checkpointing_blocks')
    if checkpoint is not None and (type(checkpoint) is not int or checkpoint<0):raise ValueError('Iris partition checkpoint depth requires a nonnegative integer or null')
    if config_value(options,'global_rank')>512 or config_value(options,'global_tokens')>256:
        raise ValueError('Iris global summary rank/token bounds exceeded')
    if config_value(options,'global_adapter_enabled') and options.get('training_method') != 'controlnet':
        if not config_value(options,'training_enabled') or not options.get('train_unet',TRAINING_DEFAULTS['train_unet']):
            raise ValueError('Iris global summaries require partition training and train_unet')
        if options.get('training_method') not in (None,'full','full_finetune','lora'):
            raise ValueError('Iris global summaries require Full or LoRA training')
    if not config_value(options,'training_enabled'):return
    from .training_contract import validate_stochastic_depth
    validate_stochastic_depth(options)
    mode=options.get('regularization_type',TRAINING_DEFAULTS['regularization_type'])
    if mode is not None and str(mode).strip().lower() not in ('none','snr','energy','both'):
        raise ValueError(f'Unknown regularization_type: {mode}')


def region_count(trainer,clean):
    validate_options(trainer.config)
    p=trainer.iris_3b_config.model.patch_size
    if clean.ndim!=4 or clean.shape[1]!=3 or any(n%p for n in clean.shape[-2:]):raise ValueError('Iris partition requires aligned BCHW RGB pixels')
    if not config_value(trainer.config,'training_enabled'):return 1
    if config_value(trainer.config,'mode')=='fixed':return config_value(trainer.config,'fixed_count')
    tokens=clean.shape[-2]*clean.shape[-1]//p**2;limit=config_value(trainer.config,'full_frame_max_tokens')
    return 1 if tokens<=limit else 4 if tokens>=4*limit else 2


def training_plan(trainer,clean):
    count=region_count(trainer,clean)
    if count==1:raise ValueError('Iris full-frame execution has no partition plan')
    p=trainer.iris_3b_config.model.patch_size
    topology=getattr(trainer.transformer,'_residual_unet_spec',None)
    halo=config_value(trainer.config,'halo_tokens')
    if (topology or {}).get('method')=='hybrid_unet_ssdit':
        from core.rewiring.hybrid_partition import resolved_partition_halo
        halo=max(resolved_partition_halo(topology,stream['name'],halo) for stream in topology['streams'])
    plan=IrisPartitionAdapter().build_fixed_plan(clean.shape[-2]//p,clean.shape[-1]//p,count=count,halo=halo,
        seed=config_value(trainer.config,'seed'),epoch=int(getattr(trainer,'_current_epoch',0)),
        occurrence=int(getattr(trainer,'_current_batch_position',0)),
        split_ratio_min=config_value(trainer.config,'split_ratio_min'),split_ratio_max=config_value(trainer.config,'split_ratio_max'))
    from core.models.components.latent_adapter import topology_alignment
    ah,aw=topology_alignment(topology)
    if plan.full_height%ah or plan.full_width%aw:raise ValueError('Iris partition full canvas must align to cumulative U-Net factors')
    regions=tuple(PartitionRegion(r.core,PartitionBox(r.input.top//ah*ah,r.input.left//aw*aw,
        min(plan.full_height,(r.input.bottom+ah-1)//ah*ah),min(plan.full_width,(r.input.right+aw-1)//aw*aw))) for r in plan.regions)
    validate_partition_regions(plan.full_height,plan.full_width,regions)
    return replace(plan,regions=regions)


@contextmanager
def checkpoint_scope(model,options):
    previous=getattr(model,'_training_gradient_checkpointing_blocks',None)
    selected=config_value(options,'gradient_checkpointing_blocks')
    if selected is not None and selected>len(model.blocks):raise ValueError('Iris partition checkpoint depth exceeds trunk depth')
    model._training_gradient_checkpointing_blocks=previous if selected is None else selected
    try:yield
    finally:model._training_gradient_checkpointing_blocks=previous


def region_forward_kwargs(trainer,plan,shared):
    routed=getattr(trainer,'tread_config',None)
    if not routed:return [shared]*len(plan.regions)
    ratio=float(routed['drop_ratio'])
    start,end=int(routed['start_block']),min(len(trainer.transformer.blocks),int(routed['end_block']))
    if not math.isfinite(ratio) or not 0<=ratio<1 or not 0<=start<end:
        raise ValueError('Iris resolved TREAD requires ratio [0,1) and a valid trunk span')
    from core.training.token_routing import select_kept_indices
    result=[]
    for region in plan.regions:
        tokens=(region.input.bottom-region.input.top)*(region.input.right-region.input.left)
        kept=select_kept_indices(tokens,ratio,trainer.device) if tokens>1 and round(tokens*ratio)>0 else None
        options=dict(shared,tread_config=routed,tread_indices=kept)
        if kept is not None and 'block_skip_state' in options:
            mask,eligible=options['block_skip_state'];excluded=set(range(start,end))
            options['block_skip_state']=(tuple(value and index not in excluded for index,value in enumerate(mask)),
                                         tuple(index for index in eligible if index not in excluded))
        result.append(options)
    return result


def backward_regions(trainer,ctx,*,plan,backward_scale):
    validate_options(trainer.config)
    if not math.isfinite(backward_scale) or backward_scale<0:raise ValueError('Iris partition backward scale requires a finite nonnegative value')
    regularizers=tuple(loss for name in ('snr_regularization_loss','energy_regularization_loss')
                      if (loss:=getattr(trainer,name,None)) is not None)
    from core.training.ops.iris_3b_ops import prepare_training_pair,_validate_pixels
    clean=ctx.latents.to(device=trainer.device,dtype=trainer.training_dtype);_validate_pixels(trainer,clean)
    from .control_training import control_context,loss_reduction
    reducer=loss_reduction(trainer,ctx,clean)
    p=trainer.iris_3b_config.model.patch_size
    if tuple(clean.shape[-2:])!=(plan.full_height*p,plan.full_width*p):raise ValueError('Iris partition plan disagrees with full canvas')
    validate_partition_regions(plan.full_height,plan.full_width,plan.regions)
    embeddings=ctx.text_embeddings.to(device=trainer.device,dtype=trainer.weight_dtype)
    mask=ctx.attention_mask.to(trainer.device)
    noisy,model_time,noise,sigma=prepare_training_pair(trainer,clean,ctx.timesteps)
    from .partition_global import NAME as GLOBAL_NAME
    summary_pixels=noisy.to(trainer.weight_dtype) if getattr(trainer.transformer,GLOBAL_NAME,None) is not None else None
    from .training_guidance import condition,teacher_prediction,objective,log_metrics,value
    declaration,mix,selected=condition(trainer,sigma.flatten(),ctx.cfg_drop_mask)
    target=(noise-clean).float();weight=float(trainer.reconstruction_loss_weight)
    if not math.isfinite(weight) or not 0<=weight<=1:raise ValueError('Iris reconstruction weight requires [0,1]')
    crop=lambda value,box:value[...,p*box.top:p*box.bottom,p*box.left:p*box.right]
    shared_graph=any(v.grad_fn is not None for v in (noisy,embeddings))
    pred_items=clean.new_zeros(clean.shape[0],dtype=torch.float32);combined_items=torch.zeros_like(pred_items)
    totals=clean.new_zeros(3,dtype=torch.float32)
    capture=reducer is not None or getattr(trainer,'convergence_diagnostics_enable',False) or ctx.debug_save_path is not None
    stitched=torch.empty_like(clean,device='cpu',dtype=torch.float32) if capture else None
    profiling=config_value(trainer.config,"profile")
    if profiling and clean.device.type=="cuda":torch.cuda.synchronize(clean.device)
    started=time.perf_counter()
    precision=lambda:torch.autocast(device_type=torch.device(trainer.device).type,dtype=trainer.training_dtype) if trainer.mixed_precision else nullcontext()
    guidance_metrics={}
    skip_kwargs={}
    if getattr(trainer,'blockskip_config',None):
        from .blockskip import validate
        folded=dict(trainer.config,blockskip_enable=True)
        validate(folded,len(trainer.transformer.blocks))
        skip_kwargs['blockskip_config']=folded
    skip_config=getattr(trainer,'block_skip_config',None)
    if skip_config:
        from core.training.block_dropout import compute_skip_mask
        rate=float(skip_config['skip_rate'])
        if not math.isfinite(rate) or not 0<=rate<1:
            raise ValueError('Iris resolved stochastic depth rate must be in [0,1)')
        mask_state,eligible=compute_skip_mask(len(trainer.transformer.blocks),rate,
            skip_config['protect_start'],skip_config['protect_end'],clean.device)
        skip_kwargs=dict(block_skip_config=skip_config,
                         block_skip_state=(tuple(mask_state),tuple(eligible)))
    region_kwargs=region_forward_kwargs(trainer,plan,skip_kwargs)
    from .partition_repa import prepare as prepare_repa,core_loss as repa_core_loss,record as record_repa
    repa=prepare_repa(trainer,ctx,plan)
    repa_total=clean.new_zeros((),dtype=torch.float32)
    with ExitStack() as scopes:
        from .partition_memory import accumulated_blocks
        completed_blocks=scopes.enter_context(accumulated_blocks(trainer))
        scopes.enter_context(checkpoint_scope(trainer.transformer,trainer.config))
        branch=getattr(getattr(trainer,'controlnet',None),'branch',None)
        if ctx.use_condition_images and branch is not None:scopes.enter_context(checkpoint_scope(branch,trainer.config))
        control=control_context(trainer,ctx,clean)
        shared_graph=shared_graph or (control is not None and control.field.values.grad_fn is not None)
        null_canvas=None;effective=None
        if declaration is not None and bool(selected.any()):
            null_canvas=torch.empty_like(target)
            for region in plan.regions:
                context=IrisPartitionInput(plan.full_height,plan.full_width,region.input,summary_pixels)
                teacher=teacher_prediction(trainer,crop(noisy,region.input),model_time,selected,partition_input=context,control_context=control)
                core=region.core
                null_canvas[...,p*core.top:p*core.bottom,p*core.left:p*core.right]=crop(teacher,region.core_in_input)
            cap=value(trainer.config,"guidance_loss_extrapolation_max_rms")
            if cap>0:
                from core.training.ops.qwen_image_21_ops import _capped_guidance_scale
                distance=(sigma*(target-null_canvas)).square().flatten(1).mean(1)
                effective=_capped_guidance_scale(sigma.flatten(),declaration,distance,cap)
        seam=None
        crop_loss=bool(getattr(trainer,'crop_decode_loss_enable',TRAINING_DEFAULTS['crop_decode_loss_enable'])) and float(
            getattr(trainer,'crop_decode_loss_weight',TRAINING_DEFAULTS['crop_decode_loss_weight']) or 0)>0
        if regularizers or crop_loss or (reducer is not None and reducer.seam_lambda):
            from .partition_seam import prepare
            from core.training.compile_rng import restore
            seam=prepare(trainer,plan=plan,clean=clean,noisy=noisy,model_time=model_time,
                embeddings=embeddings,mask=mask,summary_pixels=summary_pixels,control=control,
                reducer=reducer,target=target,sigma=sigma,declaration=declaration,mix=mix,
                selected=selected,null_canvas=null_canvas,effective=effective,weight=weight,
                backward_scale=backward_scale,shared_graph=shared_graph,precision=precision,
                region_kwargs=region_kwargs)
            scopes.callback(restore,seam.final_rng,trainer.device)
            totals=seam.totals;pred_items=seam.prediction_loss;combined_items=seam.combined_loss
            guidance_metrics=seam.metrics
        for index,region in enumerate(plan.regions):
            check=getattr(trainer,'_check_stop_requested',None)
            if check is not None:check()
            if seam is not None:restore(seam.states[index],trainer.device)
            with precision():
                output=trainer.transformer(crop(noisy,region.input).to(trainer.weight_dtype),model_time,
                    embeddings,y_mask=mask,partition_input=IrisPartitionInput(plan.full_height,plan.full_width,region.input,summary_pixels),
                    capture=() if repa is None else (repa[0],),
                    **({"control_context":control} if control is not None else {}),**region_kwargs[index])
            prediction=crop(output.x,region.core_in_input).float()
            alignment=None if repa is None else repa_core_loss(trainer,output,repa,region,plan,index)
            if alignment is not None:
                repa_total+=alignment.detach()
                totals[0]+=float(trainer.repa_weight)*alignment.detach()
            expected=crop(target,region.core)
            if prediction.shape!=expected.shape:raise ValueError('Iris partition prediction disagrees with supervised core')
            retain=shared_graph and index+1<len(plan.regions)
            if seam is not None:
                if alignment is None:
                    torch.autograd.backward(prediction,crop(seam.gradient,region.core),retain_graph=retain)
                else:
                    extra=alignment*float(trainer.repa_weight)*backward_scale
                    if getattr(trainer,'use_grad_scaler',False):extra=trainer.grad_scaler.scale(extra)
                    torch.autograd.backward((prediction,extra),(crop(seam.gradient,region.core),None),retain_graph=retain)
                    del extra
            else:
                _,per_item,metrics=objective(trainer,prediction,expected,
                    None if null_canvas is None else crop(null_canvas,region.core),sigma.flatten(),
                    declaration,mix,selected,effective_scale_override=effective,
                    loss_reducer=None if reducer is None else reducer.region(PartitionBox(
                        p*region.core.top,p*region.core.left,p*region.core.bottom,p*region.core.right)))
                recovered=crop(noisy,region.core).float()-sigma*prediction
                recon=(recovered-crop(clean,region.core).float()).square().mean((1,2,3))
                combined=(1-weight)*per_item+weight*recon
                fraction=region.core.tokens/plan.full_tokens
                for key in ("normal","guided"):
                    if key in metrics:guidance_metrics[key]=guidance_metrics.get(key,0)+fraction*metrics[key]
                for key in ("mix_weight","selected_fraction","effective_scale"):
                    if key in metrics:guidance_metrics[key]=metrics[key]
                scaled=combined.mean()*fraction*backward_scale
                if alignment is not None:scaled=scaled+alignment*float(trainer.repa_weight)*backward_scale
                if getattr(trainer,'use_grad_scaler',False):trainer.grad_scaler.scale(scaled).backward(retain_graph=retain)
                else:scaled.backward(retain_graph=retain)
                totals+=fraction*torch.stack((combined.mean().detach(),per_item.mean().detach(),recon.mean().detach()))
                pred_items+=fraction*per_item.detach();combined_items+=fraction*combined.detach()
            completed_blocks()
            if stitched is not None:
                box=region.core;stitched[...,p*box.top:p*box.bottom,p*box.left:p*box.right]=prediction.detach().cpu()
            if seam is None:del per_item,recon,recovered,combined,scaled
            del prediction,output,alignment
    if repa is not None:record_repa(trainer,repa_total)
    if declaration is not None:
        if null_canvas is not None:
            guidance_metrics["null_clean_rms"]=(sigma*(target-null_canvas)).square().flatten(1).mean(1).sqrt().detach()
        log_metrics(trainer,guidance_metrics,selected)
    trainer._last_loss_per_sample=pred_items
    if getattr(trainer,'_collect_concept_sample_loss',False):trainer._pending_concept_sample_loss=combined_items
    if stitched is not None:
        recovered=noisy.detach().float().cpu()-sigma.detach().float().cpu()*stitched
        if reducer is not None:
            reducer.monitor(trainer,stitched.to(clean),target,recovered.to(clean),clean,sigma)
        if getattr(trainer,'convergence_diagnostics_enable',False):trainer.capture_predicted_latent(recovered.to(clean))
        if ctx.debug_save_path is not None:
            from pathlib import Path
            folder=Path(ctx.debug_save_path);folder.mkdir(parents=True,exist_ok=True)
            torch.save(dict(model_type='iris_3b',vae_type='none',is_latent=False,latents=clean[:1].detach().cpu(),
                noisy_latents=noisy[:1].detach().cpu(),predicted_latent=recovered[:1],predicted_velocity=stitched[:1],
                timestep=float(sigma[0]),loss=float(totals[1]),recon_loss=float(totals[2]),partition_count=len(plan.regions)),folder/'debug_latents.pt')
    if profiling:
        if clean.device.type=="cuda":torch.cuda.synchronize(clean.device)
        trainer._iris_partition_profile=dict(wall_ms=(time.perf_counter()-started)*1000,count=len(plan.regions),
            largest_tokens=plan.largest_input_tokens,total_input_tokens=sum(r.input.tokens for r in plan.regions))
        emit=getattr(trainer,'log_extra_metric',None)
        if emit is not None:
            for key,value in trainer._iris_partition_profile.items():emit('iris_partition_'+key,float(value))
    return tuple(float(value) for value in totals)
