"""Paired training snapshots, deferred codec previews and isolated diagnostics."""
from contextlib import nullcontext
from pathlib import Path
import json
import torch
from PIL import Image
from api.param_defaults import TRAINING_DEFAULTS as D
from .conditioning import decode_latents,unpack_latents


def capture(trainer,ctx,*,clean,noisy,prediction,target,recovered,sigma,per_item,reconstruction,loss,null_prediction=None,plan=None):
    diagnostic=bool(getattr(trainer,'convergence_diagnostics_enable',False))
    if not diagnostic and ctx.debug_save_path is None:return
    pair={key:value[:1].detach() for key,value in dict(clean=clean,noisy=noisy,prediction=prediction,
        target=target,recovered=recovered,sigma=sigma,text=ctx.text_embeddings).items()}
    from core.models.components.target_channel_io import predicts_clean
    pair['prediction_target']='sample' if predicts_clean(trainer.transformer) else 'velocity'
    pair.update(mask=None if ctx.attention_mask is None else ctx.attention_mask[:1].detach(),
        condition=None if ctx.condition_images is None else ctx.condition_images[:1].detach(),
        cfg_null=None if ctx.cfg_drop_mask is None else ctx.cfg_drop_mask[:1].detach(),native_time=(sigma[:1]*1000).detach(),
        captions=list(ctx.debug_captions or []),batch_size=int(clean.shape[0]))
    partition=getattr(trainer,'_moss_partition_last_receipt',None)
    if partition is not None:pair['partition_training']=partition
    if diagnostic:trainer._moss_diagnostic_pair=pair
    if ctx.debug_save_path is not None:
        selected=null_prediction is not None and plan is not None and bool(plan.selected[0])
        trainer._pending_moss_debug=dict(pair,path=Path(ctx.debug_save_path),per_item=per_item[0].detach(),
            reconstruction=reconstruction[0].detach(),reconstruction_mean=reconstruction.mean().detach(),loss=loss.detach(),
            null_prediction=null_prediction[:1].detach() if selected else None,
            reference_paths=list(ctx.debug_reference_image_paths or []))


def cpu_snapshot(pair):
    return {key:value.detach().to('cpu',torch.float32,copy=True) if torch.is_tensor(value) else value for key,value in pair.items()}


def image(pixels):
    if not torch.isfinite(pixels).all():raise ValueError('MOSS debug decode is nonfinite')
    value=((pixels[0].float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).cpu().numpy()
    return Image.fromarray(value)


@torch.no_grad()
def decode_views(trainer,values):
    from core.training.debug_decode_residency import debug_decode_residency
    modes=[(module,module.training) for module in trainer.vae.modules()]
    device=torch.device(trainer.device)
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    try:
        with torch.random.fork_rng(devices=devices), debug_decode_residency(trainer,trainer.vae,dtype=torch.float32), torch.autocast(device_type=device.type,enabled=False):
            return {name:image(decode_latents(trainer.vae,value.to(trainer.device))) for name,value in values.items()}
    finally:
        for module,mode in modes:module.training=mode


def flush(trainer):
    pair=getattr(trainer,'_moss_diagnostic_pair',None)
    if pair is not None:trainer._moss_diagnostic_pair=cpu_snapshot(pair)
    pending=getattr(trainer,'_pending_moss_debug',None)
    if pending is None:return
    trainer._pending_moss_debug=None
    from core.training.debug_decode_residency import DebugDecodeRestorationError
    try:
        data=cpu_snapshot(pending);path=data.pop('path');path.mkdir(parents=True,exist_ok=True)
        sigma=float(data['sigma'][0]);weight=float(trainer.reconstruction_loss_weight)
        dump=dict(latents=data['clean'],noisy_latents=data['noisy'],predicted_velocity=data['prediction'],
            actual_velocity=data['target'],predicted_latent=data['recovered'],timestep=sigma,native_model_time=float(data['native_time'][0]),cfg_null=False if data['cfg_null'] is None else bool(data['cfg_null'][0]),
            timestep_convention='sigma',velocity_sign='noise_minus_clean',model_type='moss_image',scheduler_type='FlowMatching',
            latent_layout='moss_outer_2x2_packed_normalized_bchw',batch_size=data['batch_size'],
            loss=float(data['per_item']),recon_loss=float(data['reconstruction']),recon_loss_batch_mean=float(data['reconstruction_mean']),loss_batch_mean=float(data['loss']),
            loss_per_item_scope='prediction_or_guidance_plus_reconstruction',
            reconstruction_loss_weight=weight,caption=data['captions'][0] if data['captions'] else '',all_captions=data['captions'])
        if data.get('partition_training') is not None:dump['partition_training']=data['partition_training']
        clean_head=data.get('prediction_target')=='sample'
        if clean_head:
            from core.models.components.target_channel_io import velocity_from_clean
            dump.update(prediction_target='sample',predicted_sample=data['prediction'],actual_sample=data['target'],
                predicted_velocity=velocity_from_clean(data['prediction'],data['noisy'],data['sigma'],diagnostic=True),
                actual_velocity=velocity_from_clean(data['target'],data['noisy'],data['sigma'],diagnostic=True),
                sigma_zero_velocity='undefined_reported_as_zero')
        views=dict(target=data['clean'],noisy=data['noisy'],pred_x0=data['recovered'])
        if data['null_prediction'] is not None:
            dump.update(uncond_predicted_velocity=data['null_prediction'],uncond_predicted_latent=data['noisy']-sigma*data['null_prediction'])
            if clean_head:
                dump['uncond_predicted_sample']=data['null_prediction']
                dump['uncond_predicted_velocity']=velocity_from_clean(data['null_prediction'],data['noisy'],data['sigma'],diagnostic=True)
                dump['uncond_predicted_latent']=data['null_prediction']
            views['uncond_pred_x0']=dump['uncond_predicted_latent']
        dump['uncond_prediction_status']='computed' if data['null_prediction'] is not None else 'not_selected'
        if data['reference_paths']:dump['reference_image_path']=next((item for item in data['reference_paths'] if item),None)
        destination=path/f'latents_t{sigma:.4f}.pt';temporary=destination.with_suffix('.pt.tmp')
        try:
            torch.save(dump,temporary);temporary.replace(destination)
        finally:temporary.unlink(missing_ok=True)
        if trainer.config.get('qwen_debug_latent_view',D['qwen_debug_latent_view'])=='pixel':
            for name,picture in decode_views(trainer,views).items():picture.save(path/f'decode_t{sigma:.4f}_{name}.webp','WEBP',lossless=True)
    except DebugDecodeRestorationError:raise
    except Exception as error:
        print(f"{getattr(trainer,'log_prefix','[MOSS]')} [debug_latents] snapshot failed: {error}")


@torch.no_grad()
def paired_rollout(trainer,pair,steps):
    from .block_offload import move_component
    from core.training.debug_decode_residency import DebugDecodeRestorationError
    control=getattr(trainer,'controlnet',None)
    modules=(trainer.transformer,trainer.text_encoder,trainer.vae)+(() if control is None else (control,))
    locations=[next(module.parameters()).device for module in modules]
    modes=[(child,child.training) for module in modules for child in module.modules()]
    device=torch.device(trainer.device)
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):
            for module in modules:module.eval()
            trainer.text_encoder.to('cpu');trainer.vae.to('cpu');move_component(trainer.transformer,device)
            if control is not None:control.to(device)
            value=pair['noisy'].to(device);text=pair['text'].to(device,dtype=trainer.training_dtype)
            mask=None if pair['mask'] is None else pair['mask'].to(device,dtype=torch.bool)
            extra={} if control is None else dict(control=control,control_images=pair['condition'].to(device))
            from core.training.base_trainer import BaseTrainer
            callback=getattr(trainer,'_moss_diagnostic_progress',None)
            emit,report=BaseTrainer._make_sample_progress_reporter(trainer,callback,base_offset=0,total_units=steps,label='Paired MOSS diagnostics',sample_steps=steps)
            if callback is not None:trainer._moss_diagnostic_progress_started=True
            emit()
            levels=torch.linspace(float(pair['sigma'][0]),0,steps+1,device=device)
            if float(pair['sigma'][0])==0:
                trainer._check_stop_requested()
                if report is not None:report(steps,steps)
                return value.cpu()
            for index in range(steps):
                trainer._check_stop_requested()
                precision=torch.autocast(device_type=device.type,dtype=trainer.training_dtype,cache_enabled=False) if trainer.mixed_precision else nullcontext()
                with precision:velocity=trainer.transformer(value,levels[index:index+1]*1000,text,mask,**extra).sample.float()
                if not torch.isfinite(velocity).all():raise ValueError('MOSS diagnostic velocity is nonfinite')
                value=value+(levels[index+1]-levels[index])*velocity
                if report is not None:report(index+1,steps)
            return value.cpu()
    finally:
        failures=[]
        for module,location in zip(modules,locations):
            try:move_component(module,location)
            except Exception as error:failures.append(error)
        for module,mode in modes:module.training=mode
        if failures:raise DebugDecodeRestorationError('MOSS diagnostic residency restoration failed') from failures[0]


def run(trainer,current_step,rollout_sample=None,reference_image_path=None):
    if not getattr(trainer,'convergence_diagnostics_enable',False):return
    interval=trainer.convergence_diagnostics_interval
    if interval<=0:return
    due=current_step//interval*interval
    if due<=0 or due<=getattr(trainer,"_moss_diagnostic_last_due",0):return
    pair=getattr(trainer,'_moss_diagnostic_pair',None)
    if pair is None:return
    from core.training.debug_decode_residency import DebugDecodeRestorationError
    try:
        from core.training.diagnostics.convergence_stats import channel_mean_std_gap,low_frequency_power_ratio,pixel_stats_gap,cell_periodicity_power,trajectory_gap
        pair=cpu_snapshot(pair)
        rollout=paired_rollout(trainer,pair,trainer._moss_diagnostic_steps)
        pictures=decode_views(trainer,dict(single_x0=pair['recovered'],gt_roundtrip=pair['clean'],rollout=rollout))
        path=trainer.output_dir/'samples';path.mkdir(parents=True,exist_ok=True)
        for name,picture in pictures.items():picture.save(path/f'step_{current_step:06d}_diag_{name}.png')
        def tensor(picture):
            import numpy as np
            return torch.from_numpy(np.asarray(picture).copy()).permute(2,0,1)[None].float()/255
        single,truth,full=(tensor(pictures[key]) for key in ('single_x0','gt_roundtrip','rollout'))
        # Paired decoder-domain latents use the same training exposure, never a preview reference.
        with torch.no_grad():
            mean,std=channel_mean_std_gap(unpack_latents(pair['recovered'],trainer.vae),unpack_latents(pair['clean'],trainer.vae))
        first=pixel_stats_gap(single,truth);last=pixel_stats_gap(full,truth)
        metrics=dict(diag_latent_mean_err=mean,diag_latent_std_err=std,diag_pixel_luminance_err=last['lum_err'],
            diag_trajectory_gap=trajectory_gap(first['lum_err'],last['lum_err']),
            diag_low_freq_power_ratio=low_frequency_power_ratio(full),diag_cell_periodicity_power=cell_periodicity_power(full,period=8))
        if not all(torch.isfinite(torch.tensor(value)) for value in metrics.values()):raise ValueError('MOSS diagnostics are nonfinite')
        for name,value in metrics.items():trainer.log_extra_metric(name,float(value))
        receipt=dict(model_type='moss_image',step=current_step,target='last_training_microbatch_first_item',sigma=float(pair['sigma'][0]),
            solver='conditional_euler_from_training_exposure',steps=trainer._moss_diagnostic_steps,
            single_weights='training_forward_before_update',rollout_weights='diagnostic_time',preview_reference_used=False,cfg_null=False if pair['cfg_null'] is None else bool(pair['cfg_null'][0]),control_active=getattr(trainer,'controlnet',None) is not None,
            captions=pair['captions'],metrics=metrics)
        if pair.get('prediction_target')=='sample':receipt['prediction_target']='sample'
        receipt['scheduled_due_step']=due
        (path/f'step_{current_step:06d}_diag.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
        trainer._moss_diagnostic_last_due=due
    except DebugDecodeRestorationError:raise
    except Exception as error:
        # Cancellation must follow the trainer's normal stop protocol.
        trainer._check_stop_requested()
        print(f"{getattr(trainer,'log_prefix','[MOSS]')} [ConvergenceDiag] evaluation failed: {error}")
