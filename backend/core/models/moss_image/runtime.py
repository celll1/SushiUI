"""MOSS FP32 flow/CFG runtime with shared cancellation and RGB-edit latent masks."""
from __future__ import annotations

import math
import torch
from diffusers.utils.torch_utils import randn_tensor

from .vendor.pipeline_moss_image import _validate_skip_layers
from .performance import timed,role_argument


@torch.no_grad()
@timed('denoise')
def sample_latents(model, scheduler, positive, positive_mask, *, negative, negative_mask,
                   height, width, steps, cfg, generator, uncond_skip_layers,
                   slg_layers, slg_scale, slg_start, slg_stop, source=None,
                   strength=None, mask=None, initial_source=None, regional=None, seam=None, boundary=None, outpaint=None, resampling=None, commit=None, outpaint_reference=None, flatten=None, fix_steps=None, progress=None, cancel_check=None, before_step=None,conditioning_at_step=None,
                   control=None,control_images=None,control_strength=1.0,
                   sampler=None,schedule_type=None,ancestral_generator=None,receipt=None,guidance=None,nag=None,nag_negative=None,nag_negative_mask=None,cache_params=None,reference_guides=None,styles=None,style_combine_mode=None,
                   negative_attention=None):
    """``negative_attention``: ``{"alpha", "negative", "negative_mask", "null", "null_mask"}`` applied to
    every positive forward; scheduled rows ``routed*`` replace the texts per step."""
    from api.param_defaults import GENERATION_DEFAULTS as D
    from .inference_cache import normalize as normalize_caches,TrajectoryCache
    cache_options=normalize_caches(cache_params,depth=len(model.layers))
    from .partition_global import describe as describe_global,record_application
    if receipt is not None:
        from .convrot_training import describe as describe_convrot
        from .fp8_base import describe as describe_fp8
        receipt.pop('fp8_base',None)
        fp8=describe_fp8(model)
        if fp8 is not None:receipt['fp8_base']=fp8
        receipt.pop('convrot_base_forward',None)
        convrot=describe_convrot(model)
        if convrot is not None:receipt['convrot_base_forward']=convrot
        receipt.pop('global_summary',None)
        global_record=describe_global(model,control,control_strength)
        if global_record is not None:receipt['global_summary']=global_record
    from .sampling import validate_sampling,prepare_edit_schedule,make_solver,fixed_steps_option
    sampler=D['sampler'] if sampler is None else sampler
    schedule_type=D['schedule_type'] if schedule_type is None else schedule_type
    validate_sampling(sampler,schedule_type)
    fix_steps=fixed_steps_option(fix_steps)
    from .guidance import normalize_guidance,needs_negative,scales_at,clip_prediction
    guidance=normalize_guidance(guidance)
    use_negative=needs_negative(cfg,guidance)
    from .nag import normalize_nag,enabled,native_cutoff,pair_options
    nag=normalize_nag(nag)
    use_nag=enabled(nag)
    cutoff=native_cutoff(nag)
    if use_nag and nag_negative is None:raise ValueError('MOSS NAG requires negative conditioning')
    from .vae_alignment import latent_geometry
    channels,stride=latent_geometry(model)
    if any(type(value) is not int or value < 1 for value in (height,width,steps)) or height%stride or width%stride:
        raise ValueError(f'MOSS dimensions/steps must be positive integers; dimensions aligned to {stride}')
    if isinstance(cfg,bool) or not isinstance(cfg,(int,float)) or not math.isfinite(cfg) or cfg<0:
        raise ValueError('MOSS CFG must be finite and nonnegative')
    if not math.isfinite(slg_scale) or slg_scale<0 or not 0<=slg_start<=slg_stop<=1:
        raise ValueError('Invalid MOSS skip guidance scale/window')
    uncond_skip_layers=_validate_skip_layers(uncond_skip_layers,len(model.layers),'uncond_skip_layers')
    slg_layers=_validate_skip_layers(slg_layers,len(model.layers),'slg_layers')
    device=positive.device
    control_kwargs={} if control is None and control_images is None else dict(
        control=control,control_images=control_images,control_strength=control_strength)
    shape=(positive.shape[0],channels,height//stride,width//stride)
    guides=tuple(reference_guides or ())
    if commit is not None and (source is None or mask is None or commit.shape!=shape):raise ValueError('MOSS commit-front requires matching source latents and repaint mask')
    if outpaint is not None and (source is None or mask is None or outpaint.shape!=shape):raise ValueError('MOSS outpaint continuity requires matching source latents and repaint mask')
    if boundary is not None and (source is None or mask is None or boundary.shape!=shape):raise ValueError('MOSS BDR requires matching source latents and repaint mask')
    if seam is not None and (source is None or mask is None or seam.shape!=shape):raise ValueError('MOSS seam correction requires matching source latents and repaint mask')
    if regional is not None and (source is None or mask is None):raise ValueError('MOSS regional prompts require source latents and a repaint mask')
    if regional is not None and (regional.mask.shape!=(shape[0],1,shape[2],shape[3]) or regional.mask.device!=device):
        raise ValueError('MOSS regional mask must match the active packed trajectory')
    if guides:
        from .reference_guide import validate_prepared
        validate_prepared(guides,shape,device)
    if use_negative and negative is None:
        raise ValueError('MOSS CFG requires negative conditioning')
    if cancel_check is None:
        from core.inference.cancellation import raise_if_cancelled
        cancel_check=raise_if_cancelled
    if resampling is not None and outpaint is None:raise ValueError('MOSS RePaint requires outpaint clean constraints')
    if outpaint_reference is not None and (outpaint is None or outpaint_reference.shape!=shape):raise ValueError('MOSS B3 requires matching outpaint source latents')
    cancel_check()
    if source is not None:
        if tuple(source.shape)!=shape or not torch.isfinite(source).all():
            raise ValueError('MOSS source latents have invalid shape/values')
        if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not math.isfinite(strength) or not 0<=strength<=1:
            raise ValueError('MOSS source strength must be in [0,1]')
        source=source.to(device=device,dtype=torch.float32)
        if mask is not None:
            if mask.shape not in (source.shape,(shape[0],1,shape[2],shape[3])) or not torch.isfinite(mask).all() or torch.any((mask<0)|(mask>1)):
                raise ValueError('MOSS mask must be finite [B,1|C,H,W] in [0,1]')
            mask=mask.to(device=device,dtype=torch.float32)
        if initial_source is not None:
            if mask is None or not torch.is_tensor(initial_source) or tuple(initial_source.shape)!=shape:
                raise ValueError('MOSS masked initial_source requires matching source latents and a repaint mask')
            initial_source=initial_source.to(device=device,dtype=torch.float32)
            if not torch.isfinite(initial_source).all():raise ValueError('MOSS initial_source must be finite')
        if strength==0 or (mask is not None and not torch.any(mask)):
            if receipt is not None:
                receipt.update(effective_steps=0,model_evaluations=0,edit_schedule=dict(fix_steps=fix_steps,
                    applied=False,requested_steps=steps,effective_steps=0,grid_scope='passthrough'))
                TrajectoryCache(model,0,cache_options).close(receipt)
            return source.clone()
    elif mask is not None or strength is not None or initial_source is not None:
        raise ValueError('MOSS mask/strength/initial_source requires source latents')
    noise=randn_tensor(shape,generator=generator,device=device,dtype=torch.float32)
    if source is None:
        from core.inference.initial_noise import perturb
        # latent_geometry is always channel-major 2x2 patches of the codec grid.
        noise=perturb(noise,subpixels=4)
    start,edit_schedule=prepare_edit_schedule(scheduler,steps,device,schedule_type,
        strength=None if source is None else strength,fix_steps=fix_steps)
    times=scheduler.timesteps[start:]
    sigmas=scheduler.sigmas[start:]
    if boundary is not None:boundary.prepare(scheduler,noise,mask)
    if outpaint is not None:outpaint.prepare(mask)
    if outpaint_reference is not None:outpaint_reference.prepare(noise)
    visits=[(i,False) for i in range(len(times))] if resampling is None else resampling.prepare(len(times))
    if start:
        scheduler.set_begin_index(start)
    initial=source if initial_source is None else torch.where(mask>0,initial_source,source)
    latents=noise if source is None else (1-sigmas[0])*initial+sigmas[0]*noise
    solver=make_solver(scheduler,sampler,start)
    step_generator=generator if ancestral_generator is None else ancestral_generator
    evaluations=0
    guide_revision=0
    flatten_revision=0
    caches=TrajectoryCache(model,len(times),cache_options)
    styler=None
    if styles:
        from .style_generation import StyleExecutor
        styler=StyleExecutor(model,styles,shape,device,style_combine_mode,cancel_check)
    if receipt is not None:
        names={'heun':'MOSS Heun','euler_a':'MOSS stochastic Euler','dpm2':'MOSS DPM2','dpm2_a':'MOSS DPM2 ancestral','ddim':'MOSS DDIM','ddpm':'MOSS DDPM'}
        receipt.update(sampler=sampler,solver=type(solver).__name__ if solver is not None else names.get(sampler,type(scheduler).__name__),
            schedule_type=schedule_type,effective_steps=len(times),start_index=start,sigmas=scheduler.sigmas.detach().cpu().tolist(),
            model_evaluations=0,guidance=guidance,guidance_trace=[])
        if source is not None:receipt['edit_schedule']=edit_schedule
        else:receipt.pop('edit_schedule',None)
        receipt.pop('dpm2',None)
        receipt.pop('style_transfer',None)
        if styler is not None:receipt['style_transfer']=styler.receipt
        receipt.pop('reference_guides',None)
        if guides:receipt['reference_guides']=dict(format='moss-reference-guide-v1',window='inclusive_local_0_1000',history_resets=0,steps=[])
        receipt.pop('vp_sampling',None);receipt.pop('pndm',None)
        if sampler in ('ddim','ddpm'):
            receipt['vp_sampling']=dict(format='moss-vp-flow-v1',coordinate='native_flow_sigma',
                eta=0. if sampler=='ddim' else None,variance_type='fixed_small' if sampler=='ddpm' else None,
                native_euler_equivalent=sampler=='ddim',clip_sample=False,steps=[])
        if sampler=='pndm':
            receipt['pndm']=dict(format='moss-flow-pndm-v1',variant='native-prk4-variable-plms',coordinate='native_flow_sigma',gradient='flow_velocity',steps=[])
        if sampler in ('dpm2','dpm2_a'):
            receipt['dpm2']=dict(format='moss-flow-dpm2-v1',coordinate='native_flow_sigma',
                ancestral_noise_budget='ve_ratio' if sampler=='dpm2_a' else None,steps=[])
    if receipt is not None:receipt['nag']=dict(options=nag,native_sigma_end=cutoff,paired_evaluations=0)
    def predict(latents,time,active,sigma,stage):
        nonlocal evaluations
        nag_active=use_nag and float(sigma)>=cutoff
        nag_kwargs={} if not nag_active else dict(nag=dict(negative=nag_negative,mask=nag_negative_mask,options=pair_options(nag)))
        if negative_attention is not None:nag_kwargs=dict(nag_kwargs,negative_attention=negative_attention)
        @role_argument
        def evaluate(role,skips,forward,paired=False,reference=None,prefixes=None,exact=False,b3_reference=None):
            nonlocal evaluations
            captures=0
            capture_reference=b3_reference or reference
            reference_active=outpaint_reference is not None and capture_reference is not None and outpaint_reference.active(start+index,len(scheduler.timesteps),skips)
            captured_before=0 if outpaint_reference is None else outpaint_reference.record['capture_evaluations']
            if reference_active:
                original_forward=forward
                def forward():
                    return outpaint_reference.predict(original_forward,capture_reference,latents,sigma,index=index,total=len(times),
                        full_index=start+index,full_total=len(scheduler.timesteps),stage=stage,role=role)
            if styler is not None and reference is not None and styler.active(index,len(times)):
                value,captures=styler.predict(forward,reference,index=index,total=len(times),sigma=sigma,role=role,stage=stage,prefixes=prefixes)
                actual=True
            elif reference_active or exact or flatten is not None and flatten.active(index,len(times)):value,actual=forward(),True
            else:value,actual=caches.predict((role,stage,tuple(skips),paired),sigma,forward)
            if outpaint_reference is not None:captures+=outpaint_reference.record['capture_evaluations']-captured_before
            targets=(1 if prefixes is None else len(prefixes)) if actual else 0
            evaluations+=targets+captures
            if receipt is not None and actual:
                for _ in range(targets):record_application(model,receipt.get('global_summary'),control,control_strength)
            if receipt is not None and actual and paired:receipt['nag']['paired_evaluations']+=targets+captures
            return value
        groups=[] if styler is None else styler.groups(index,len(times))
        independent=styler is not None and styler.independent and bool(groups)
        cuts=[count for count,_ in groups] if independent else None
        def regional_forward(side,state,text,text_mask,**kwargs):
            if regional is None or regional.options['region_prompt_method']!='attention':return model(state,time,text,text_mask,**kwargs).sample.float()
            from .regional_attention import scope
            with scope(regional,model,side,index=index,stage=stage,sigma=sigma):return model(state,time,text,text_mask,**kwargs).sample.float()
        def positive_forward():return regional_forward('positive',latents,positive,positive_mask,**control_kwargs,**nag_kwargs)
        def positive_reference(state):return model(state,time,positive,positive_mask,**nag_kwargs).sample.float()
        if independent:
            conditional=evaluate('positive_base',(),positive_forward,nag_active,exact=True,b3_reference=positive_reference)
            styled=evaluate('positive',(),positive_forward,nag_active,reference=positive_reference,prefixes=cuts)
        else:conditional=evaluate('positive',(),positive_forward,nag_active,reference=positive_reference)
        scales,ratios=scales_at(cfg,sigma,guidance,shape[0])
        adaptive=guidance['cfg_schedule_type']=='snr_based' and guidance['cfg_rescale_snr_alpha']>0
        null=None
        if use_negative and (adaptive or any(value!=1 for value in scales)):
            skipped=uncond_skip_layers if active else ()
            null=evaluate('null',skipped,lambda:regional_forward('negative',latents,negative,negative_mask,skip_layers=skipped,**control_kwargs))
            scales,ratios=scales_at(cfg,sigma,guidance,shape[0],conditional,null)
        exact_one=conditional.new_tensor([value==1 for value in scales],dtype=torch.bool).reshape(-1,1,1,1)
        if null is None or all(value==1 for value in scales):prediction=conditional
        elif len(set(scales))==1:prediction=null+scales[0]*(conditional-null)
        else:
            weights=conditional.new_tensor(scales).reshape(-1,1,1,1)
            prediction=torch.where(exact_one,conditional,null+weights*(conditional-null))
        skipped=None;styled_skipped=None
        if slg_layers and slg_scale>0 and active:
            def skip_forward():return regional_forward('positive',latents,positive,positive_mask,skip_layers=slg_layers,**control_kwargs,**nag_kwargs)
            def skip_reference(state):return model(state,time,positive,positive_mask,skip_layers=slg_layers,**nag_kwargs).sample.float()
            if independent:
                skipped=evaluate('slg_base',slg_layers,skip_forward,nag_active,exact=True,b3_reference=skip_reference)
                styled_skipped=evaluate('slg',slg_layers,skip_forward,nag_active,reference=skip_reference,prefixes=cuts)
            else:skipped=evaluate('slg',slg_layers,skip_forward,nag_active,reference=skip_reference)
            if all(value==1 for value in scales):prediction=skipped
            elif any(value==1 for value in scales):
                prediction=torch.where(exact_one,skipped,prediction)
            prediction=prediction+slg_scale*(conditional-skipped)
        if independent:
            from .guidance import style_marginals
            prediction=style_marginals(prediction,conditional,skipped,styled,styled_skipped,groups,scales,slg_scale)
        if not torch.isfinite(prediction).all():raise ValueError('MOSS denoising prediction is nonfinite')
        prediction=clip_prediction(prediction,guidance)
        if regional is not None and regional.options['region_prompt_method']=='cfg':
            from .regional_prompt import compose
            p_context,n_context=regional.contexts(positive,positive_mask,negative,negative_mask)
            if p_context is not None or n_context is not None and null is not None:
                cancel_check()
                previous=evaluations
                rc,rn,rs=conditional,null,skipped
                rst=styled if independent else None
                rss=styled_skipped
                if p_context is not None:
                    rp,rpm=p_context
                    def region_forward():
                        cancel_check()
                        return model(latents,time,rp,rpm,**control_kwargs,**nag_kwargs).sample.float()
                    def region_reference(state):return model(state,time,rp,rpm,**nag_kwargs).sample.float()
                    if independent:
                        rc=evaluate('region_positive_base',(),region_forward,nag_active,exact=True,b3_reference=region_reference)
                        rst=evaluate('region_positive',(),region_forward,nag_active,reference=region_reference,prefixes=cuts)
                    else:rc=evaluate('region_positive',(),region_forward,nag_active,reference=region_reference)
                    if skipped is not None:
                        def region_skip():
                            cancel_check()
                            return model(latents,time,rp,rpm,skip_layers=slg_layers,**control_kwargs,**nag_kwargs).sample.float()
                        def region_skip_reference(state):return model(state,time,rp,rpm,skip_layers=slg_layers,**nag_kwargs).sample.float()
                        if independent:
                            rs=evaluate('region_slg_base',slg_layers,region_skip,nag_active,exact=True,b3_reference=region_skip_reference)
                            rss=evaluate('region_slg',slg_layers,region_skip,nag_active,reference=region_skip_reference,prefixes=cuts)
                        else:rs=evaluate('region_slg',slg_layers,region_skip,nag_active,reference=region_skip_reference)
                if n_context is not None and null is not None:
                    rn_text,rn_mask=n_context
                    uncond_skips=uncond_skip_layers if active else ()
                    def region_null_forward():
                        cancel_check()
                        return model(latents,time,rn_text,rn_mask,skip_layers=uncond_skips,**control_kwargs).sample.float()
                    rn=evaluate('region_null',uncond_skips,region_null_forward)
                region_prediction=compose(rc,rn,rs,scales,slg_scale,styled=rst,styled_skipped=rss,groups=groups)
                prediction=regional.blend(prediction,clip_prediction(region_prediction,guidance),index=index,stage=stage,
                    sigma=sigma,scales=scales,evaluations=evaluations-previous)
            elif not regional.record['applied']:regional.record['reason']='no_effective_conditioning'
        if receipt is not None:
            receipt['guidance_trace'].append(dict(step=index,stage=stage,sigma=float(sigma),scales=scales,snr=ratios,nag_active=nag_active,
                style_guidance=groups if independent else [],style=[] if styler is None else styler.state(index,len(times))))
        if regional is not None and regional.options['region_prompt_method']=='attention' and not regional.record['applied']:
            regional.record['reason']='no_effective_conditioning'
        if commit is not None:prediction=commit.velocity(latents,prediction,sigma,index=index,stage=stage,progress=(start+index)/len(scheduler.timesteps))
        if seam is not None:
            prediction=seam.velocity(latents,prediction,sigma,index=index,stage=stage,progress=(start+index)/len(scheduler.timesteps))
        if outpaint is not None and progress is not None:outpaint.capture(latents,prediction,sigma)
        if boundary is not None:
            dose={} if resampling is None else dict(visit_count=resampling.counts[index])
            prediction=boundary.velocity(latents,prediction,sigma,index=index,stage=stage,**dose)
        if outpaint is not None:prediction=outpaint.velocity(latents,prediction,sigma,index=index,stage=stage,progress=(start+index)/len(scheduler.timesteps),boundary=boundary)
        if not torch.isfinite(prediction).all():
            raise ValueError('MOSS denoising prediction is nonfinite')
        if receipt is not None:receipt['model_evaluations']=evaluations
        return prediction
    try:
        for visit_index,(index,jump) in enumerate(visits):
            cancel_check()
            time=times[index]
            visit_evaluations=evaluations
            if jump:
                low_index=visits[visit_index-1][0]+1
                latents=resampling.jump(latents,sigmas[low_index],sigmas[index],generator=step_generator,
                    visit=visit_index,from_index=low_index,to_index=index)
                scheduler._step_index=None
                scheduler.set_begin_index(start+index)
                solver=make_solver(scheduler,sampler,start+index)
                resampling.record['solver_resets']+=int(solver is not None)
                resampling.record['cache_resets']+=int(caches.restart())
            revision=before_step(index,len(times)) if before_step is not None else None
            if conditioning_at_step is not None:
                rows=conditioning_at_step(index,len(times))
                positive,positive_mask=rows["positive"],rows["positive_mask"]
                negative,negative_mask=rows.get("negative"),rows.get("negative_mask")
                nag_negative,nag_negative_mask=rows.get("nag_negative"),rows.get("nag_negative_mask")
                if negative_attention is not None:
                    negative_attention=dict(negative_attention,negative=rows["routed"],negative_mask=rows["routed_mask"],
                                            null=rows["routed_null"],null_mask=rows["routed_null_mask"])
                if regional is not None:regional.bind(rows)
            if styler is not None:revision=(revision,tuple(style.index for style in styler.active(index,len(times))))
            if outpaint_reference is not None:revision=(revision,outpaint_reference.active(start+index,len(scheduler.timesteps)))
            cache_revision=revision if not guides else (revision,guide_revision)
            caches.step(index,cache_revision if flatten is None else (cache_revision,flatten_revision))
            fraction=(start+index)/len(scheduler.timesteps)
            active=slg_start<=fraction<slg_stop
            prediction=predict(latents,time,active,sigmas[index],"predictor")
            clean=latents-sigmas[index]*prediction
            if sampler=='euler_a':
                fresh=randn_tensor(shape,generator=step_generator,device=device,dtype=torch.float32)
                latents=(1-sigmas[index+1])*clean+sigmas[index+1]*fresh
            elif sampler in ('ddim','ddpm'):
                from .flow_noise import split,vp_alpha
                stage=split(sigmas[index],sigmas[index+1],ancestral=sampler=='ddpm')
                if sampler=='ddim':latents=scheduler.step(prediction,time,latents,return_dict=False)[0].float()
                else:
                    latents=stage.scale*(latents+(stage.down-sigmas[index])*prediction)
                    if stage.noise_sigma>0:
                        fresh=randn_tensor(shape,generator=step_generator,device=device,dtype=torch.float32)
                        latents=latents+stage.noise_sigma*fresh
                if receipt is not None:
                    receipt['vp_sampling']['steps'].append(dict(sigma=float(sigmas[index]),next_sigma=float(sigmas[index+1]),
                        alpha_bar=vp_alpha(sigmas[index]),next_alpha_bar=vp_alpha(sigmas[index+1]),
                        down=stage.down,scale=stage.scale,noise_sigma=stage.noise_sigma))
            elif sampler in ('dpm2','dpm2_a'):
                from .dpm2 import plan
                stage=plan(sigmas[index],sigmas[index+1],ancestral=sampler=='dpm2_a')
                velocity=prediction
                if stage.midpoint is not None:
                    trial=latents+(stage.midpoint-sigmas[index])*prediction
                    if outpaint is None and source is not None and mask is not None:
                        original=(1-stage.midpoint)*source+stage.midpoint*noise
                        pin=mask if boundary is None else boundary.pin_mask(mask,stage.midpoint,index=index,stage='midpoint_pin')
                        trial=trial*pin+original*(1-pin)
                    cancel_check()
                    velocity=predict(trial,time.new_tensor(stage.midpoint*scheduler.config.num_train_timesteps),active,stage.midpoint,'midpoint')
                latents=stage.scale*(latents+(stage.down-sigmas[index])*velocity)
                if stage.noise_sigma>0:
                    fresh=randn_tensor(shape,generator=step_generator,device=device,dtype=torch.float32)
                    latents=latents+stage.noise_sigma*fresh
                if receipt is not None:
                    receipt['dpm2']['steps'].append(dict(sigma=float(sigmas[index]),next_sigma=float(sigmas[index+1]),
                        down=stage.down,midpoint=stage.midpoint,scale=stage.scale,noise_sigma=stage.noise_sigma))
            elif sampler=='heun' and sigmas[index+1]>0:
                delta=sigmas[index+1]-sigmas[index]
                trial=latents+delta*prediction
                if outpaint is None and source is not None and mask is not None:
                    original=(1-sigmas[index+1])*source+sigmas[index+1]*noise
                    pin=mask if boundary is None else boundary.pin_mask(mask,sigmas[index+1],index=index,stage='corrector_pin')
                    trial=trial*pin+original*(1-pin)
                cancel_check()
                corrected=predict(trial,sigmas[index+1]*scheduler.config.num_train_timesteps,active,sigmas[index+1],"corrector")
                latents=latents+delta*(prediction+corrected)*.5
            elif sampler=='heun':latents=latents+(sigmas[index+1]-sigmas[index])*prediction
            elif sampler=='pndm':
                rk_velocity=None
                bootstrap=len(solver.derivatives)<3 and sigmas[index+1]>0
                stage_sigmas=[]
                if bootstrap:
                    delta=sigmas[index+1]-sigmas[index]
                    midpoint=(sigmas[index]+sigmas[index+1])*.5
                    def rk_stage(direction,offset,sigma,role):
                        trial=latents+offset*direction
                        if outpaint is None and source is not None and mask is not None:
                            original=(1-sigma)*source+sigma*noise
                            pin=mask if boundary is None else boundary.pin_mask(mask,sigma,index=index,stage='rk_pin')
                            trial=trial*pin+original*(1-pin)
                        cancel_check()
                        return predict(trial,sigma*scheduler.config.num_train_timesteps,active,sigma,role)
                    k2=rk_stage(prediction,delta*.5,midpoint,'prk2')
                    k3=rk_stage(k2,delta*.5,midpoint,'prk3')
                    k4=rk_stage(k3,delta,sigmas[index+1],'prk4')
                    rk_velocity=(prediction+2*k2+2*k3+k4)/6
                    del k2,k3,k4
                    stage_sigmas=[float(midpoint),float(midpoint),float(sigmas[index+1])]
                latents=solver.step(prediction,time,latents,return_dict=False,rk_velocity=rk_velocity)[0].float()
                if receipt is not None:
                    receipt['pndm']['steps'].append(dict(sigma=float(sigmas[index]),next_sigma=float(sigmas[index+1]),
                        method='prk4' if bootstrap else 'plms',order=4 if bootstrap else len(solver.derivatives),stage_sigmas=stage_sigmas,
                        quadrature_coefficients=solver.last_coefficients,rk_weights=[1/6,1/3,1/3,1/6] if bootstrap else None))
            elif solver is not None:
                kwargs=dict(generator=step_generator) if sampler=='dpmpp_sde' else {}
                latents=solver.step(prediction,time,latents,return_dict=False,**kwargs)[0].float()
                if sampler=='unipc' and start+index==0 and sigmas[index]==1:solver.lower_order_nums=0
            else:latents=scheduler.step(prediction,time,latents,return_dict=False)[0].float()
            if not torch.isfinite(latents).all():raise ValueError('MOSS solver produced nonfinite latents')
            if guides:
                from .reference_guide import blend
                latents,clean,applied=blend(latents,clean,guides,index=index,total=len(times),sigma=sigmas[index+1])
                reset=bool(applied) and solver is not None and bool(sigmas[index+1]>0)
                if applied:guide_revision+=1
                if reset:solver=make_solver(scheduler,sampler,start+index+1)
                if not torch.isfinite(latents).all() or not torch.isfinite(clean).all():raise ValueError('MOSS Reference Guide produced nonfinite latents')
                if receipt is not None:
                    record=receipt['reference_guides'];record['history_resets']+=int(reset)
                    record['steps'].append(dict(index=index,full_index=start+index,next_sigma=float(sigmas[index+1]),
                        progress=1000*index/max(len(times)-1,1),applied=applied,history_reset=reset,cache_revision=guide_revision))
            if flatten is not None and flatten.active(index,len(times)):
                corrected,record=flatten.correct(clean,index,len(times))
                applied=any(item['applied'] for item in record['items'])
                reset=applied and solver is not None and bool(sigmas[index+1]>0)
                if applied:
                    latents=latents+(1-sigmas[index+1])*(corrected-clean)
                    clean=corrected
                    flatten_revision+=1
                if reset:solver=make_solver(scheduler,sampler,start+index+1)
                flatten.record['history_resets']+=int(reset)
                record.update(next_sigma=float(sigmas[index+1]),source_weight=float(1-sigmas[index+1]),
                    history_reset=reset,cache_revision=flatten_revision)
                if not torch.isfinite(latents).all() or not torch.isfinite(clean).all():
                    raise ValueError('MOSS in-loop flatten produced nonfinite latents')
            if source is not None and mask is not None:
                pin=mask if boundary is None else boundary.pin_mask(mask,sigmas[index+1],index=index,stage='post_step_pin' if outpaint is None else 'final_anchor' if visit_index==len(visits)-1 else 'preview_pin')
                if outpaint is None:
                    original=(1-sigmas[index+1])*source+sigmas[index+1]*noise
                    latents=latents*pin+original*(1-pin)
                elif visit_index==len(visits)-1:
                    latents=latents*pin+source*(1-pin)
                clean=clean*pin+source*(1-pin)
            if resampling is not None:resampling.completed(visit_index,index,jump,evaluations-visit_evaluations)
            if progress is not None:
                progress(visit_index+1,len(visits),clean if outpaint is None else outpaint.displayed(clean))
        cancel_check()
        return latents
    finally:
        caches.close(receipt)
        if styler is not None:styler.close()
