"""MOSS native image operations, phase residency and generation metadata."""
import math
import random

import numpy as np
import torch
from PIL import Image, ImageFilter


class MossImageMixin:
    def _install_moss_image(self,result,*,model_id,source_type,source):
        self.moss_image_components=result
        self.is_moss_image_model=True
        self.current_model=model_id
        self.current_attention_type='normal'
        from core.models.moss_image.vae_alignment import latent_geometry
        packed_channels,stride=latent_geometry(result['transformer'])
        self.current_model_info=dict(type='moss_image',model_type='moss_image',source_type=source_type,
            source=source,is_video=False,is_audio=False,is_v_prediction=False,generation_available=True,
            latent_channels=result['vae'].config.latent_channels,vae_type='aligned' if hasattr(result['transformer'],'vae_latent_bridge') else 'flux2',
            provenance=result.get('provenance'),prediction_type='velocity',noise_process='flow',
            main_blocks=len(result['transformer'].layers),
            packed_latent_channels=packed_channels,latent_pixel_stride=stride)
        declared=result.get('codec_identity') or result.get('declared_vae')
        if declared is not None:
            self.current_model_info.update(vae_type=declared.family,vae_hash=declared.latent_hash,
                vae_struct_native=bool(declared.struct_native),vae_identity_native=bool(declared.identity_native))

    def _moss_image_run(self,params,progress_callback=None,step_callback=None,*,init_image=None,mask_image=None):
        from api.error_handlers import ValidationError
        from api.param_defaults import image_defaults_for_arch
        from core.models.moss_image.conditioning import encode_prompts,encode_images,decode_latents
        from core.models.moss_image.options import normalize_options
        from core.models.moss_image.model import MOSSImageScheduler
        from core.models.moss_image.runtime import sample_latents
        defaults=image_defaults_for_arch('moss_image')
        values={**defaults,**params}
        model=self.moss_image_components['transformer']
        options=normalize_options(values['moss_image_options'],depth=len(model.layers))
        if values['sampler']!='euler':raise ValidationError('MOSS currently accepts its native Euler sampler')
        if values['schedule_type']!='uniform':raise ValidationError('MOSS uses its shifted nearest-training-grid schedule')
        if values.get('ref_images'):
            raise ValidationError('MOSS reference generation integration is pending')
        width,height,batch,steps=(values[key] for key in ('width','height','batch_size','steps'))
        from core.models.moss_image.vae_alignment import latent_geometry
        _,stride=latent_geometry(model)
        if any(type(value) is not int or value<1 for value in (width,height,batch,steps)) or width%stride or height%stride:
            raise ValidationError(f'MOSS dimensions/steps/batch must be positive integers; dimensions aligned to {stride}')
        seed=values['seed']
        if type(seed) is not int or not -1<=seed<2**63:raise ValidationError('Invalid MOSS seed')
        if seed==-1:seed=random.SystemRandom().randrange(2**31)
        cfg=values['cfg_scale']
        if isinstance(cfg,bool) or not isinstance(cfg,(int,float)) or not math.isfinite(cfg) or cfg<0:
            raise ValidationError('MOSS guidance must be finite and nonnegative')
        strength=values.get('denoising_strength') if init_image is not None else None
        if init_image is not None:
            if not isinstance(init_image,Image.Image):raise ValidationError('MOSS editing requires a decoded image')
            if not isinstance(strength,(int,float)) or isinstance(strength,bool) or not 0<=strength<=1:
                raise ValidationError('MOSS editing strength must be in [0,1]')
            init_image=init_image.convert('RGB').resize((width,height),Image.Resampling.LANCZOS)
        if mask_image is not None:
            if init_image is None or not isinstance(mask_image,Image.Image):raise ValidationError('MOSS inpaint requires an image/mask pair')
            mask_image=mask_image.convert('L').resize((width,height),Image.Resampling.LANCZOS)
            if values['mask_blur']>0:mask_image=mask_image.filter(ImageFilter.GaussianBlur(values['mask_blur']))
        codec=self.moss_image_components.get('codec_identity') or self.moss_image_components.get('declared_vae')
        params['moss_image_actual']=dict(options=options,sampler='euler',steps=steps,cfg_scale=cfg,
            provenance=self.moss_image_components.get('provenance'),
            codec=codec.facts() if codec is not None else None,batch_seeds=[seed+i for i in range(batch)])
        def cancel():
            if getattr(self,'cancel_requested',False):raise RuntimeError('Generation cancelled by user')
        cancel()
        if init_image is not None and (strength==0 or (mask_image is not None and mask_image.getbbox() is None)):
            return [init_image.copy() for _ in range(batch)],seed,seed
        device=torch.device(self.device)
        components=self.moss_image_components
        te,vae=components['text_encoder'],components['vae']
        from core.models.moss_image.lora import make_session,component
        from core.extensions.lora_manager import lora_manager
        def warn(message,code):
            from api.generation_status import add_warning
            add_warning(message,code=code)
        session=make_session(lora_manager._resolve_lora_path,warn,base_latent=getattr(self,'base_latent_identity',None))
        control=None
        try:
            from core.models.moss_image.topology_adapter import load_session
            load_session(session,values.get('loras'),model,component(model))
            topology=getattr(model,'_residual_unet_spec',None)
            if topology is not None:
                from core.rewiring.spec import digest,preview_native_plan
                try:preview_native_plan(topology,height//stride,width//stride)
                except ValueError as exc:raise ValidationError(str(exc)) from exc
                params['dit_rewiring_actual']=dict(spec=topology,spec_sha256=digest(topology),kv_cache=False)
            else:params.pop('dit_rewiring_actual',None)
            from core.models.moss_image.control_generation import prepare
            try:
                control,control_images,control_metadata=prepare(model,values.get('controlnet_images') or [],values.get('controlnets') or [],
                    height=height,width=width,batch=batch)
            except (ValueError,OSError,RuntimeError) as exc:raise ValidationError(str(exc)) from exc
            if control is not None:params['moss_image_actual']['controls']=control_metadata
            if values['vae_tiling']:vae.enable_tiling()
            else:vae.disable_tiling()
            te_device='cpu' if values['cpu_text_encoding'] else device
            te.to(te_device)
            positive,positive_mask=encode_prompts(te,components['tokenizer'],[values['prompt']]*batch,
                device=te_device,max_sequence_length=options['max_sequence_length'])
            negative,negative_mask=None,None
            if cfg!=1:
                cancel()
                negative,negative_mask=encode_prompts(te,components['tokenizer'],[values['negative_prompt']]*batch,
                    device=te_device,max_sequence_length=options['max_sequence_length'])
            te.to('cpu')
            positive,positive_mask=positive.to(device),positive_mask.to(device)
            if negative is not None:negative,negative_mask=negative.to(device),negative_mask.to(device)
            source,mask=None,None
            if init_image is not None:
                cancel()
                vae.to(device)
                pixels=torch.from_numpy(np.array(init_image,dtype=np.float32)/127.5-1).permute(2,0,1)[None].to(device)
                source=encode_images(vae,pixels,sample=False).repeat(batch,1,1,1)
                vae.to('cpu')
                if mask_image is not None:
                    mask=torch.from_numpy(np.array(mask_image,dtype=np.float32)/255)[None,None]
                    mask=torch.nn.functional.interpolate(mask,size=source.shape[-2:],mode='bilinear',align_corners=False).to(device).repeat(batch,1,1,1)
            cancel()
            model.to(device)
            if control is not None:control.to(device)
            scheduler=MOSSImageScheduler(shift=options['shift'])
            def progress(index,total,clean):
                flat=clean.flatten(2).transpose(1,2)
                if progress_callback is not None:progress_callback(index,total,flat,None,flat)
                if step_callback is not None:step_callback(index,None,flat)
            generators=[torch.Generator('cpu').manual_seed(seed+i) for i in range(batch)]
            def before_step(index,total):
                session.set_step(index,total)
                if control is not None:control.set_step(index,total)
            extra={} if control is None else dict(control=control,control_images=control_images)
            latent=sample_latents(model,scheduler,positive,positive_mask,negative=negative,negative_mask=negative_mask,
                height=height,width=width,steps=steps,cfg=cfg,generator=generators,
                uncond_skip_layers=options['uncond_skip_layers'],slg_layers=options['slg_layers'],
                slg_scale=options['slg_scale'],slg_start=options['slg_start'],slg_stop=options['slg_stop'],
                source=source,strength=strength,mask=mask,progress=progress,cancel_check=cancel,
                before_step=before_step,**extra)
            model.to('cpu')
            cancel()
            vae.to(device)
            with torch.no_grad():decoded=decode_latents(vae,latent).float().clamp(-1,1)
            pixels=((decoded+1)*127.5).round().byte().permute(0,2,3,1).cpu().numpy()
            images=[Image.fromarray(value) for value in pixels]
            if mask_image is not None:images=[Image.composite(image,init_image,mask_image) for image in images]
            return images,seed,seed
        finally:
            session.release()
            if control is not None:control.to('cpu')
            for item in (model,te,vae):item.to('cpu')
            if device.type=='cuda':torch.cuda.empty_cache()

    def _generate_txt2img_moss_image(self,params,progress_callback=None,step_callback=None):
        return self._moss_image_run(params,progress_callback,step_callback)

    def _generate_img2img_moss_image(self,params,init_image,progress_callback=None,step_callback=None):
        return self._moss_image_run(params,progress_callback,step_callback,init_image=init_image)

    def _generate_inpaint_moss_image(self,params,init_image,mask_image,progress_callback=None,step_callback=None):
        return self._moss_image_run(params,progress_callback,step_callback,init_image=init_image,mask_image=mask_image)

    def _generate_outpaint_moss_image(self,params,input_image,progress_callback=None,step_callback=None):
        from api.param_defaults import OUTPAINT_DEFAULTS
        from core.inference.outpaint_utils import build_outpaint_canvas,build_outpaint_mask
        from core.models.moss_image.vae_alignment import latent_geometry
        from core.models.moss_image.residual_unet import spatial_alignment
        model=self.moss_image_components['transformer']
        _,stride=latent_geometry(model)
        ah,aw=spatial_alignment(model)
        canvas,placed,rect=build_outpaint_canvas(input_image,params,align=stride*math.lcm(ah,aw))
        mask=build_outpaint_mask(canvas.size,rect,params.get('mask_blur',OUTPAINT_DEFAULTS['mask_blur']))
        work={**params,'width':canvas.width,'height':canvas.height,'mask_blur':0}
        images,seed,ancestral=self._moss_image_run(work,progress_callback,step_callback,init_image=canvas,mask_image=mask)
        for image in images:image.paste(placed,rect[:2])
        params['moss_image_actual']=work['moss_image_actual']
        if 'dit_rewiring_actual' in work:params['dit_rewiring_actual']=work['dit_rewiring_actual']
        else:params.pop('dit_rewiring_actual',None)
        return images,seed,ancestral
