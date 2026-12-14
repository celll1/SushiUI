"""MOSS native image operations, phase residency and generation metadata."""

from core.inference.cancellation import GenerationCancelled
import math
import random

import numpy as np
import torch
from PIL import Image, ImageFilter
from core.attention.sparse import sparse_generation
from core.models.moss_image.performance import generation_profile,phase,watch,timed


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

    @sparse_generation
    @generation_profile
    def _moss_image_run(self,params,progress_callback=None,step_callback=None,*,init_image=None,mask_image=None):
        from core.models.moss_image.generation_residency import GenerationResidency,evict
        residency=None
        try:
            try:residency=GenerationResidency(self,params)
            except ValueError as error:
                from api.error_handlers import ValidationError
                raise ValidationError(str(error)) from error
            result=self._moss_image_run_impl(params,progress_callback,step_callback,
                init_image=init_image,mask_image=mask_image,residency=residency)
            residency.finish(True)
            return result
        except BaseException as error:
            try:
                if residency is not None:residency.finish(False)
                else:evict(self)
            except Exception as cleanup_error:error.add_note(str(cleanup_error))
            raise
        finally:
            if torch.device(self.device).type=='cuda':torch.cuda.empty_cache()

    def _moss_image_run_impl(self,params,progress_callback=None,step_callback=None,*,init_image=None,mask_image=None,residency):
        from api.error_handlers import ValidationError
        from api.param_defaults import image_defaults_for_arch
        from core.models.moss_image.conditioning import encode_images,decode_latents
        from core.models.moss_image.options import normalize_options
        from core.models.moss_image.model import MOSSImageScheduler
        from core.models.moss_image.runtime import sample_latents
        defaults=image_defaults_for_arch('moss_image')
        for key in ('vision_encoder_name','vision_encoder_hash'):params.pop(key,None)
        values={**defaults,**params}
        from core.models.moss_image.generation_tiling import normalize as tiling_settings,describe as describe_tiling,GenerationTiling
        try:tile_options=tiling_settings(values)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.postprocessing import validate_strength,validate_drift,measure_dc_bias,to_uint8
        try:
            flatten=validate_strength(values['color_flatten_strength'])
            drift=validate_drift(values['vae_drift_correction'])
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.boundary_relaxation import settings as boundary_settings,describe as describe_boundary,BoundaryRelaxation
        try:boundary_options=boundary_settings(values)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.seam_structure import settings as seam_settings,describe as describe_seam,SeamStructure
        try:seam_options=seam_settings(values)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.regional_prompt import settings as region_settings,requested as region_requested,describe as describe_region,RegionalPrompt
        try:region_options=region_settings(values)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.inloop_flatten import settings as flatten_settings,describe as describe_inloop,InLoopFlatten
        try:inloop=flatten_settings(values)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.generation_compile import enabled as compile_enabled,describe as describe_compile,GenerationCompile
        try:use_compile=compile_enabled(values)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.inpaint_fill import normalize as normalize_fill,describe as describe_fill,prepare as prepare_fill
        try:fill_options=normalize_fill(values)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.reference_guide import partition_entries,describe as describe_guide
        try:control_records,control_configs,guide_configs=partition_entries(values.get('controlnets'),values.get('controlnet_images'),allow_styles=True)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        model=self.moss_image_components['transformer']
        from core.models.moss_image.attention import install_attention
        try:backend=install_attention(model,values['attention_type'],training=False)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        self.current_attention_type=backend
        from core.models.moss_image.style_generation import normalize as normalize_styles,describe as describe_styles
        try:
            style_entries=normalize_styles(values.get('style_transfers') or ([values['style_transfer']] if values.get('style_transfer') else []),model,values.get('controlnets'))
            if style_entries and getattr(model,'_block_operators',None):raise ValueError('MOSS spatial operators do not support reference-style injection')
            if style_entries and backend!='native':raise ValueError('MOSS Style Transfer currently requires normal native attention')
            if style_entries and values.get('style_combine_mode') not in (None,'stack','common_concept'):
                raise ValueError('MOSS style combine mode must be stack or common_concept')
        except (ValueError,TypeError,OverflowError) as exc:raise ValidationError(str(exc)) from exc
        try:options=normalize_options(values['moss_image_options'],depth=len(model.layers))
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.inference_cache import normalize as normalize_caches
        try:cache_options=normalize_caches(values,depth=len(model.layers))
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.sampling import validate_sampling,STOCHASTIC
        try:validate_sampling(values['sampler'],values['schedule_type'])
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.guidance import normalize_guidance,needs_negative
        try:guidance=normalize_guidance(values)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.nag import normalize_nag,enabled as nag_enabled,native_cutoff
        try:nag=normalize_nag(values)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        references=[];reference_metadata=None;reference_processor=None;external_vision=None
        if values.get('ref_images'):
            from core.models.moss_image.reference_processor import load as load_reference_processor,snapshot_images
            try:
                references,reference_metadata=snapshot_images(values['ref_images'])
                from core.models.moss_image.external_selection import select
                external_vision,processor_receipt,external_selection=select(self,values,control_records)
                if external_vision is None:
                    reference_processor,processor_receipt=load_reference_processor(self.moss_image_components)
            except (ValueError,OSError,TypeError) as exc:raise ValidationError(str(exc)) from exc
        width,height,batch,steps=(values[key] for key in ('width','height','batch_size','steps'))
        from core.models.moss_image.vae_alignment import latent_geometry
        _,stride=latent_geometry(model)
        if any(type(value) is not int or value<1 for value in (width,height,batch,steps)) or width%stride or height%stride:
            raise ValidationError(f'MOSS dimensions/steps/batch must be positive integers; dimensions aligned to {stride}')
        pair=getattr(model,'vae_latent_bridge',None)
        if pair is None or pair.declaration.get('channel_io')=='target_channels_v1':
            from core.models.moss_image.spatial_operators import validate_grid
            try:validate_grid(model,height//stride,width//stride)
            except ValueError as exc:raise ValidationError(str(exc)) from exc
        seed=values['seed']
        if type(seed) is not int or not -1<=seed<2**63:raise ValidationError('Invalid MOSS seed')
        if seed==-1:seed=random.SystemRandom().randrange(2**31)
        ancestral=values['ancestral_seed']
        requested_ancestral=ancestral
        if type(ancestral) is not int or not -1<=ancestral<2**63:raise ValidationError('Invalid MOSS ancestral seed')
        ancestral=(random.SystemRandom().randrange(2**31) if ancestral==-1 else ancestral) if values['sampler'] in STOCHASTIC else seed
        if max(seed,ancestral)+batch-1>=2**63:raise ValidationError('MOSS batch seeds exceed signed 63-bit range')
        cfg=values['cfg_scale']
        if isinstance(cfg,bool) or not isinstance(cfg,(int,float)) or not math.isfinite(cfg) or cfg<0:
            raise ValidationError('MOSS guidance must be finite and nonnegative')
        strength=values.get('denoising_strength') if init_image is not None else None
        from core.models.moss_image.sampling import fixed_steps_option
        try:fix_steps=fixed_steps_option(values['img2img_fix_steps'])
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        input_preparation=None
        from core.models.moss_image.edit_input import validate as validate_resize,FILTERS,latent_resize
        if init_image is not None:
            if not isinstance(init_image,Image.Image):raise ValidationError('MOSS editing requires a decoded image')
            if not isinstance(strength,(int,float)) or isinstance(strength,bool) or not 0<=strength<=1:
                raise ValidationError('MOSS editing strength must be in [0,1]')
            try:validate_resize(values['resize_mode'],values['resampling_method'])
            except ValueError as exc:raise ValidationError(str(exc)) from exc
            input_preparation=dict(resize_mode=values['resize_mode'],resampling_method=values['resampling_method'],
                source_size=list(init_image.size),target_size=[width,height],encoder_size=None,vae_roundtrip=False)
            init_image=init_image.convert('RGB')
            if values['resize_mode']=='image':init_image=init_image.resize((width,height),FILTERS[values['resampling_method']])
        if mask_image is not None:
            if init_image is None or not isinstance(mask_image,Image.Image):raise ValidationError('MOSS inpaint requires an image/mask pair')
            mask_image=mask_image.convert('L').resize((width,height),FILTERS[values['resampling_method']])
            if values['mask_blur']>0:mask_image=mask_image.filter(ImageFilter.GaussianBlur(values['mask_blur']))
        from core.models.moss_image.execution import receipt as execution_receipt
        codec=self.moss_image_components.get('codec_identity') or self.moss_image_components.get('declared_vae')
        pair=getattr(model,'vae_latent_bridge',None)
        layout=None if pair is None else dict(format=pair.declaration.get('channel_io','legacy'),
            vae_channels=pair.declaration['new_channels'],backbone_channels=model.config.latent_channels//4,
            packed_channels=model.config.latent_channels,vae_scale_factor=pair.declaration['new_scale'],
            dit_pixel_stride=pair.declaration['new_scale']*2)
        if pair is not None and pair.declaration.get('output_prediction')=='sample_v1':
            layout.update(output_prediction='sample_v1',loss_target='sample',sampler_prediction='eps_minus_x0')
        from core.models.components.native_codec_io import declaration as native_declaration
        native=native_declaration(model)
        if native is not None:
            layout=dict(format='plain_native_v1',vae_channels=native['channels'],
                backbone_channels=model.config.latent_channels//4,packed_channels=model.config.latent_channels,
                vae_scale_factor=native['scale'],dit_pixel_stride=native['scale']*2)
        params['moss_image_actual']=dict(styles=describe_styles(style_entries),reference_guides=[describe_guide(config) for config in guide_configs],options=options,sampler=values['sampler'],schedule_type=values['schedule_type'],steps=steps,cfg_scale=cfg,attention_backend_requested=values['attention_type'],
            provenance=self.moss_image_components.get('provenance'),block_operators=getattr(model,'_block_operators',[]),checkpoint_execution=execution_receipt(model),
            codec=codec.facts() if codec is not None else None,codec_layout=layout,batch_seeds=[seed+i for i in range(batch)],
            ancestral_seeds=[ancestral+i for i in range(batch)],sampling=dict(effective_steps=0,model_evaluations=0,guidance=guidance,guidance_trace=[],nag=dict(options=nag,native_sigma_end=native_cutoff(nag),paired_evaluations=0)))
        from core.models.moss_image.vae_override import receipt as vae_override_receipt
        params['moss_image_actual']['vae_override']=vae_override_receipt(self,params)
        from core.models.moss_image.runtime_quantization import describe as describe_runtime_quantization
        params['moss_image_actual']['runtime_quantization']=describe_runtime_quantization(self.moss_image_components,values)
        params['moss_image_actual']['keep_hot']=residency.record
        params['moss_image_actual']['vae_tiling']=describe_tiling(tile_options)
        from core.models.moss_image.text_override import receipt as text_override_receipt
        params['moss_image_actual']['text_encoder_override']=text_override_receipt(self,params)
        if input_preparation is not None:params['moss_image_actual']['input_preparation']=input_preparation
        if init_image is not None:params['moss_image_actual']['sampling']['edit_schedule']=dict(fix_steps=fix_steps,
            applied=False,requested_steps=steps,effective_steps=0,grid_scope='passthrough')
        params['moss_image_actual']['postprocessing']=dict(color_flatten=dict(strength=flatten,applied=False))
        params['moss_image_actual']['postprocessing']['flatten_in_loop']=describe_inloop(inloop)
        params['moss_image_actual']['inpaint_fill']=describe_fill(fill_options,mask_image is not None)
        params['moss_image_actual']['torch_compile']=describe_compile(use_compile)
        params['moss_image_actual']['regional_prompt']=describe_region(region_options,mask_image is not None)
        params['moss_image_actual']['seam_structure']=describe_seam(seam_options,mask_image is not None)
        outpaint_options=values.get('_moss_outpaint_reconcile')
        hf=None
        resampling=None
        if values.get('_moss_outpaint_resample') is not None:
            from core.models.moss_image.outpaint_resampling import Resampling,describe as describe_resampling
            record=describe_resampling(values['_moss_outpaint_resample'])
            params['moss_image_actual']['outpaint_resampling']=record
            resampling=Resampling(values['_moss_outpaint_resample'],record)
        reference_options=values.get('_moss_outpaint_reference')
        if reference_options is not None:
            from core.models.moss_image.outpaint_reference import describe as describe_reference
            params['moss_image_actual']['outpaint_reference']=describe_reference(reference_options)
        commit_options=values.get('_moss_outpaint_commit')
        if commit_options is not None:
            from core.models.moss_image.commit_front import describe as describe_commit
            params['moss_image_actual']['commit_front']=describe_commit(commit_options)
        continuity_options=values.get('_moss_outpaint_continuity')
        if continuity_options is not None:
            from core.models.moss_image.outpaint_continuity import describe as describe_continuity
            params['moss_image_actual']['outpaint_continuity']=describe_continuity(continuity_options)
        if outpaint_options is not None:
            from core.models.moss_image.outpaint_reconciliation import describe as describe_outpaint
            params['moss_image_actual']['outpaint_reconciliation']=describe_outpaint(outpaint_options)
        params['moss_image_actual']['boundary_relaxation']=describe_boundary(boundary_options,mask_image is not None)
        region_active=mask_image is not None and region_requested(region_options)
        from core.inference.negative_attention import routing_alpha,routing_enabled
        try:
            routing=routing_enabled(values)
            routing_alpha_value=routing_alpha(values) if routing else 0.
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        routed_negative=values['negative_prompt'] if routing and routing_alpha_value>0 and values['negative_prompt'].strip() else None
        if routed_negative is not None:
            conflicts=[name for name,active in (('NAG',nag_enabled(nag)),('style transfer',bool(style_entries)),
                ('attention-method regional prompts',region_active and region_options['region_prompt_method']=='attention'),
                ('outpaint known-image reference',reference_options is not None and reference_options['outpaint_reference_strength']>0),
                ('spatial operators or residual U-Net topology',bool(getattr(model,'_block_operators',None))
                 or getattr(model,'_residual_unet_spec',None) is not None)) if active]
            if conflicts:
                raise ValidationError('MOSS negative attention routing cannot be combined with '+', '.join(conflicts))
        drift_record=dict(enabled=drift,applied=False,reference_decodes=0,rgb_bias=None,
            input_basis='prepared_target_rgb',units='rgb_0_1',reason='disabled' if not drift else 'no_source' if init_image is None else 'no_generated_decode')
        params['moss_image_actual']['postprocessing']['vae_drift_correction']=drift_record
        dc_bias=None
        reference_key='external_references' if external_vision is not None else 'native_references'
        if references:
            params['moss_image_actual'][reference_key]=dict(format=processor_receipt['format'] if external_vision is not None else 'qwen-native-images-v1',
                branches=['positive'],encoded=False,images=reference_metadata,processor=processor_receipt)
            if external_vision is not None:params['moss_image_actual'][reference_key]['selection']=external_selection
        def cancel():
            if getattr(self,'cancel_requested',False):raise GenerationCancelled('Generation cancelled by user')
        cancel()
        passthrough=init_image is not None and (strength==0 or (mask_image is not None and mask_image.getbbox() is None))
        if passthrough and values['resize_mode']=='image':
            return [init_image.copy() for _ in range(batch)],seed,ancestral
        from core.models.moss_image.sampling import prepare_edit_schedule
        scheduler=MOSSImageScheduler(shift=options['shift'])
        total=0
        if not passthrough:
            try:start,_=prepare_edit_schedule(scheduler,steps,'cpu',values['schedule_type'],
                strength=None if init_image is None else strength,fix_steps=fix_steps)
            except ValueError as exc:raise ValidationError(str(exc)) from exc
            total=len(scheduler.timesteps)-start
        if resampling is not None and total:
            visits=resampling.prepare(total)
            if len(visits)>total and values['sampler'] not in STOCHASTIC:
                ancestral=random.SystemRandom().randrange(2**31) if requested_ancestral==-1 else requested_ancestral
                if ancestral+batch-1>=2**63:raise ValidationError('MOSS batch ancestral seeds exceed signed 63-bit range')
                params['moss_image_actual']['ancestral_seeds']=[ancestral+i for i in range(batch)]
        device=torch.device(self.device)
        components=self.moss_image_components
        te,vae=components['text_encoder'],components['vae']
        watch(model,'dit.forward')
        watch(te,'text.forward')
        from core.models.moss_image.lora import make_session,component
        from core.extensions.lora_manager import lora_manager
        def warn(message,code):
            from api.generation_status import add_warning
            add_warning(message,code=code)
        if not passthrough and cache_options['fbcache_enable'] and not cache_options['spectrum_enable'] and cache_options['fbcache_threshold']>0:
            warn('MOSS FBCache is experimental: threshold 0.12 with 2 warmup steps collapsed the tested 50-step SFT image; validate quality before use. Other settings are not calibrated.','moss_fbcache_quality_unverified')
        if not passthrough:
            topology=getattr(model,'_residual_unet_spec',None)
            if topology is not None:
                from core.rewiring.spec import preview_native_plan
                try:preview_native_plan(topology,height//stride,width//stride)
                except ValueError as exc:raise ValidationError(str(exc)) from exc
            from core.models.moss_image.runtime_quantization import apply as apply_runtime_quantization
            params['moss_image_actual']['runtime_quantization']=apply_runtime_quantization(self,values,
                warn=warn,cancel=cancel,progress=progress_callback)
        session=make_session(lora_manager._resolve_lora_path,warn,base_latent=getattr(self,'base_latent_identity',None))
        control=None
        conductor=None
        compiler=None
        tiling=None
        fuser=None
        from core.models.moss_image.block_offload import generation_swap_settings,setup_generation_block_swap
        try:swap_settings=generation_swap_settings(model,values,device)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        params['moss_image_actual']['block_swap']=dict(enabled=False,blocks_to_swap=0)
        def finish_compile():
            nonlocal compiler
            if compiler is not None:
                compiler.close()
                compiler=None
        def finish_fuse():
            nonlocal fuser
            if fuser is not None:
                fuser.close()
                fuser=None
        def finish_swap():
            nonlocal conductor
            if conductor is not None:
                from dataclasses import asdict
                stats=conductor.get_memory_stats()
                params['moss_image_actual']['block_swap']=dict(enabled=True,
                    blocks_to_swap=stats['blocks_to_swap'],ring_size=stats['ring_size'],
                    use_pinned_memory=swap_settings['use_pinned_memory'],transfers=asdict(stats['transfers']),
                    cpu_master_bytes=sum(value.numel()*value.element_size() for planes in conductor.store.masters.values() for value in planes.values()),
                    pinned_host_bytes=sum(value.numel()*value.element_size() for planes in conductor.store.masters.values() for value in planes.values() if value.is_pinned()))
                conductor.cleanup()
                conductor=None
        modes=[(module,module.training) for module in model.modules()]
        def restore_modes():
            for module,training in modes:module.training=training
        try:
            from core.models.moss_image.topology_adapter import load_session
            from core.models.moss_image.text_adapters import component as text_component
            from core.models.moss_image.control_text import generation_configs
            try:loras,automatic=generation_configs(control_records,values.get('loras'),lora_manager._resolve_lora_path)
            except (ValueError,OSError,RuntimeError) as exc:raise ValidationError(str(exc)) from exc
            params['moss_image_actual']['control_text_adapters']=automatic
            adapter_files=load_session(session,loras,model,component(model),[text_component(te)])
            model.eval()
            params['moss_image_actual']['adapter_materialization']=list(getattr(session,'_moss_materialization_receipts',[]))
            if getattr(session,'_moss_visual_receipts',None):params['moss_image_actual']['visual_adapters']=list(session._moss_visual_receipts)
            topology=getattr(model,'_residual_unet_spec',None)
            if topology is not None:
                from core.rewiring.spec import digest,preview_native_plan
                try:preview_native_plan(topology,height//stride,width//stride)
                except ValueError as exc:raise ValidationError(str(exc)) from exc
                params['dit_rewiring_actual']=dict(spec=topology,spec_sha256=digest(topology),kv_cache=False)
            else:params.pop('dit_rewiring_actual',None)
            from core.models.moss_image.control_generation import prepare
            try:
                control,control_images,control_metadata=prepare(model,control_records,control_configs,
                    height=height,width=width,batch=batch)
            except (ValueError,OSError,RuntimeError) as exc:raise ValidationError(str(exc)) from exc
            if control is not None:
                from core.models.moss_image.fp8_control import install_generation
                try:
                    from core.models.moss_image.convrot_control import install_generation as install_convrot
                    install_convrot(session,adapter_files,model,control,component(model),control_metadata)
                    install_generation(session,adapter_files,model,control,component(model),control_metadata)
                except (ValueError,OSError,RuntimeError) as exc:raise ValidationError(str(exc)) from exc
                params['moss_image_actual']['controls']=control_metadata
            if references:
                from core.models.moss_image.reference_training import read_conditioning as read_references,validate_generation
                recipes=[self.moss_image_components.get('reference_training_recipe')]
                recipes.extend(read_references(file.metadata) for file in adapter_files if file.strength and (file.apply_to_unet or file.apply_to_text_encoder))
                recipes.extend(row.get('reference_training') for row in control_metadata if row.get('strength'))
                try:validate_generation(recipes,processor_receipt)
                except ValueError as exc:raise ValidationError(str(exc)) from exc
            residency.admit(streaming=swap_settings is not None,control=control is not None,
                adapted=any(file.strength and (file.apply_to_unet or file.apply_to_text_encoder) for file in adapter_files))
            try:tiling=GenerationTiling(self,vae,tile_options,params['moss_image_actual']['vae_tiling'])
            except ValueError as exc:raise ValidationError(str(exc)) from exc
            if init_image is not None and values['resize_mode']=='latent':
                cancel()
                residency.stage('vae',device)
                try:init_image,encoder_size=latent_resize(init_image,vae,(width,height),values['resampling_method'],device)
                except ValueError as exc:raise ValidationError(str(exc)) from exc
                input_preparation.update(encoder_size=encoder_size,vae_roundtrip=True,interpolation_domain='raw_codec')
                residency.park('vae')
                cancel()
                if passthrough:return [init_image.copy() for _ in range(batch)],seed,ancestral
            te_device='cpu' if values['cpu_text_encoding'] else device
            from core.models.moss_image.conditioning_timeline import ConditioningTimeline
            prompts={'positive':[values['prompt']]*batch}
            if needs_negative(cfg,guidance):prompts['negative']=[''if routing else values['negative_prompt']]*batch
            if routed_negative is not None:
                prompts['routed']=[routed_negative]*batch
                prompts['routed_null']=['']*batch
            if nag_enabled(nag):prompts['nag_negative']=[nag['nag_negative_prompt'] or values['negative_prompt']]*batch
            if region_active:
                if region_options['region_prompt'].strip():prompts['region_positive']=[region_options['region_prompt']]*batch
                if region_options['region_negative_prompt'].strip() and needs_negative(cfg,guidance):
                    prompts['region_negative']=[region_options['region_negative_prompt']]*batch
            reference_args={} if not references else dict(references={'positive':[references for _ in range(batch)]},
                **(dict(vision_encoder=external_vision) if external_vision is not None else dict(processor=reference_processor)))
            try:
                conditioning=ConditioningTimeline(session,te,components['tokenizer'],prompts,steps=total,
                    te_device=te_device,device=device,max_sequence_length=options['max_sequence_length'],cancel=cancel,residency=residency,**reference_args)
            except ValueError as exc:raise ValidationError(str(exc)) from exc
            params['moss_image_actual']['text_conditioning']=conditioning.receipt()
            if references:
                params['moss_image_actual'][reference_key]['encoded']=True
                if external_vision is not None:
                    params.update(vision_encoder_name=processor_receipt['source_name'],vision_encoder_hash=processor_receipt['state_sha256'])
            rows=conditioning(0,total)
            positive,positive_mask=rows['positive'],rows['positive_mask']
            negative,negative_mask=rows.get('negative'),rows.get('negative_mask')
            nag_negative,nag_negative_mask=rows.get('nag_negative'),rows.get('nag_negative_mask')
            negative_attention=None if routed_negative is None else dict(alpha=routing_alpha_value,
                negative=rows['routed'],negative_mask=rows['routed_mask'],null=rows['routed_null'],null_mask=rows['routed_null_mask'])
            source,mask,initial_source=None,None,None
            regional=None
            seam=None
            boundary=None
            continuity=None
            commit=None
            reference_attention=None
            guides=()
            if guide_configs:
                from core.models.moss_image.reference_guide import prepare as prepare_guides
                from core.models.moss_image.vae_alignment import latent_geometry
                guide_channels,guide_stride=latent_geometry(model)
                if any(config.strength for config in guide_configs):residency.stage('vae',device)
                guides,guide_metadata=prepare_guides(vae,guide_configs,width=width,height=height,batch=batch,seed=seed,
                    channels=guide_channels,stride=guide_stride,device=device,cancel=cancel)
                params['moss_image_actual']['reference_guides']=guide_metadata
                residency.park('vae')
            styles=()
            if style_entries:
                from core.models.moss_image.style_generation import prepare_styles
                from core.models.moss_image.vae_alignment import latent_geometry
                style_channels,style_stride=latent_geometry(model)
                if any(cfg.ref_k_strength or cfg.adain_strength for _,cfg in style_entries):residency.stage('vae',device)
                styles,style_metadata=prepare_styles(vae,style_entries,width=width,height=height,batch=batch,seed=seed,
                    channels=style_channels,stride=style_stride,device=device,cancel=cancel)
                params['moss_image_actual']['styles']=style_metadata
                residency.park('vae')
            if init_image is not None:
                cancel()
                residency.stage('vae',device)
                pixels=torch.from_numpy(np.array(init_image,dtype=np.float32)/127.5-1).permute(2,0,1)[None].to(device)
                source=encode_images(vae,pixels,sample=False)
                hf_requested=outpaint_options is not None and outpaint_options['outpaint_preserve_mode']=='vae_reconstruct_hf'
                if drift or hf_requested:
                    cancel();reference=None
                    try:
                        with torch.no_grad():reference=decode_latents(vae,source)
                    except Exception:
                        if drift:raise
                        warn('MOSS outpaint HF reference decode failed; using uniform VAE reconstruction','outpaint_hf_reference_failed')
                    if drift:
                        drift_record['reference_decodes']=1
                        dc_bias=measure_dc_bias(reference,pixels)
                        drift_record.update(rgb_bias=dc_bias.flatten().detach().cpu().tolist(),reason='measured')
                    if hf_requested:
                        from core.models.moss_image.outpaint_reconciliation import HighFrequency
                        record=params['moss_image_actual']['outpaint_reconciliation'];record['hf'].update(reference_decodes=int(reference is not None),shared_with_drift=drift)
                        if reference is not None:
                            try:hf=HighFrequency(pixels,reference,values['_moss_outpaint_rect'],flatten,dc_bias,record['hf'])
                            except ValueError:
                                warn('MOSS outpaint HF reference geometry is invalid; using uniform VAE reconstruction','outpaint_hf_reference_invalid')
                        if hf is None:record['hf']['reason']='reference_unavailable';record['effective_preserve_mode']='vae_reconstruct'
                    del reference
                    cancel()
                source=source.repeat(batch,1,1,1)
                if mask_image is not None:
                    mask=torch.from_numpy(np.array(mask_image,dtype=np.float32)/255)[None,None]
                    mask=torch.nn.functional.interpolate(mask,size=source.shape[-2:],mode='bilinear',align_corners=False).to(device).repeat(batch,1,1,1)
                    if seam_options['seam_structure_strength']>0 and not passthrough:
                        seam=SeamStructure(seam_options,source,mask.clone(),params['moss_image_actual']['seam_structure'],cancel=cancel)
                    if region_active:
                        regional=RegionalPrompt(region_options,mask.clone(),params['moss_image_actual']['regional_prompt'])
                        regional.bind(rows)
                    if boundary_options['boundary_relax_strength']>0 and not passthrough:
                        boundary=BoundaryRelaxation(boundary_options,source,mask,params['moss_image_actual']['boundary_relaxation'],
                            outpaint=bool(values.get('_moss_outpaint_bdr')),paste=values.get('_moss_boundary_paste'),cancel=cancel)
                    if reference_options is not None and reference_options['outpaint_reference_strength']>0 and not passthrough:
                        from core.models.moss_image.outpaint_reference import OutpaintReference
                        reference_attention=OutpaintReference(reference_options,model,source,mask,params['moss_image_actual']['outpaint_reference'],cancel=cancel)
                    if commit_options is not None and commit_options['outpaint_commit_strength']>0 and not passthrough:
                        from core.models.moss_image.commit_front import CommitFront
                        commit=CommitFront(commit_options,source,mask,params['moss_image_actual']['commit_front'],cancel=cancel)
                    if continuity_options is not None and not passthrough:
                        from core.models.moss_image.outpaint_continuity import OutpaintContinuity
                        continuity=OutpaintContinuity(continuity_options,source,mask,params['moss_image_actual']['outpaint_continuity'],cancel=cancel)
                    if values.get('_moss_outpaint_pin_relax') is not None:
                        from core.models.moss_image.control_outpaint import relax_pin_mask
                        mask=relax_pin_mask(mask,source,values['_moss_outpaint_pin_relax'],(width,height))
                        params['moss_image_actual']['outpaint_pin_relax_applied']=True
                    try:initial_source,fill_receipt=prepare_fill(vae,pixels,source,mask,fill_options,
                        sigma=float(scheduler.sigmas[start]),seed=seed,cancel=cancel)
                    except ValueError as exc:raise ValidationError(str(exc)) from exc
                    params['moss_image_actual']['inpaint_fill']=fill_receipt
                residency.park('vae')
            cancel()
            conductor=setup_generation_block_swap(model,swap_settings,device)
            if conductor is None:residency.stage('transformer',device)
            if control is not None:control.to(device)
            from core.models.moss_image.generation_qkv import GenerationQKV,describe as describe_qkv
            params['moss_image_actual']['qkv_fusion']=describe_qkv(options['fuse_qkv'])
            fuser=GenerationQKV(model,params['moss_image_actual']['qkv_fusion'],device=device,
                blocked='adapters_or_control' if adapter_files or control is not None else 'block_swap' if conductor is not None else 'compile' if use_compile else None)
            if use_compile:compiler=GenerationCompile(model,params['moss_image_actual']['torch_compile'],warn)
            @timed('progress.callback',cuda=False)
            def progress(index,total,clean):
                flat=clean.flatten(2).transpose(1,2)
                if progress_callback is not None:progress_callback(index,total,flat,None,flat)
                if step_callback is not None:step_callback(index,None,flat)
            generators=[torch.Generator('cpu').manual_seed(seed+i) for i in range(batch)]
            def before_step(index,total):
                session.set_step(index,total)
                if control is not None:control.set_step(index,total)
                return (session.execution_signature(),() if control is None else control.execution_signature())
            extra={} if control is None else dict(control=control,control_images=control_images)
            flattener=InLoopFlatten(vae,device,cancel,warn,params['moss_image_actual']['postprocessing']['flatten_in_loop']) if inloop['enabled'] else None
            latent=sample_latents(model,scheduler,positive,positive_mask,negative=negative,negative_mask=negative_mask,
                cache_params=cache_options,sampler=values['sampler'],schedule_type=values['schedule_type'],guidance=guidance,nag=nag,nag_negative=nag_negative,nag_negative_mask=nag_negative_mask,
                ancestral_generator=[torch.Generator('cpu').manual_seed(ancestral+i) for i in range(batch)],receipt=params['moss_image_actual']['sampling'],
                height=height,width=width,steps=steps,cfg=cfg,generator=generators,
                uncond_skip_layers=options['uncond_skip_layers'],slg_layers=options['slg_layers'],
                slg_scale=options['slg_scale'],slg_start=options['slg_start'],slg_stop=options['slg_stop'],
                source=source,strength=strength,mask=mask,initial_source=initial_source,regional=regional,seam=seam,boundary=boundary,outpaint=continuity,resampling=resampling,commit=commit,outpaint_reference=reference_attention,flatten=flattener,fix_steps=fix_steps,progress=progress if progress_callback is not None or step_callback is not None else None,cancel_check=cancel,reference_guides=guides,styles=styles,style_combine_mode=values.get('style_combine_mode'),
                before_step=before_step,conditioning_at_step=conditioning,negative_attention=negative_attention,**extra)
            if boundary is not None and boundary.record['applied']:
                warn('MOSS boundary relaxation is experimental; width counts active packed latent cells','boundary_relax_active')
            finish_compile()
            finish_fuse()
            finish_swap()
            residency.park('transformer')
            cancel()
            residency.stage('vae',device)
            with phase('vae.final_decode'),torch.no_grad():
                decoded=decode_latents(vae,latent).float().clamp(-1,1)
            with phase('postprocess',cuda=False):
                pixels=to_uint8(decoded,flatten,dc_bias) if hf is None else hf.to_uint8(decoded)
            if dc_bias is not None:drift_record.update(applied=True,reason='applied')
            params['moss_image_actual']['postprocessing']['color_flatten']['applied']=bool(flatten)
            images=[Image.fromarray(value) for value in pixels]
            if outpaint_options is not None:
                from core.models.moss_image.outpaint_reconciliation import raw_canvas
                images=[raw_canvas(image,init_image,mask_image,values['_moss_outpaint_rect'],outpaint_options['outpaint_preserve_mode']) for image in images]
                if boundary is not None:params['_moss_outpaint_bdr_masks']=[boundary.pixel_mask(mask_image,index) for index in range(len(images))]
            elif mask_image is not None:images=[Image.composite(image,init_image,mask_image if boundary is None else boundary.pixel_mask(mask_image,index)) for index,image in enumerate(images)]
            return images,seed,ancestral
        finally:
            cleanup=[finish_compile,finish_fuse,finish_swap,session.release]
            if tiling is not None:cleanup.append(tiling.close)
            if control is not None:cleanup.append(lambda:control.to('cpu'))
            if external_vision is not None:cleanup.append(lambda:external_vision.to('cpu'))
            cleanup.append(restore_modes)
            failures=[]
            for operation in cleanup:
                try:
                    with phase('cleanup'):operation()
                except Exception as exc:failures.append(exc)
            if failures:raise RuntimeError('MOSS generation cleanup failed') from failures[0]

    def _generate_txt2img_moss_image(self,params,progress_callback=None,step_callback=None):
        return self._moss_image_run(params,progress_callback,step_callback)

    def _generate_img2img_moss_image(self,params,init_image,progress_callback=None,step_callback=None):
        return self._moss_image_run(params,progress_callback,step_callback,init_image=init_image)

    def _generate_inpaint_moss_image(self,params,init_image,mask_image,progress_callback=None,step_callback=None):
        return self._moss_image_run(params,progress_callback,step_callback,init_image=init_image,mask_image=mask_image)

    def _generate_outpaint_moss_image(self,params,input_image,progress_callback=None,step_callback=None):
        try:return self._generate_outpaint_moss_image_impl(params,input_image,progress_callback,step_callback)
        except BaseException as error:
            from core.models.moss_image.generation_residency import evict
            try:evict(self)
            except Exception as cleanup_error:error.add_note(str(cleanup_error))
            if torch.device(self.device).type=='cuda':torch.cuda.empty_cache()
            raise

    def _generate_outpaint_moss_image_impl(self,params,input_image,progress_callback=None,step_callback=None):
        from api.param_defaults import OUTPAINT_DEFAULTS
        from core.inference.outpaint_utils import build_outpaint_canvas,build_outpaint_mask
        from api.error_handlers import ValidationError
        from core.models.moss_image.outpaint_reconciliation import settings as reconcile_settings,describe as describe_reconciliation,finish as finish_reconciliation
        from core.models.moss_image.outpaint_reference import settings as reference_settings
        try:reference_options=reference_settings(params)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.commit_front import settings as commit_settings
        try:commit_options=commit_settings(params)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.outpaint_resampling import settings as resample_settings
        try:resample_options=resample_settings(params)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.outpaint_continuity import settings as continuity_settings
        try:continuity_options=continuity_settings(params)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        try:reconcile_options=reconcile_settings(params)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        from core.models.moss_image.vae_alignment import latent_geometry
        from core.models.moss_image.residual_unet import spatial_alignment
        model=self.moss_image_components['transformer']
        _,stride=latent_geometry(model)
        ah,aw=spatial_alignment(model)
        canvas,placed,rect=build_outpaint_canvas(input_image,params,align=stride*math.lcm(ah,aw))
        from core.models.moss_image.boundary_relaxation import settings as boundary_settings
        try:boundary_options=boundary_settings(params)
        except ValueError as exc:raise ValidationError(str(exc)) from exc
        boundary_on=boundary_options['boundary_relax_strength']>0
        mask=build_outpaint_mask(canvas.size,rect,0 if boundary_on else params.get('mask_blur',OUTPAINT_DEFAULTS['mask_blur']))
        work={**params,'width':canvas.width,'height':canvas.height,'mask_blur':0,'_moss_outpaint_bdr':True,'_moss_outpaint_reconcile':reconcile_options,'_moss_outpaint_rect':rect,'_moss_outpaint_continuity':continuity_options,'_moss_outpaint_resample':resample_options,'_moss_outpaint_commit':commit_options,'_moss_outpaint_reference':reference_options}
        outpaint_control=None
        if params.get('outpaint_controlnet_enable',OUTPAINT_DEFAULTS['outpaint_controlnet_enable']):
            from core.models.moss_image.control_outpaint import canvas_condition
            record,outpaint_control=canvas_condition(model,params,canvas,rect)
            if record is not None:
                work['controlnet_images']=[*(params.get('controlnet_images') or []),record]
                work['controlnets']=[*(params.get('controlnets') or [{} for _ in params.get('controlnet_images') or []]),{}]
            if outpaint_control['mode']=='crop_mask':
                work['_moss_boundary_paste']='exact'
                from core.models.moss_image.control_outpaint import pin_relaxation
                work['_moss_outpaint_pin_relax'],outpaint_control['pin_relax']=pin_relaxation(params,canvas.size,rect)
        images,seed,ancestral=self._moss_image_run(work,progress_callback,step_callback,init_image=canvas,mask_image=mask)
        if outpaint_control is not None:
            if 'pin_relax' in outpaint_control:
                outpaint_control['pin_relax']['applied']=work['moss_image_actual'].pop('outpaint_pin_relax_applied',False)
            work['moss_image_actual']['outpaint_control']=outpaint_control
        from api.generation_status import add_warning
        def warn(message,code):add_warning(message,code=code)
        def cancel():
            if getattr(self,'cancel_requested',False):raise GenerationCancelled('Generation cancelled by user')
        boundary_record=work['moss_image_actual']['boundary_relaxation']
        record=work['moss_image_actual'].setdefault('outpaint_reconciliation',describe_reconciliation(reconcile_options))
        images=finish_reconciliation(images,placed,rect,canvas.size,reconcile_options,record,
            mask_blur=0 if boundary_on else params.get('mask_blur',OUTPAINT_DEFAULTS['mask_blur']),
            boundary=boundary_record,bdr_masks=work.pop('_moss_outpaint_bdr_masks',[]),stride=stride,
            passthrough=work['moss_image_actual']['sampling']['effective_steps']==0,warn=warn,cancel=cancel)
        params['moss_image_actual']=work['moss_image_actual']
        for key in ('vision_encoder_name','vision_encoder_hash'):
            if key in work:params[key]=work[key]
            else:params.pop(key,None)
        if 'dit_rewiring_actual' in work:params['dit_rewiring_actual']=work['dit_rewiring_actual']
        else:params.pop('dit_rewiring_actual',None)
        return images,seed,ancestral
