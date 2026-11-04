"""Native MOSS shared-trainer handler."""
from core.training.arch.base_arch import (ArchHandler,declare_adapter_capability,
    PHASE2_PENDING)
from core.models.components.wiring import MOSS_IMAGE_WIRING


class MossImageArchHandler(ArchHandler):
    cfg_null_stage='caption'
    caption_null_per_mnt=True
    guidance_loss_live_text_encoder=True
    supports_dit_partition_training=True
    supports_grid_checkpointing=True

    def activation_dispatch_workload(self,trainer,latents):
        from core.models.moss_image.execution_memory import activation_workload
        return activation_workload(trainer,latents)

    def forward_backward_context(self,trainer):
        from core.models.moss_image.checkpointing import execution
        return execution(trainer)

    def dit_partition_adapter(self):
        from core.models.moss_image.partition import MossPartitionAdapter
        return MossPartitionAdapter()

    name='moss_image'
    training_runtime_contract='moss-image-v1'
    wiring=MOSS_IMAGE_WIRING
    adapter_capability=declare_adapter_capability('moss_image',additive_family=True,
        initial_dora='dense',additive_reason=PHASE2_PENDING,quantized_base_additive_family=True,
        quantized_base_reason="Additive LoRA/LoHa/LoKr preserve the frozen ConvRot base forward; DoRA requires a floating base checkpoint")
    def preserve_empty_optimizer_names(self,trainer,payload):
        from core.models.moss_image.relora_optimizer_reset import KEY
        return KEY in payload or bool(getattr(trainer,'optimizer_schedule_free',False))

    def training_runtime_recipe(self,trainer):
        from core.models.moss_image.training_depth import recipe
        from api.param_defaults import TRAINING_DEFAULTS as defaults
        config=getattr(trainer,'config',{})
        value=recipe(config)
        operators=getattr(getattr(trainer,'transformer',None),'_block_operators',None)
        if operators:value=dict(value or {},native_block_operators=dict(format='moss-spatial-operators-v1',replacements=operators))
        from core.models.moss_image.optimizer_options import cautious_recipe
        cautious=cautious_recipe(trainer)
        if cautious is not None:value=dict(value or {},cautious_update=cautious)
        from core.rewiring.checkpoint_policy import policy_value
        policy=policy_value(config)
        if policy!='prefix':value=dict(value or {},checkpoint_placement=dict(format='dit-token-grid-v1',policy=policy))
        from core.models.moss_image.reference_training import recipe as reference_recipe
        references=reference_recipe(trainer)
        from core.models.moss_image.external_artifact import contract as external_contract
        external=external_contract(trainer)
        if external is not None:value=dict(value or {},external_vision=external)
        from core.models.moss_image.vision_training import runtime_recipe as vision_recipe
        vision=vision_recipe(trainer)
        if vision is not None:value=dict(value or {},qwen_vision_training=vision)
        if references is not None:value=dict(value or {},native_references=references)
        from core.models.components.target_channel_io import predicts_clean
        if predicts_clean(trainer.transformer):value=dict(value or {},prediction_contract=dict(format='moss-clean-io-v1',training='sample',generation='eps_minus_x0',sigma_zero='clean_only'))
        from core.models.moss_image.depth_resume import contract as depth_contract
        depth=depth_contract(trainer.transformer)
        if depth is not None:value=dict(value or {},native_depth_resume=depth)
        from core.models.moss_image.optimizer_warmstart import ATTR as warmstart_attr
        warmstart=getattr(trainer.transformer,warmstart_attr,None)
        if warmstart is not None:value=dict(value or {},optimizer_warmstart=warmstart)
        from core.models.moss_image.partition_offload import trainer_method
        if trainer_method(trainer)=='controlnet' and value is not None:
            from core.models.moss_image.control_depth import recipe as control_depth
            value=dict(value,control_depth=control_depth(config))
        from core.models.moss_image.vae_alignment import optimizer_policy
        codec_optimizer=optimizer_policy(trainer)
        if codec_optimizer is not None:value=dict(value or {},codec_optimizer=codec_optimizer)
        fp8=getattr(trainer,'_moss_fp8_record',None)
        if fp8 is not None:value=dict(value or {},fp8_base=fp8)
        from core.models.moss_image.mnt_training import recipe as mnt_recipe
        mnt=mnt_recipe(trainer)
        if mnt is not None:value=dict(value or {},mnt_sampling=mnt)
        from core.models.moss_image.crop_augmentation import recipe as crop_recipe
        cropped=crop_recipe(trainer)
        if cropped is not None:value=dict(value or {},epoch_crop=cropped)
        from core.models.moss_image.online_crop import policy as online_policy,collector_recipe
        collector=collector_recipe(config)
        if collector is not None:value=dict(value or {},online_collector_rng=collector)
        online=online_policy(config)
        if online is not None:value=dict(value or {},online_crop=online)
        else:
            from core.models.moss_image.dynamic_crop import control_recipe
            pixels=control_recipe(trainer)
            if pixels is not None:value=dict(value or {},control_pixel_fit=pixels)
        from core.models.moss_image.disk_latents import policy as disk_policy
        disk=disk_policy(trainer)
        if disk is not None:value=dict(value or {},control_disk_latents=disk)
        resolution=getattr(trainer,'_moss_concept_resolution',None)
        if resolution is not None:value=dict(value or {},concept_resolution_curriculum=resolution.contract)
        priority=getattr(trainer,'_moss_control_priority',None)
        if priority is not None:value=dict(value or {},control_priority=priority)
        from core.models.moss_image.learning_rates import recipe as lr_recipe
        rates=lr_recipe(trainer)
        if rates is not None:value=dict(value or {},control_layer_lr=rates)
        from core.models.moss_image.checkpointing import recipe as checkpoint_recipe
        checkpointed=checkpoint_recipe(config)
        if checkpointed is not None:value=dict(value or {},checkpoint_input_offload=checkpointed)
        from core.models.moss_image.optimizer_groups import recipe as group_recipe
        grouped=group_recipe(trainer)
        if grouped is not None:value=dict(value or {},optimizer_groups=grouped)
        from core.models.moss_image.training_compile import recipe as compile_recipe
        compiled=compile_recipe(config)
        if compiled is not None:value=dict(value or {},block_compile=compiled)
        from core.models.moss_image.training_depth import unet_recipe
        stochastic=unet_recipe(config,getattr(trainer,'transformer',None))
        if stochastic is not None:value=dict(value or {},unet_stochastic_depth=stochastic)
        from core.models.moss_image.training_depth import unet_routing_recipe
        routing=unet_routing_recipe(config,getattr(trainer,'transformer',None))
        if routing is not None:value=dict(value or {},unet_token_routing=routing)
        from core.models.moss_image.training_depth import unet_folded_recipe
        folded=unet_folded_recipe(config,getattr(trainer,'transformer',None))
        if folded is not None:value=dict(value or {},unet_folded_blockskip=folded)
        if getattr(trainer,'blocks_to_swap',0) and config.get('block_swap_h2d_only',defaults['block_swap_h2d_only']):
            value=dict(value or {},frozen_block_swap=dict(format='moss-frozen-training-swap-v1',
                ownership='resident-trainable-leaves',backward='conventional',blocks=trainer.blocks_to_swap))
            from core.models.moss_image.partition_offload import frozen_refiner_scope,trainer_method
            if frozen_refiner_scope(config,trainer_method(trainer)):
                value['frozen_block_swap'].update(ownership='resident-refiner-and-conditioners',refiner_mode='refiner_only')
        from core.models.moss_image.partition_offload import policy
        streaming=policy(dict(config,blocks_to_swap=getattr(trainer,'blocks_to_swap',0)))
        if streaming:
            from core.models.moss_image.partition import value as partition_value
            partitioned=partition_value(config,'training_enabled')
            key='partition_block_swap' if partitioned else 'full_frame_block_swap'
            value=dict(value or {},**{key:dict(format='moss-partition-stream-v1' if partitioned else 'moss-full-stream-v1',mode=streaming,
                blocks=trainer.blocks_to_swap,cache='invalidate-root-call',gradient_return='synchronous-host-per-use' if streaming=='host-gradients' else 'resident-factors')})
        if config.get('repa_enable',defaults['repa_enable']):
            from core.models.moss_image.control_crop import REPA_FORMAT
            transport=REPA_FORMAT if getattr(trainer,'use_condition_images',False) else 'moss-shared-pixels-v1'
            value=dict(value or {},repa_pixel_transport=transport)
        if getattr(trainer,'train_text_encoder',config.get('train_text_encoder',defaults['train_text_encoder'])):
            from core.models.moss_image.text_adapters import ownership
            from core.training.ops.training_method import is_full_finetune
            value=dict(value or {},qwen_text_training=dict(format='language-full-v1' if is_full_finetune(trainer) else 'language-linears-v1',scope=ownership(trainer),
                base_sha256=getattr(trainer,'_moss_text_base_sha256',None),
                topology=getattr(getattr(trainer,'transformer',None),'_residual_unet_spec',None),
                weight_dtype=str(getattr(trainer,'weight_dtype',None)),lora_dtype=str(getattr(trainer,'lora_dtype',None)),
                training_dtype=str(getattr(trainer,'training_dtype',None)),mixed_precision=getattr(trainer,'mixed_precision',None)))
        conditioning=getattr(trainer,'_moss_control_conditioning_recipe',None)
        if conditioning is not None:value=dict(value or {},control_conditioning=conditioning)
        converted=getattr(trainer,'_moss_relora_materialization',None)
        if converted is not None:value=dict(value or {},relora_materialization=converted)
        frozen=getattr(trainer,'_moss_frozen_text_recipe',None)
        if frozen is not None:value=dict(value or {},qwen_frozen_conditioner=frozen)
        from core.models.moss_image.frozen_refiner import ATTR,streaming_policy
        refiner=getattr(trainer.transformer,ATTR,None)
        if refiner is not None and getattr(trainer,'blocks_to_swap',0):
            from core.models.moss_image.partition_offload import trainer_method
            stream=streaming_policy(dict(config,training_method=trainer_method(trainer),blocks_to_swap=trainer.blocks_to_swap))
            value=dict(value or {},frozen_refiner_stream=dict(format='moss-adapter-frozen-refiner-stream-v1',
                policy=stream,resident='adapter-leaves-and-frozen-refiner',source=refiner))
        from core.models.moss_image.convrot_training import checkpoint_metadata as convrot_metadata
        convrot=convrot_metadata(trainer)
        if convrot:value=dict(value or {},convrot_base_forward=convrot)
        execution=getattr(getattr(trainer,'transformer',None),'_moss_dit_execution',None)
        if execution is not None:value=dict(value or {},dit_execution=execution)
        if getattr(trainer,'_caption_null_per_mnt',False):
            value=dict(value or {},caption_null_per_mnt=dict(format='empty-caption-v1',rate=trainer.cfg_null_drop_rate(),
                conditioner=getattr(trainer,'_moss_external_conditioner_cache_recipe',None)))
        from core.models.moss_image.relora_accumulation import recipe as accumulation_recipe
        accumulation=accumulation_recipe(trainer)
        if accumulation is not None:value=dict(value or {},relora_accumulation=accumulation)
        from core.models.moss_image.relora import frozen_caption_recipe
        caption=frozen_caption_recipe(trainer)
        if caption is not None:value=dict(value or {},frozen_caption_relora=caption)
        from core.models.moss_image.relora import residual_body_recipe
        body=residual_body_recipe(trainer)
        if body is not None:value=dict(value or {},residual_body_relora=body)
        from core.models.moss_image.relora_structural import recipe as structural_recipe
        structural=structural_recipe(trainer)
        if structural is not None:value=dict(value or {},structural_relora=structural)
        from core.models.moss_image.partition import recipe as partition_recipe
        partition=partition_recipe(config,getattr(trainer,'transformer',None))
        if partition is not None:value=dict(value or {},partition_training=partition)
        from core.models.moss_image.cfg_null import sigma_recipe
        sigma=sigma_recipe(config)
        if sigma is not None:value=dict(value or {},sigma_null=sigma)
        from core.models.moss_image.attention import query_chunk_recipe
        query_chunks=query_chunk_recipe(config)
        if query_chunks is not None:value=dict(value or {},full_kv_query_chunks=query_chunks)
        from core.models.moss_image.partition_global import metadata_for as global_metadata
        global_record=global_metadata(getattr(trainer,'transformer',None))
        if global_record:
            value=dict(value or {},partition_global=global_record)
            from core.training.ops.training_method import is_full_finetune
            if not is_full_finetune(trainer):value['partition_global_source']=trainer.transformer._moss_global_source_identity
        from core.models.moss_image.gradient_clip import recipe as gradient_recipe
        gradient=gradient_recipe(trainer)
        if gradient is not None:value=dict(value or {},adaptive_gradient_clip=gradient)
        from core.models.moss_image.schedule_free import recipe as sf_recipe
        schedule_free=sf_recipe(trainer)
        if schedule_free is not None:value=dict(value or {},schedule_free=schedule_free)
        return value

    def prune_checkpoint_companions(self,trainer,path):
        from core.models.moss_image.schedule_free_export import prune
        try:prune(path)
        except OSError as exc:
            print(f'{trainer.log_prefix} WARNING: evaluation bundle cleanup deferred for {path.name}: {exc}')

    def prepare_training_runtime_payload(self,trainer,runtime,payload):
        from core.models.moss_image.depth_resume import prepare_runtime
        prepare_runtime(trainer,runtime,payload)

    def validate_optimizer_runtime_payload(self,trainer,payload):
        from core.models.moss_image.schedule_free import validate_payload,restore_group_averages
        validate_payload(trainer,payload)
        restore_group_averages(trainer,payload)

    def capture_gradient_runtime(self,trainer):
        from core.models.moss_image.gradient_clip import capture
        return capture(trainer)

    def validate_gradient_runtime(self,trainer,state):
        from core.models.moss_image.gradient_clip import validated
        validated(trainer,state)

    def restore_gradient_runtime(self,trainer,state):
        from core.models.moss_image.gradient_clip import restore
        restore(trainer,state)

    def capture_training_runtime_extra(self,trainer,step):
        from core.models.moss_image.online_crop import snapshot,policy
        if policy(trainer.config) is None:
            from core.models.moss_image.dynamic_crop import standalone_snapshot
            return standalone_snapshot(trainer)
        return snapshot(trainer,step)

    def validate_training_runtime_extra(self,trainer,state):
        from core.models.moss_image.online_crop import queue,policy
        if policy(trainer.config) is None:
            from core.models.moss_image.dynamic_crop import standalone_queue
            standalone_queue(trainer,state)
            return
        queue(trainer,state)

    def validate_training_runtime_recipe(self,trainer,saved,current):
        previous_conditioning=saved.get('control_conditioning') if isinstance(saved,dict) else None
        active_conditioning=current.get('control_conditioning') if isinstance(current,dict) else None
        if previous_conditioning!=active_conditioning:
            raise ValueError('MOSS Control conditioning ownership or settings differ from the saved run')
        if (saved.get('native_references') if isinstance(saved,dict) else None)!=(current.get('native_references') if isinstance(current,dict) else None):
            raise ValueError('MOSS reference conditioning or source manifest differs from the saved run')
        previous=saved.get('schedule_free') if isinstance(saved,dict) else None
        active=current.get('schedule_free') if isinstance(current,dict) else None
        if previous!=active:raise ValueError('MOSS Schedule-Free policy differs or is missing; start a fresh run')
        if (saved.get('adaptive_gradient_clip') if isinstance(saved,dict) else None)!=(current.get('adaptive_gradient_clip') if isinstance(current,dict) else None):
            raise ValueError('MOSS gradient clip policy differs or is missing; start a fresh run')
        previous_codec=saved.get('codec_optimizer') if isinstance(saved,dict) else None
        current_codec=current.get('codec_optimizer') if isinstance(current,dict) else None
        if previous_codec!=current_codec:raise ValueError('MOSS codec optimizer policy differs or is missing; start a fresh run')
        previous_mnt=saved.get('mnt_sampling') if isinstance(saved,dict) else None
        active_mnt=current.get('mnt_sampling') if isinstance(current,dict) else None
        if previous_mnt!=active_mnt:raise ValueError('MOSS MNT sampling contract differs or is missing; start a fresh run')
        previous=saved.get('online_collector_rng') if isinstance(saved,dict) else None
        active=current.get('online_collector_rng') if isinstance(current,dict) else None
        if previous!=active:raise ValueError('MOSS online collector RNG contract differs or is missing; start a fresh run')
        from core.models.moss_image.partition import without_halo_policy
        if without_halo_policy(saved)==without_halo_policy(current):return
        from core.models.moss_image.structure_transition import validate_runtime_recipe
        validate_runtime_recipe(trainer,saved,current)

    pixel_align=16
    timestep_convention='t0'
    velocity_sign='eps_minus_x0'
    consumes_reconstruction_loss_weight=True
    consumes_crop_decode_loss=True
    consumes_control_crop_decode_loss=True
    supplies_predicted_latent=True
    supplies_control_predicted_latent=True

    def __init__(self,trainer=None):
        super().__init__(trainer)
        if trainer is not None and hasattr(trainer,'wiring'):self.wiring=trainer.wiring
        if trainer is not None:
            from core.models.components.target_channel_io import predicts_clean
            if predicts_clean(getattr(trainer,'transformer',None)):self.prediction_target='sample'

    def resolve_wiring(self,trainer):
        from core.models.components.latent_adapter import NormalizedImageVAE
        vae=getattr(trainer,'vae',None)
        model=getattr(trainer,'transformer',None)
        wiring=self.wiring.replace(te_out_dim=model.config.text_dim) if model is not None else self.wiring
        if isinstance(vae,NormalizedImageVAE):
            self.pixel_align=vae.pixel_alignment(2)
            return wiring.replace(latent_channels=vae.config.latent_channels,
                vae_scale_factor=vae.spatial_scale_factor,vae_norm='identity',vae_norm_pack=1)
        return getattr(trainer,'wiring',None) or wiring

    def apply_vae_swap(self,trainer,resolved,module=None):
        from core.models.moss_image.vae_alignment import apply_swap
        return apply_swap(trainer,resolved,handler=self,module=module)

    def check_vae_compatibility(self,facts,*,trainer=None,base_model_path=None):
        scale=facts.get('scale_factor')
        if facts.get('ndim') not in (4,5) or type(scale) is not int or scale<1:
            return False,'MOSS requires declared independent image codec geometry'
        return True,None

    def calibrate_before_training(self,trainer,datasets,bucket_manager):
        from core.models.moss_image.vae_alignment import calibrate
        calibrate(trainer,datasets)

    def validate_runtime_latent(self,trainer,value):
        from core.models.moss_image.vae_alignment import latent_geometry
        if value.ndim!=4 or value.shape[0]!=1 or value.shape[1]!=latent_geometry(trainer.transformer)[0]:
            raise ValueError('MOSS runtime latents must match the packed BCHW model channels')

    def lora_adapter_class(self):
        from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
        return MossImageLoRAAdapter

    def load_components(self,trainer):
        from core.training.ops.moss_image_ops import load_components
        return load_components(trainer)

    def setup_block_swap(self,trainer):
        from core.training.ops.moss_image_ops import setup_block_swap
        return setup_block_swap(trainer)

    def setup_attention_backend(self,trainer):
        from core.training.ops.moss_image_ops import setup_attention_backend
        return setup_attention_backend(trainer)

    repa_sidecar_required=True

    def repa_tap(self,trainer):
        from core.training.repa import RepaTapPoint
        model=getattr(trainer.transformer,'module',trainer.transformer)
        return RepaTapPoint(model,int(model.config.dim),len(model.layers))

    def repa_checkpoint_metadata(self,trainer,checkpoint_path):
        from core.models.moss_image.repa import metadata
        return metadata(trainer,checkpoint_path)

    def restore_repa_checkpoint(self,trainer,checkpoint_path):
        from core.models.moss_image.repa import restore
        restore(trainer,checkpoint_path)

    def depth_blocks(self,trainer):
        from core.models.moss_image.learning_rates import depth_blocks
        return depth_blocks(trainer)

    def apply_caption_null_per_mnt(self,trainer,embeddings,mask,labels):
        from core.models.moss_image.cfg_null import select_empty_condition
        return select_empty_condition(embeddings,mask,labels,trainer._cfg_null_blank_encoding)

    def encode_prompt(self,trainer,prompt,*,requires_grad=False):
        from core.training.ops.moss_image_ops import encode_prompt
        return encode_prompt(trainer,prompt,requires_grad=requires_grad)

    def vae_encode(self,trainer,image_tensor,**kwargs):
        from core.training.ops.moss_image_ops import vae_encode
        return vae_encode(trainer,image_tensor,**kwargs)

    def vae_decode(self,trainer,latents,**kwargs):
        from core.training.ops.moss_image_ops import vae_decode
        return vae_decode(trainer,latents,**kwargs)

    def train_step(self,trainer,ctx):
        from core.training.ops import moss_image_ops
        return moss_image_ops.train_step(trainer,ctx)

    wires_sample_step_progress=True

    def sample_metadata(self,trainer,sample):
        import json
        actual=getattr(sample,'_moss_sampling_actual',None)
        return {} if actual is None else {'moss_image_sampling_actual':json.dumps(actual,sort_keys=True)}

    def sample(self,trainer,sample_ctx):
        from core.training.ops import moss_image_ops
        from core.models.moss_image.schedule_free import evaluation
        with evaluation(trainer):
            return moss_image_ops.generate_sample(trainer,sample_ctx,step_progress_callback=sample_ctx.step_progress_callback)
