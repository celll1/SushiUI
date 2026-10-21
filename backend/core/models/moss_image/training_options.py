"""One pre-load MOSS run contract for requests, YAML and direct trainers."""
import math
from api.param_defaults import TRAINING_DEFAULTS as D

UNCONNECTED_FLAGS=()


def artifact_topology(path):
    import json
    from pathlib import Path
    from safetensors import safe_open
    from .model import _package_files
    from core.rewiring.spec import read_checkpoint_metadata
    _,_,entry=_package_files(Path(path))
    if entry.name.endswith('.index.json'):
        metadata=json.loads(entry.read_text(encoding='utf-8-sig')).get('metadata',{})
    else:
        with safe_open(str(entry),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
    return read_checkpoint_metadata(metadata)


def resolve_relora_topology(config,source,shape=None):
    mode=config.get('dit_rewiring_mode',D['dit_rewiring_mode'])
    requested=config.get('dit_rewiring_spec',D['dit_rewiring_spec'])
    if mode=='inherit':
        if requested not in (None,source):
            raise ValueError('MOSS ReLoRA inheritance requires the checkpoint topology without edits')
        return source
    if mode!='configure' or source is not None:
        raise ValueError('MOSS ReLoRA configures native bases only; equipped checkpoints require inherit without edits')
    from .residual_unet import default_topology,validate_topology_identity
    if requested is None and shape is not None:
        requested=default_topology(shape)
        if requested is None:raise ValueError('No rewiring preset for this MOSS block count; supply an explicit spec')
    if requested is not None:
        from core.rewiring.spec import validate_spec
        requested=validate_topology_identity(requested,shape) if shape is not None else validate_spec(requested)
        if requested.get('parent_grid') or requested.get('token_lift'):
            raise ValueError('MOSS parent ReLoRA requires equipped checkpoint inheritance')
        if requested['regions'] and not config.get('train_unet',D['train_unet']) and config.get('train_adapter') is not True:
            if not (config.get('train_text_encoder',D['train_text_encoder']) or config.get('train_image_encoder',D['train_image_encoder']) or config.get('train_vision_encoder',D['train_vision_encoder'])):
                raise ValueError('MOSS configured ReLoRA requires DiT, caption, Qwen or external vision ownership')
    return requested


def artifact_prediction(path):
    import json
    from pathlib import Path
    from safetensors import safe_open
    from .model import _package_files
    from core.models.components.spatial_swap import read_declaration
    if not path:return 'velocity'
    _,_,entry=_package_files(Path(path))
    if entry.name.endswith('.index.json'):
        metadata=json.loads(entry.read_text(encoding='utf-8-sig')).get('metadata',{})
    else:
        with safe_open(str(entry),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
    declaration=read_declaration(metadata)
    return 'sample' if declaration is not None and declaration.get('output_prediction')=='sample_v1' else 'velocity'


def checkpoint_block_count(config,depth=None):
    value=config.get('dit_gradient_checkpointing_blocks',D['dit_gradient_checkpointing_blocks'])
    if value is None:return depth
    if type(value) is not int or value<0 or depth is not None and value>depth:
        raise ValueError(f'MOSS dit_gradient_checkpointing_blocks must be an integer in [0,{depth if depth is not None else "native depth"}]')
    return value


def preflight_training(config,*,method):
    # The standalone VAE trainer has its own config and encoder safety gates.
    if method=='vae_decoder':return
    method='full_finetune' if method=='full' else method
    path=config.get('base_model_path') or config.get('model_path')
    if path and config.get('latent_refiner',D['latent_refiner']) not in ('off','detach'):
        from core.training.local_refiner import preflight_config
        preflight_config(config,path,method=method)
    from core.rewiring.checkpoint_policy import policy_value
    policy_value(config)
    from .online_caption import validate as validate_online_caption
    validate_online_caption(config)
    from .online_collection import validate as validate_online_collection
    validate_online_collection(config)
    from .reference_training import validate_config as validate_references
    validate_references(config)
    from .vision_training import validate as validate_vision
    validate_vision(config,method)
    from .optimizer_warmstart import validate_config as validate_warmstart
    validate_warmstart(config,method)
    from .vae_alignment import validate_lr_factors
    validate_lr_factors(config)
    from .mnt_training import validate as validate_mnt
    validate_mnt(config)
    from .optimizer_options import validate as validate_optimizer
    validate_optimizer(config)
    if config.get('optimizer_schedule_free',D['optimizer_schedule_free']):
        if config.get('use_ema',D['use_ema']):
            raise ValueError('MOSS Schedule-Free cannot combine with EMA trajectory weights')
        if method=='relora':
            raise ValueError('MOSS Schedule-Free cannot combine with ReLoRA merge/reset trajectories')
    from .gradient_clip import validate as validate_gradient_clip
    validate_gradient_clip(config)
    from .parameter_tracking import validate as validate_tracking
    validate_tracking(config)
    from .gradient_cosine import validate as validate_gradient_cosine
    validate_gradient_cosine(config)
    from .checkpointing import settings as checkpoint_settings
    checkpoint_settings(config)
    from .crop_augmentation import settings as crop_settings
    crop_settings(config,method)
    from .convrot_training import settings
    convrot_mode,_,_=settings(config,method)
    from .optimizer_groups import validate as validate_groups
    groups=validate_groups(config)
    from .partition_offload import policy as partition_policy,frozen_training_scope
    stream_policy=partition_policy(config,method)
    from core.rewiring.transition import validate as validate_transition
    validate_transition(dict(config,_rewiring_training_method=method),'moss_image')
    from .cfg_null import validate_sigma_schedule
    validate_sigma_schedule(config)
    from .partition_global import validate as validate_global
    validate_global(config,method)
    from core.training.concept_batch_order import ConceptOrderConfig
    from core.training.concept_support import validate_concept_order
    concept=ConceptOrderConfig.parse(config.get('concept_batch_order'))
    if concept is not None:
        validate_concept_order('moss_image',concept,text_encoding_mode=config.get('text_encoding_mode',D['text_encoding_mode']),training_method=method)
        if config.get('priority_training'):raise ValueError('MOSS concept_batch_order cannot combine priority ordering')
        if config.get('danbooru_aug_enable'):
            from .online_crop import validate as validate_online
            validate_online(config,method)
        from .curriculum_crop import settings as curriculum_settings
        curriculum_settings(config)
    from .repa import validate as validate_repa
    validate_repa(config)
    if method not in {'lora','full_finetune','relora','controlnet'}:
        raise ValueError(f'MOSS {method} training is not connected; use LoRA or full fine-tuning')
    from core.adapters.capability import adapter_training_refusal_reason
    algorithm=config.get('adapter_algorithm',D['adapter_algorithm'])
    decompose=config.get('weight_decompose',D['weight_decompose'])
    reason=adapter_training_refusal_reason('moss_image',algorithm,decompose)
    if reason:raise ValueError(reason)
    decomposed_family={'lora':'DoRA','loha':'DoHa','lokr':'DoKr'}[algorithm] if decompose else None
    from core.adapters.layers import validate_adapter_options
    validate_adapter_options(algorithm,config.get("adapter_config"))
    text_control=method=='controlnet' and (config.get('train_adapter') is True or config.get('train_text_encoder',D['train_text_encoder']) or config.get('train_image_encoder',D['train_image_encoder']))
    if text_control:
        for key in ('lora_rank','lora_alpha'):
            value=D[key] if config.get(key) is None else config[key]
            if type(value) is not int or value<1:raise ValueError('MOSS Control text '+key+' must be a positive integer')
    if method!='lora' and not text_control and (algorithm!='lora' or decompose):
        raise ValueError('MOSS extended adapter algorithms require LoRA training, not Full/ReLoRA/Control')
    path=config.get('base_model_path') or config.get('model_path')
    if path:
        from pathlib import Path
        from .model import _package_files
        from core.models.common.single_file_format import read_metadata
        from .partition_global import preflight_source
        _,shape,entry=_package_files(Path(path))
        source_metadata=read_metadata(str(entry))
        from .execution import read as read_execution,OPTIMIZED_FORMAT,validate_load
        execution=read_execution(source_metadata)
        if execution is not None and execution['format']==OPTIMIZED_FORMAT:
            import torch
            validate_load(source_metadata,torch.bfloat16 if config.get('weight_dtype',D['weight_dtype'])=='bf16' else torch.float32)
            if method=='full_finetune':
                from .convrot_training import full_refiner_scope
                if not full_refiner_scope(config,method):raise ValueError('MOSS optimized Full source requires refiner_only; convert before changing base ownership')
            if convrot_mode=='auto':settings(dict(config,qwen_convrot_training_forward='transient_bf16'),method)
        from core.block_ops.ports import read as read_operators
        if read_operators(source_metadata,'moss_image') and config.get('tread_enable',D['tread_enable']) and config.get('tread_drop_ratio',D['tread_drop_ratio'])>0:
            raise ValueError('MOSS spatial operators require complete image grids; active TREAD is unsupported')
        if config.get('moss_optimizer_warmstart_path',D['moss_optimizer_warmstart_path']):
            from core.models.components.native_codec_io import read as native_io_record
            from .clean_io_conversion import summary as clean_summary
            clean=clean_summary(source_metadata)
            if native_io_record(source_metadata) is None and (clean is None or 'optimizer_seed' not in clean):
                raise ValueError('Optimizer warmstart requires a bound plain or clean MOSS checkpoint')
        preflight_source(config,source_metadata,shape)
    if decompose and not text_control and path and (config.get('train_unet',D['train_unet']) or config.get('train_adapter') is True):
        from .owned_weights import artifact_owned_packed
        if artifact_owned_packed(path,config,adapter=True):
            raise ValueError(f'MOSS {decomposed_family} requires a floating base checkpoint; ConvRot direction/norm training is not connected')
    if decompose and method=='controlnet' and config.get('train_adapter') is True and path:
        from .owned_weights import artifact_owned_packed
        if artifact_owned_packed(path,dict(config,train_unet=False),adapter=True):
            raise ValueError(f'MOSS Control caption {decomposed_family} requires floating caption targets')
    if path and convrot_mode in ('transient_bf16','cached_bf16','prefetch_bf16'):
        from .relora import artifact_is_packed
        if not artifact_is_packed(path):raise ValueError('MOSS optimized ConvRot mode requires a packed DiT artifact')
    source=artifact_topology(path) if path and method!='full_finetune' else None
    if method=='lora' and (source or {}).get('parent_grid'):
        if config.get('dit_rewiring_mode',D['dit_rewiring_mode'])!='inherit' or config.get('dit_rewiring_spec') not in (None,source):
            raise ValueError('MOSS parent LoRA requires the equipped checkpoint topology without edits')
    if method=='controlnet':
        for key in ('lllite_rank','lllite_conditioning_channels'):
            value=config.get(key,D[key])
            if type(value) is not int or value<1:raise ValueError(f'MOSS Control requires positive integer {key}')
        for key,required in (('controlnet_type','lllite'),):
            if config.get(key,D[key])!=required:raise ValueError(f'MOSS Control requires {key}={required}')
        from .online_crop import control_pixel_fit
        if not control_pixel_fit(config):raise ValueError('MOSS Control requires resize for epoch crops or ordinary center/random-crop fitting')
        if config.get('latent_encoding_mode',D['latent_encoding_mode'])=='pre_encoded_cache' and (config.get('bucket_strategy',D['bucket_strategy'])=='random_crop' or config.get('crop_augment_enable',D['crop_augment_enable']) or config.get('danbooru_aug_enable',D['danbooru_aug_enable'])):
            raise ValueError('MOSS Control disk latents require offline resize or center crop without epoch crops')
        if config.get('dit_rewiring_mode',D['dit_rewiring_mode'])!='inherit' or config.get('dit_rewiring_spec') not in (None,source):
            raise ValueError('MOSS Control requires the equipped checkpoint U-Net topology without edits')
        if config.get('conditioning_mode',D['conditioning_mode']) not in ('preprocessor','outpaint'):
            raise ValueError('MOSS conditioning_mode must be preprocessor or outpaint')
        if config.get('conditioning_mode',D['conditioning_mode'])=='outpaint':
            from .control_outpaint import validate as validate_outpaint
            validate_outpaint(config)
        from .control_conditions import validate
        validate(config)
    if method=='relora':
        source=resolve_relora_topology(config,source,shape if path else None)
        if not stream_policy and not groups and config.get('blocks_to_swap',D['blocks_to_swap']) and source is not None and (source['method']=='hybrid_unet_ssdit' or source.get('preserve_output')):
            raise ValueError('MOSS structural ReLoRA requires resident blocks or conventional merge-refresh block swap (block_swap_h2d_only=false)')
        if config.get('training_dtype') not in (None,'fp32'):
            raise ValueError('MOSS ReLoRA acceptance requires training_dtype=fp32')
        if config.get('weight_dtype',D['weight_dtype'])!='fp32' or config.get('lora_dtype',D['lora_dtype'])!='fp32' or config.get('mixed_precision',D['mixed_precision']):
            raise ValueError('MOSS ReLoRA acceptance requires FP32 base/LoRA and mixed_precision=false')
        count=config.get('gradient_accumulation_steps',D['gradient_accumulation_steps'])
        if type(count) is not int or count<1:
            raise ValueError('MOSS ReLoRA gradient_accumulation_steps must be a positive integer')
        path=config.get('base_model_path') or config.get('model_path')
        if path:
            from .owned_weights import artifact_owned_packed
            materialize=config.get('full_finetune_dequantize_int8_base',D['full_finetune_dequantize_int8_base'])
            if not materialize and artifact_owned_packed(path,config,adapter=True):
                raise ValueError('MOSS ReLoRA owned ConvRot targets require explicit floating materialization')
            if not materialize and config.get('train_text_encoder',D['train_text_encoder']):
                from .relora import require_floating_text_artifact
                require_floating_text_artifact(path)
    path=config.get('base_model_path') or config.get('model_path')
    if method=='full_finetune' and path:
        from pathlib import Path
        from api.param_defaults import resolve_bundle_vae
        from .model import _package_files
        from .codec_artifact import is_native_bundle
        from core.models.common.single_file_format import read_metadata
        from core.models.common.vae_source import read_vae_declaration
        entry=_package_files(Path(path))[2]
        if is_native_bundle(read_vae_declaration(read_metadata(str(entry)))) and not resolve_bundle_vae(config.get('bundle_vae'),'moss_image'):
            raise ValueError('MOSS Full training from a bundled native codec requires bundle_vae=true')
    if method=='full_finetune' and path and not config.get('full_finetune_dequantize_int8_base'):
        from .owned_weights import artifact_owned_packed
        if artifact_owned_packed(path,config):raise ValueError('MOSS full fine-tuning of owned ConvRot requires full_finetune_dequantize_int8_base=true')
        if config.get('train_text_encoder',D['train_text_encoder']):
            from .relora import require_floating_text_artifact
            require_floating_text_artifact(path,label='full fine-tuning')
    for key in UNCONNECTED_FLAGS:
        if config.get(key):raise ValueError(f'MOSS training does not implement {key}')
    from .training_depth import validate as validate_depth
    depth_active=validate_depth(config)
    if config.get('blockskip_enable',D['blockskip_enable']) and method not in ('lora','full_finetune','relora','controlnet'):
        raise ValueError('MOSS DiT-BlockSkip requires LoRA, ReLoRA or full fine-tuning')
    if depth_active:
        from .partition_offload import depth_streaming
        if config.get('blocks_to_swap',D['blocks_to_swap']) and not depth_streaming(config,method):
            raise ValueError('MOSS training depth transforms require resident or conventional streaming')
        if path:
            from pathlib import Path
            from .model import _package_files
            validate_depth(config,_package_files(Path(path))[1]['num_layers'])
    blocks=config.get('blocks_to_swap',D['blocks_to_swap'])
    if type(blocks) is not int or blocks<0:raise ValueError('MOSS blocks_to_swap must be a nonnegative integer')
    if blocks:
        if not config.get('gradient_checkpointing',D['gradient_checkpointing']):raise ValueError('MOSS block swap requires gradient checkpointing')
        frozen=config.get('block_swap_h2d_only',D['block_swap_h2d_only'])
        if type(frozen) is not bool:raise ValueError('MOSS block_swap_h2d_only must be boolean')
        if frozen and not frozen_training_scope(config,method):
            raise ValueError('MOSS frozen block swap requires LoRA, Control or Full refiner-only ownership')
        if not frozen and not stream_policy and config.get('use_ema',D['use_ema']):raise ValueError('MOSS mutable block swap does not support EMA')
        if not frozen and not stream_policy and config.get('gradient_accumulation_steps',D['gradient_accumulation_steps'])!=1:raise ValueError('MOSS mutable block swap requires GAS1')
        if not frozen and not stream_policy and not groups and config.get('optimizer',D['optimizer']) not in ('adafactor','adamw8bit','adamw8bit_ringbuffer','lion8bit_ringbuffer'):
            raise ValueError('MOSS mutable block swap requires a fused-backward optimizer')
        if stream_policy=='host-gradients' and config.get('optimizer',D['optimizer']) not in ('adamw','adafactor'):
            raise ValueError('MOSS host-gradient block swap requires CPU-compatible AdamW or Adafactor')
        if stream_policy:
            gas=config.get('gradient_accumulation_steps',D['gradient_accumulation_steps'])
            if type(gas) is not int or gas<1:raise ValueError('MOSS conventional block swap requires positive integer GAS')
        ring=config.get('block_swap_ring_size',D['block_swap_ring_size'])
        if type(ring) is not int or ring<1:raise ValueError('MOSS block swap requires a positive integer ring size')
        if path:
            from pathlib import Path
            from .model import _package_files
            if blocks>=_package_files(Path(path))[1]['num_layers']:raise ValueError('MOSS blocks_to_swap must be less than native depth')
        mode=config.get('dit_rewiring_mode',D['dit_rewiring_mode'])
        topology=config.get('dit_rewiring_spec') or source or (artifact_topology(path) if path else None)
        if mode=='off':topology=None
        elif mode=='configure' and config.get('dit_rewiring_spec') is None and path:
            from .residual_unet import default_topology
            topology=None if config.get('dit_structure_transition',D['dit_structure_transition']) else default_topology(_package_files(Path(path))[1])
        from core.training.vae_swap import resolve_vae_swap_source
        if resolve_vae_swap_source(config) and config.get('vae_swap_token_policy',D['vae_swap_token_policy'])=='preserve_nd':topology=None
        from .block_offload import validate_mutable_topology
        if not frozen and not stream_policy:validate_mutable_topology(topology)
    for key in ('debug_latents','convergence_diagnostics_enable'):
        if type(config.get(key,D[key])) is not bool:raise ValueError(f'MOSS {key} must be boolean')
    for enabled,key in (('debug_latents','debug_latents_every'),('convergence_diagnostics_enable','convergence_diagnostics_interval')):
        if config.get(enabled,D[enabled]) and (type(config.get(key,D[key])) is not int or config.get(key,D[key])<0):raise ValueError(f'MOSS {key} must be a nonnegative integer')
    if config.get('debug_latents',D['debug_latents']) and config.get('qwen_debug_latent_view',D['qwen_debug_latent_view']) not in ('latent','pixel'):
        raise ValueError('MOSS debug latent view must be latent or pixel')
    if config.get('convergence_diagnostics_enable',D['convergence_diagnostics_enable']):
        steps=config.get('sample_steps',D['sample_steps'])
        if type(steps) is not int or steps<1:raise ValueError('MOSS diagnostic sample_steps must be a positive integer')
    validate_crop_options(config)
    from .regularization import validate as validate_regularization
    validate_regularization(config)
    from .external_training import validate as validate_external
    validate_external(config)
    from core.training.vae_swap import resolve_vae_swap_source,initialization_mode
    if resolve_vae_swap_source(config):
        if method!='full_finetune' or not config.get('train_unet',D['train_unet']):
            raise ValueError('MOSS VAE swap requires Full training with train_unet=true')
        if initialization_mode(config,'moss_image')!='paired_spatial':
            raise ValueError('MOSS VAE swap requires paired_spatial initialization')
    if config.get('latent_refiner',D['latent_refiner']) not in ('off','detach'):
        from .local_refiner import validate_options as validate_refiner
        validate_refiner(dict(config,training_method='full_finetune' if method=='full_finetune' else method))
    from .training_compile import settings as compile_settings
    compile_settings(config,method)
    from .fp8_base import settings as fp8_settings
    fp8_settings(config,method)
    from .attention import select_backend,validate_query_chunk
    validate_query_chunk(config.get('qwen_full_kv_query_chunk_tokens'))
    select_backend(config.get('attention_backend',D['attention_backend']),training=True)
    export=config.get('training_export_format',D['training_export_format'])
    if not isinstance(export,str) or export not in ('none','int8_convrot') or export!='none' and method!='full_finetune':
        raise ValueError('MOSS training_export_format requires none or Full int8_convrot')
    for key,allowed in (('noise_process',{'auto','flow'}),('prediction_target',{'auto',artifact_prediction(path)})):
        if config.get(key,D[key]) not in allowed:raise ValueError(f'MOSS training requires native {key}')
    depth=None
    if path and config.get('dit_gradient_checkpointing_blocks') is not None:
        from pathlib import Path
        from .model import _package_files
        depth=_package_files(Path(path))[1]['num_layers']
    checkpoint_block_count(config,depth)
    from .partition import validate as validate_partition,value as partition_value
    if path and (partition_value(config,'training_enabled') or config.get('dit_partition_gradient_checkpointing_blocks') is not None or config.get('qwen_partition_gradient_checkpointing_blocks') is not None):
        from pathlib import Path
        from .model import _package_files
        depth=_package_files(Path(path))[1]['num_layers']
    partition_source=source
    if path and method=='full_finetune' and partition_value(config,'training_enabled'):partition_source=artifact_topology(path)
    partition_config=config
    if path and partition_value(config,'training_enabled') and config.get('dit_rewiring_mode',D['dit_rewiring_mode'])=='configure' and config.get('dit_rewiring_spec') is None and not config.get('dit_structure_transition',D['dit_structure_transition']):
        from .partition import validate_topology
        from .residual_unet import default_topology
        validate_topology(partition_source)
        partition_source=default_topology(_package_files(Path(path))[1])
        partition_config=dict(config,dit_rewiring_mode='inherit',dit_rewiring_spec=partition_source)
    validate_partition(dict(partition_config,training_method=method),depth=depth,source=partition_source)
    if path and partition_value(config,'training_enabled'):
        from core.models.common.single_file_format import read_metadata
        from core.models.common.vae_source import read_vae_declaration
        from core.models.components.local_refiner import read_manifest
        from .codec_artifact import is_native_bundle
        metadata=read_metadata(str(_package_files(Path(path))[2]))
        codec=read_vae_declaration(metadata)
        manifest=read_manifest(metadata)
        if manifest is not None:
            from core.training.local_refiner import preflight_config
            preflight_config(config,path,method=method)
        if codec and not is_native_bundle(codec):
            from core.models.components.spatial_swap import read_declaration
            from core.models.components.parent_grid import native_codec_declaration
            from core.models.components.native_codec_io import read as read_native_io
            native_io=read_native_io(metadata)
            alignment=read_declaration(metadata)
            if native_io is None:
                if alignment is None:raise ValueError('MOSS partition codec requires its saved alignment or plain native IO declaration')
                native_codec_declaration(alignment)
                from core.models.components.latent_adapter import uses_exposure_noise
                if uses_exposure_noise(alignment):raise ValueError('MOSS partitions require estimated-noise codec alignment')
    if config.get('full_finetune_dequantize_int8_base'):
        if method not in ('full_finetune','relora','lora'):
            raise ValueError('MOSS INT8 materialization requires Full, ReLoRA or ordinary LoRA training')
        if method=='lora' and (algorithm!='lora' or decompose):
            raise ValueError('MOSS LoRA materialization requires ordinary LoRA')
        if method=='lora' and (any(config.get(key,D[key])!='fp32' for key in ('weight_dtype','training_dtype','lora_dtype'))
                or config.get('mixed_precision',D['mixed_precision'])):
            raise ValueError('MOSS LoRA materialization requires FP32 base/training/LoRA and mixed_precision=false')
    if method!='controlnet' and not config.get('train_unet',D['train_unet']) and config.get('train_adapter') is not True and not config.get('train_text_encoder',D['train_text_encoder']) and not config.get('train_image_encoder',D['train_image_encoder']) and not config.get('train_vision_encoder',D['train_vision_encoder']):
        raise ValueError('MOSS training requires DiT, caption bridge, Qwen or external vision ownership')
    choice=config.get('train_adapter')
    if choice is not None and type(choice) is not bool:raise ValueError('MOSS train_adapter must be null or boolean')
    for key in ('adapter_lr','unet_lr'):
        value=config.get(key)
        if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0):
            raise ValueError(f'MOSS {key} must be finite and nonnegative')
    length=config.get('moss_image_max_sequence_length',D['moss_image_max_sequence_length'])
    if type(length) is not int or not 1<=length<=4096:raise ValueError('MOSS text budget must be an integer in [1,4096]')
    if config.get('sample_every',0) or config.get('sample_every_n_steps',0):
        from .sampling import validate_sampling,training_schedule
        validate_sampling(config.get('sample_sampler',D['sample_sampler']),training_schedule(config.get('sample_schedule_type',D['sample_schedule_type'])))
        from .guidance import normalize_guidance
        normalize_guidance(config,training=True)
        from .nag import normalize_nag
        normalize_nag(config,training=True)
    from core.training import guidance_loss as guidance
    guidance.active(config);guidance.mix_mode(config);guidance.scale_and_schedule(config);guidance.extrapolation_cap(config)
    from core.rewiring.training import validate_training_rewiring
    validate_training_rewiring(dict(config,training_method=method),'moss_image')


def preflight_trainer(trainer,**overrides):
    from .partition_offload import trainer_method
    def dtype(value):
        return {'float32':'fp32','float16':'fp16','bfloat16':'bf16'}.get(str(value).removeprefix('torch.'),str(value))
    method=trainer_method(trainer)
    groups=getattr(trainer,'num_optimizer_groups',trainer.config.get('num_optimizer_groups',D['num_optimizer_groups']))
    if 'num_optimizer_groups' in trainer.config and trainer.config['num_optimizer_groups']!=groups:
        raise ValueError('MOSS num_optimizer_groups differs between constructor and train_config')
    if hasattr(trainer,'train_image_encoder') and 'train_image_encoder' in trainer.config and trainer.config['train_image_encoder']!=trainer.train_image_encoder:
        raise ValueError('MOSS train_image_encoder differs between constructor and train_config')
    values=dict(trainer.config,train_unet=trainer.train_unet,train_text_encoder=trainer.train_text_encoder,
        train_image_encoder=getattr(trainer,'train_image_encoder',trainer.config.get('train_image_encoder',D['train_image_encoder'])),
        adapter_algorithm=getattr(trainer,'adapter_algorithm',trainer.config.get('adapter_algorithm',D['adapter_algorithm'])),
        adapter_config=getattr(trainer,'adapter_config',trainer.config.get('adapter_config',D['adapter_config'])),
        weight_decompose=getattr(trainer,'weight_decompose',trainer.config.get('weight_decompose',D['weight_decompose'])),
        attention_backend=trainer.attention_backend,blocks_to_swap=trainer.blocks_to_swap,num_optimizer_groups=groups,
        gradient_checkpointing=trainer.gradient_checkpointing,
        model_path=trainer.model_path,weight_dtype=dtype(trainer.weight_dtype),training_dtype=dtype(trainer.training_dtype),
        lora_dtype=dtype(getattr(trainer,'lora_dtype',getattr(trainer,'_requested_lora_dtype',D['lora_dtype']))),mixed_precision=trainer.mixed_precision)
    from .external_training import resume_source
    values['_moss_reference_resume_pending']=False
    values['_moss_external_reference_source']=resume_source(trainer) if values.get('use_reference_images',D['use_reference_images']) else None
    from .optimizer_options import KEYS, ADVANCED_KEYS
    optimizer_keys=KEYS+ADVANCED_KEYS
    values.update({key:getattr(trainer,key,values.get(key,D[key])) for key in optimizer_keys})
    if method=='controlnet':
        values.update({key:getattr(trainer,key) for key in ('controlnet_type','conditioning_mode',
            'condition_cache_mode','condition_preprocessors')})
        values.update({key:getattr(trainer,key,values.get(key,D[key])) for key in D if key.startswith('outpaint_')})
    checked=dict(values,**overrides)
    preflight_training(checked,method=method)
    trainer.config['num_optimizer_groups']=groups
    trainer.config['train_image_encoder']=values['train_image_encoder']
    for key in ('latent_refiner_training_mode','_local_refiner_mode_explicit','_local_refiner_source_mode'):
        if key in checked:trainer.config[key]=checked[key]
    from .partition_offload import policy
    if policy(values,method):trainer.config['_moss_partition_streaming_method']=method
    else:trainer.config.pop('_moss_partition_streaming_method',None)



def validate_crop_options(config):
    enabled=config.get('crop_decode_loss_enable',D['crop_decode_loss_enable'])
    if type(enabled) is not bool:raise ValueError('MOSS crop_decode_loss_enable must be boolean')
    if not enabled:return
    weight=config.get('crop_decode_loss_weight',D['crop_decode_loss_weight'])
    if isinstance(weight,bool) or not isinstance(weight,(int,float)) or not math.isfinite(weight) or weight<0:
        raise ValueError('MOSS crop decode weight must be finite and nonnegative')
    for key,minimum in (('crop_decode_loss_margin_cells',0),('crop_decode_loss_out_cells',4)):
        value=config.get(key,D[key])
        if type(value) is not int or value<minimum:raise ValueError(f'MOSS {key} must be an integer >= {minimum}')
    metric=config.get('crop_decode_loss_metric',D['crop_decode_loss_metric'])
    if not isinstance(metric,str) or metric.strip().lower() not in ('mse','l1','lpips','ycbcr_dc'):
        raise ValueError('MOSS crop decode metric must be mse, l1, lpips or ycbcr_dc')
    from core.training.ops.crop_decode_loss import parse_snr_range
    parse_snr_range(config.get('crop_decode_loss_snr_range',D['crop_decode_loss_snr_range']))
