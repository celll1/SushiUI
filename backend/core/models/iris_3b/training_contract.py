"""The native Iris training objective cannot be changed by shared settings."""
import math
from api.param_defaults import TRAINING_DEFAULTS


def validate_training_objective(options):
    for key,required in (('noise_process','flow'),('prediction_target','velocity')):
        value=options.get(key,TRAINING_DEFAULTS[key])
        if not isinstance(value,str) or value not in ('auto',required):
            raise ValueError(f'Iris {key} requires auto or {required}; native RGB flow/velocity '
                             'training cannot change objective, even with strict_validation=false')


def validate_training_components(options):
    from .reference_loading import validate_budget
    validate_budget(options.get('iris_reference_max_tokens', TRAINING_DEFAULTS['iris_reference_max_tokens']))
    train_te = options.get('train_text_encoder', TRAINING_DEFAULTS['train_text_encoder'])
    if type(train_te) is not bool:
        raise ValueError('Iris train_text_encoder requires a boolean')
    method = options.get('training_method', TRAINING_DEFAULTS['training_method'])
    if train_te and method not in ('full', 'full_finetune', 'lora', 'relora', 'controlnet'):
        raise ValueError('Iris train_text_encoder requires lora, relora, full_finetune or controlnet')
    for key in ('train_image_encoder', 'train_vision_encoder', 'use_reference_images', 'gradient_routing_ve'):
        value = options.get(key, TRAINING_DEFAULTS[key])
        if type(value) is not bool:
            raise ValueError(f'Iris {key} requires a boolean')
        if value and key == 'train_image_encoder':
            raise ValueError(f'Iris {key} integration is pending; no matching training component is wired')
    references = options.get('use_reference_images', TRAINING_DEFAULTS['use_reference_images'])
    routing = options.get('gradient_routing_ve', TRAINING_DEFAULTS['gradient_routing_ve'])
    if routing and not references:
        raise ValueError('Iris gradient_routing_ve requires use_reference_images=true')
    vision = options.get('train_vision_encoder', TRAINING_DEFAULTS['train_vision_encoder'])
    if references and method not in ('full', 'full_finetune', 'lora', 'relora', 'controlnet'):
        raise ValueError('Iris reference integration requires full_finetune, lora, relora or controlnet; this method is pending')
    if vision and method not in ('full', 'full_finetune'):
        raise ValueError('Iris dense Vision training requires full_finetune; LoRA/ReLoRA/Control keep Vision frozen')
    if vision and not references:
        raise ValueError('Iris train_vision_encoder requires use_reference_images=true')
    path = options.get('vision_encoder_path', TRAINING_DEFAULTS['vision_encoder_path'])
    if path is not None and not isinstance(path, str):
        raise ValueError('Iris vision_encoder_path requires a string or null')
    if path and not path.strip():
        raise ValueError('Iris vision_encoder_path requires a nonempty local Qwen directory')
    if path and not references:
        raise ValueError('Iris vision_encoder_path requires use_reference_images=true')


def resolve_training_attention_impl(options):
    selected = options.get("attention_impl")
    if selected is None:
        selected = TRAINING_DEFAULTS["attention_impl"]
    if selected != "conduit":
        raise ValueError("Iris attention_impl requires conduit; no diffusers training path exists")
    return selected


def resolve_training_attention_backend(options,*,requested=None,legacy=False):
    from .attention import validate_selection
    flag=options.get("use_flash_attention",TRAINING_DEFAULTS["use_flash_attention"])
    if type(flag) is not bool or type(legacy) is not bool:
        raise ValueError("Iris use_flash_attention requires a boolean")
    selected=requested if requested is not None else options.get("attention_backend")
    if selected is not None and not isinstance(selected,str):
        return validate_selection(selected)
    if not selected:
        selected="flash" if legacy or flag else TRAINING_DEFAULTS["attention_backend"]
    return validate_selection(selected)


def validate_online_augmentation(options):
    enabled = options.get("danbooru_aug_enable", TRAINING_DEFAULTS["danbooru_aug_enable"])
    if type(enabled) is not bool:
        raise ValueError("Iris danbooru_aug_enable requires a boolean")


def validate_repa_options(options):
    enabled=options.get("repa_enable",TRAINING_DEFAULTS["repa_enable"])
    if type(enabled) is not bool:
        raise ValueError("Iris repa_enable requires a boolean")
    steps=options.get("repa_profile_steps",TRAINING_DEFAULTS["repa_profile_steps"])
    if type(steps) is not int or steps<0:
        raise ValueError("Iris repa_profile_steps requires a nonnegative integer")
    if not enabled:return
    source=options.get("repa_encoder_source",TRAINING_DEFAULTS["repa_encoder_source"])
    source=TRAINING_DEFAULTS["repa_encoder_source"] if source is None else source
    if not isinstance(source,str) or (source.strip().lower() or TRAINING_DEFAULTS["repa_encoder_source"]) not in ("tagger","siglip2"):
        raise ValueError("Iris repa_encoder_source requires tagger or siglip2")
    target=options.get("repa_target_source",TRAINING_DEFAULTS["repa_target_source"])
    target=TRAINING_DEFAULTS["repa_target_source"] if target is None else target
    if not isinstance(target,str) or (target.strip().lower() or TRAINING_DEFAULTS["repa_target_source"]) != "pixel":
        raise ValueError("Iris REPA requires repa_target_source=pixel; latent stems require a VAE")


def validate_vae_options(options):
    from core.training.vae_swap import resolve_vae_swap_source
    bundle=options.get("bundle_vae",TRAINING_DEFAULTS["bundle_vae"])
    if bundle is not None and type(bundle) is not bool:
        raise ValueError("Iris bundle_vae requires a boolean or null")
    if bundle or options.get("vae_path") or resolve_vae_swap_source(options):
        raise ValueError("Iris uses native RGB pixels without a VAE; bundling or swapping a VAE is unavailable")


def validate_compile_options(options):
    from core.training.compile_rng import MODES
    mode = options.get("torch_compile", TRAINING_DEFAULTS["torch_compile"])
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Iris torch_compile requires a supported compilation mode")
    dynamic = options.get("torch_compile_dynamic", TRAINING_DEFAULTS["torch_compile_dynamic"])
    if dynamic is not None and type(dynamic) is not bool:
        raise ValueError("Iris torch_compile_dynamic requires a boolean or null")


def validate_training_options(options):
    from .training_guidance import validate_training_configuration
    validate_training_configuration(options)
    from .partition_training import validate_options
    validate_options(options)
    from .training_quantization import resolve_fp8_base_dtype
    resolve_fp8_base_dtype(options)
    resolve_training_attention_impl(options)
    resolve_training_attention_backend(options)
    from .attention import validate_query_chunk_tokens
    validate_query_chunk_tokens(options.get("qwen_full_kv_query_chunk_tokens",TRAINING_DEFAULTS["qwen_full_kv_query_chunk_tokens"]))
    validate_online_augmentation(options)
    validate_repa_options(options)
    validate_training_objective(options)
    validate_compile_options(options)
    for key in ("cpu_offload_checkpointing", "async_cpu_offload_checkpointing",
                "use_pinned_memory", "optimizer_state_host_resident"):
        if type(options.get(key, TRAINING_DEFAULTS[key])) is not bool:
            raise ValueError(f"Iris {key} requires a boolean")
    validate_training_components(options)
    validate_vae_options(options)
    validate_crop_loss(options)
    from .blockskip import validate as validate_blockskip
    validate_blockskip(options)
    validate_stochastic_depth(options)
    validate_token_routing(options)
    from .checkpointing import block_limit
    block_limit(options)
    choice = options.get('train_adapter', TRAINING_DEFAULTS['train_adapter'])
    if choice is not None and type(choice) is not bool:
        raise ValueError('Iris train_adapter requires a boolean or null')
    rate = options.get('adapter_lr', TRAINING_DEFAULTS['adapter_lr'])
    if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float))
                             or not math.isfinite(rate) or rate < 0):
        raise ValueError('Iris adapter_lr requires a finite nonnegative rate or null')


def validate_stochastic_depth(options):
    rate=options.get('block_skip_rate',TRAINING_DEFAULTS['block_skip_rate'])
    if isinstance(rate,bool) or not isinstance(rate,(int,float)) or not math.isfinite(rate) or rate<0:
        raise ValueError('Iris block_skip_rate requires a finite nonnegative rate')
    if not rate:return
    bounds=[options.get(key,TRAINING_DEFAULTS[key]) for key in
            ('block_skip_protect_start','block_skip_protect_end')]
    if any(type(value) is not int or value<0 for value in bounds) or bounds[0]>bounds[1]:
        raise ValueError('Iris stochastic depth requires nonnegative integer protected bounds with start <= end')
    if options.get('blockskip_enable',TRAINING_DEFAULTS['blockskip_enable']):
        raise ValueError('Iris stochastic depth cannot combine with folded BlockSkip')


def validate_token_routing(options,depth=None):
    enabled=options.get('tread_enable',TRAINING_DEFAULTS['tread_enable'])
    if type(enabled) is not bool:raise ValueError('Iris tread_enable requires a boolean')
    if not enabled:return
    ratio=options.get('tread_drop_ratio',TRAINING_DEFAULTS['tread_drop_ratio'])
    if isinstance(ratio,bool) or not isinstance(ratio,(int,float)) or not math.isfinite(ratio) or not 0<=ratio<1:
        raise ValueError('Iris TREAD requires a finite drop ratio in [0,1)')
    start=options.get('tread_start_block',TRAINING_DEFAULTS['tread_start_block'])
    end=options.get('tread_end_block',TRAINING_DEFAULTS['tread_end_block'])
    if type(start) is not int or type(end) is not int or not 0<=start<end:
        raise ValueError('Iris TREAD requires nonnegative integer bounds with start < end')
    if depth is not None and start>=depth:
        raise ValueError('Iris TREAD start must be below the patch trunk depth')


CROP_LOSS_KEYS = ('crop_decode_loss_enable','crop_decode_loss_weight','crop_decode_loss_margin_cells',
                  'crop_decode_loss_out_cells','crop_decode_loss_metric','crop_decode_loss_snr_range')


def validate_crop_loss(options):
    values={key:options.get(key,TRAINING_DEFAULTS[key]) for key in CROP_LOSS_KEYS}
    if type(values['crop_decode_loss_enable']) is not bool:
        raise ValueError('Iris crop_decode_loss_enable requires a boolean')
    weight=values['crop_decode_loss_weight']
    if isinstance(weight,bool) or not isinstance(weight,(int,float)) or not math.isfinite(weight) or weight<0:
        raise ValueError('Iris crop_decode_loss_weight requires a finite nonnegative number')
    for key,minimum in (('crop_decode_loss_margin_cells',0),('crop_decode_loss_out_cells',4)):
        if type(values[key]) is not int or values[key]<minimum:
            raise ValueError(f'Iris {key} requires an integer >= {minimum}')
    metric=values['crop_decode_loss_metric']
    if not isinstance(metric,str) or metric not in ('lpips','l1','mse','ycbcr_dc'):
        raise ValueError('Iris crop_decode_loss_metric requires lpips, l1, mse or ycbcr_dc')
    if values['crop_decode_loss_enable'] and weight>0 and metric=='lpips' and values['crop_decode_loss_out_cells']<32:
        raise ValueError('Iris LPIPS crop loss requires out_cells >= 32')
    band=values['crop_decode_loss_snr_range']
    if not isinstance(band,str):raise ValueError('Iris crop SNR band requires a string')
    if not band.strip():return
    parts=[value.strip() for value in band.split(',')]
    if not 1<=len(parts)<=2 or any(not value for value in parts):
        raise ValueError('Iris crop SNR band requires min,max, a lower bound, or empty')
    bounds=[]
    for value in parts:
        if value.lower()=='none' and len(parts)==2:bounds.append(None);continue
        try:number=float(value)
        except ValueError:raise ValueError('Iris crop SNR bounds must be finite nonnegative numbers') from None
        if not math.isfinite(number) or number<0:
            raise ValueError('Iris crop SNR bounds must be finite nonnegative numbers')
        bounds.append(number)
    if len(bounds)==2 and all(value is not None for value in bounds) and bounds[0]>bounds[1]:
        raise ValueError('Iris crop SNR lower bound exceeds upper bound')
