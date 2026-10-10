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
    pending = ('train_text_encoder', 'train_image_encoder', 'train_vision_encoder',
               'use_reference_images', 'gradient_routing_ve')
    for key in pending:
        if options.get(key, TRAINING_DEFAULTS[key]):
            raise ValueError(f'Iris {key} integration is pending; no matching training component is wired')
    if options.get('vision_encoder_path', TRAINING_DEFAULTS['vision_encoder_path']):
        raise ValueError('Iris vision_encoder_path integration is pending; diagnostic reference_image_path '
                         'does not use a vision encoder')


def validate_training_options(options):
    validate_training_objective(options)
    from core.training.compile_rng import MODES
    mode = options.get("torch_compile", TRAINING_DEFAULTS["torch_compile"])
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("Iris torch_compile requires a supported compilation mode")
    dynamic = options.get("torch_compile_dynamic", TRAINING_DEFAULTS["torch_compile_dynamic"])
    if dynamic is not None and type(dynamic) is not bool:
        raise ValueError("Iris torch_compile_dynamic requires a boolean or null")
    for key in ("cpu_offload_checkpointing", "async_cpu_offload_checkpointing"):
        if type(options.get(key, TRAINING_DEFAULTS[key])) is not bool:
            raise ValueError(f"Iris {key} requires a boolean")
    validate_training_components(options)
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
    if options.get('blocks_to_swap',TRAINING_DEFAULTS['blocks_to_swap']):
        raise ValueError('Iris stochastic depth with Block Swap is pending; set blocks_to_swap=0')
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
    if ratio and options.get('blocks_to_swap',TRAINING_DEFAULTS['blocks_to_swap']):
        raise ValueError('Iris TREAD with Block Swap is pending; set blocks_to_swap=0')
