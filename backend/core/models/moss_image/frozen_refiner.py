"""Source-bound frozen local refiners for MOSS adapter and Control training."""
import json
import re
import torch
from core.models.components.local_refiner import canonical_digest

KEY='moss_frozen_refiner'
ATTR='_moss_frozen_refiner'
METHODS=('lora','relora','controlnet')


def validate_options(config):
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    request=config.get('latent_refiner',defaults['latent_refiner'])
    if request!='inherit':raise ValueError('MOSS adapter refiner requires equipped inherit without attach/removal')
    explicit=config.get('_local_refiner_mode_explicit','latent_refiner_training_mode' in config)
    if explicit and config.get('latent_refiner_training_mode',defaults['latent_refiner_training_mode'])!='base_only':
        raise ValueError('MOSS adapter refiner requires frozen base_only mode')
    streaming_policy(config)
    if config.get('loras') or config.get('controlnets'):
        raise ValueError('MOSS adapter refiner cannot combine auxiliary adapters')
    from .fp8_base import settings as fp8_settings
    fp8_settings(config,config.get('training_method',defaults['training_method']))
    from .convrot_training import settings as convrot_settings
    convrot_settings(config,config.get('training_method',defaults['training_method']))
    for name in ('fbcache_enable','spectrum_enable'):
        if config.get(name):raise ValueError('MOSS adapter refiner cannot use training prediction caches')


def declaration(model):
    module=getattr(model,'latent_detail_refiner',None)
    manifest=getattr(model,'local_refiner_manifest',None)
    if module is None or manifest is None:raise ValueError('MOSS frozen-refiner artifact requires its equipped source')
    from .relora import base_digest
    return dict(format='moss-frozen-refiner-v1',manifest_sha256=canonical_digest(manifest),weights_sha256=base_digest(module))


def read(metadata):
    if KEY not in metadata:return None
    try:value=json.loads(metadata[KEY])
    except (TypeError,ValueError) as exc:raise ValueError('Invalid MOSS frozen-refiner JSON') from exc
    validate_declaration(value)
    return value


def validate_declaration(value):
    if (not isinstance(value,dict) or set(value)!={'format','manifest_sha256','weights_sha256'}
            or value['format']!='moss-frozen-refiner-v1' or any(not isinstance(value[k],str)
            or re.fullmatch('[0-9a-f]{64}',value[k]) is None for k in ('manifest_sha256','weights_sha256'))):
        raise ValueError('Invalid MOSS frozen-refiner declaration')


def validate_metadata(metadata,model,*,required=False):
    record=read(metadata)
    if record is None:
        if required and getattr(model,'latent_detail_refiner',None) is not None:
            raise ValueError('MOSS adapter continuation requires its frozen-refiner declaration')
        return
    if record!=declaration(model):raise ValueError('MOSS adapter frozen-refiner source differs')


def configure(trainer):
    model=trainer.transformer
    from .partition_offload import trainer_method
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    validate_options(dict(trainer.config,training_method=trainer_method(trainer),
        blocks_to_swap=getattr(trainer,'blocks_to_swap',trainer.config.get('blocks_to_swap',defaults['blocks_to_swap']))))
    from core.adapters import count_quantized_linears
    if count_quantized_linears(model):
        from .execution import metadata_for
        from .convrot_training import packed
        if count_quantized_linears(model)!=len(packed(model)) or not metadata_for(model):
            raise ValueError('MOSS frozen adapter refiner requires declared decoded ConvRot or a floating DiT')
    validate_fp8(model,exact=True)
    module=getattr(model,'latent_detail_refiner',None)
    if module is None:raise ValueError('MOSS frozen adapter refiner requires an equipped source')
    from .local_refiner import resolve_profile
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    profile,width=resolve_profile(trainer.config.get('latent_refiner_profile',defaults['latent_refiner_profile']),
        trainer.config.get('latent_refiner_width',defaults['latent_refiner_width']),saved=module.spec)
    if width!=module.spec.width:
        raise ValueError('MOSS frozen adapter refiner cannot change its width')
    if getattr(trainer,'gradient_checkpointing',False):model.enable_gradient_checkpointing()
    module.requires_grad_(False)
    model.local_refiner_training_mode='base_only'
    trainer.config['latent_refiner_training_mode']='base_only'
    setattr(model,ATTR,declaration(model))


def permitted(model):
    record=getattr(model,ATTR,None)
    if record is None:return False
    validate_declaration(record)
    module=getattr(model,'latent_detail_refiner',None)
    manifest=getattr(model,'local_refiner_manifest',None)
    if (module is None or getattr(model,'local_refiner_training_mode',None)!='base_only'
            or any(p.requires_grad for p in module.parameters())
            or manifest is None or manifest_digest(manifest)!=record['manifest_sha256']):
        raise ValueError('MOSS frozen-refiner training ownership or manifest changed')
    from core.adapters import count_quantized_linears
    if count_quantized_linears(model):
        from .execution import metadata_for
        from .convrot_training import packed,refiner_execution
        layers=packed(model)
        if count_quantized_linears(model)!=len(layers) or not (metadata_for(model) or refiner_execution(model)):
            raise ValueError('MOSS frozen-refiner training requires declared decoded or optimized ConvRot')
        if any(value.requires_grad for layer in layers.values() for value in (*layer.parameters(),*layer.buffers())):
            raise ValueError('MOSS frozen-refiner ConvRot storage must remain frozen')
    validate_fp8(model)
    return True


def manifest_digest(manifest):
    try:return canonical_digest(manifest)
    except (TypeError,ValueError) as exc:
        raise ValueError('Invalid MOSS frozen-refiner manifest') from exc


def metadata(trainer):
    model=trainer.transformer;record=getattr(model,ATTR,None)
    if record is None:return {}
    permitted(model)
    validate_fp8(model,exact=True)
    if getattr(model,'_moss_fp8_record',None)!=getattr(trainer,'_moss_fp8_record',None):
        raise ValueError('MOSS frozen-refiner FP8 trainer/model declarations differ')
    if record!=declaration(model):raise ValueError('MOSS frozen-refiner weights changed during adapter training')
    return {KEY:json.dumps(record,sort_keys=True)}


def validate_fp8(model,*,exact=False):
    from . import fp8_base as fp8
    from core.adapters.composite import named_modules_outside_adapters,is_adapter_covered
    layers={}
    for name,module in named_modules_outside_adapters(model):
        base=module.original_module if is_adapter_covered(module) else module
        if isinstance(base,fp8.FrozenFP8Linear):layers[name]=base
    record=getattr(model,'_moss_fp8_record',None)
    if not layers and record is None:return
    if exact and record is not None:fp8.read_record({fp8.KEY:json.dumps(record)})
    if (not isinstance(record,dict) or not isinstance(record.get('targets'),dict)
            or not isinstance(record.get('float_targets',[]),list)
            or any(not isinstance(path,str) for path in (*record['targets'],*record.get('float_targets',[])))
            or set(layers)!=set(record['targets']) or not isinstance(record.get('dtype'),str) or record['dtype'] not in fp8.DTYPES
            or sorted([*record['targets'],*record.get('float_targets',[])])!=fp8.native_paths(model)):
        raise ValueError('MOSS frozen-refiner FP8 target inventory differs')
    for path,layer in layers.items():
        entry=record['targets'][path]
        function=entry.get('function') if isinstance(entry,dict) else None
        shape=function.get('shape') if isinstance(function,dict) else None
        if (not isinstance(shape,list) or len(shape)!=2 or any(type(n) is not int or n<1 for n in shape)):
            raise ValueError('MOSS frozen-refiner FP8 function declaration differs: '+path)
        if (layer.weight.dtype!=fp8.DTYPES[record['dtype']]
                or list(layer.weight.shape)!=shape
                or layer.weight_scale.dtype!=torch.float32
                or layer.weight_scale.shape!=(layer.out_features,)
                or any(value.requires_grad for value in (*layer.parameters(),*layer.buffers()))):
            raise ValueError('MOSS frozen-refiner FP8 storage/ownership differs: '+path)
        if exact:
            from .fp8_full import validate_function
            validate_function(layer.weight,layer.weight_scale,layer.bias,record['targets'][path]['function'])


def streaming_policy(config):
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    if not config.get('blocks_to_swap',defaults['blocks_to_swap']):return None
    method=config.get('training_method',defaults['training_method'])
    frozen=config.get('block_swap_h2d_only',defaults['block_swap_h2d_only'])
    if method in ('lora','controlnet') and frozen:return 'h2d-only'
    from .partition_offload import policy
    if method=='relora' and not frozen and policy(config,method)=='merge-refresh':return 'merge-refresh'
    raise ValueError('MOSS frozen adapter refiner requires H2D-only LoRA/Control or conventional ReLoRA merge-refresh')
