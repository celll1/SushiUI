"""Source-bound frozen local refiners for MOSS adapter and Control training."""
import json
import re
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
    if config.get('blocks_to_swap',defaults['blocks_to_swap']) or config.get('loras') or config.get('controlnets'):
        raise ValueError('MOSS adapter refiner requires resident execution without auxiliary adapters')
    if config.get('fp8_base_dtype',defaults['fp8_base_dtype']) not in (None,''):
        raise ValueError('MOSS frozen adapter refiner requires a floating DiT')
    if config.get('qwen_convrot_training_forward',defaults['qwen_convrot_training_forward']) not in ('auto','dequant'):
        raise ValueError('MOSS frozen adapter refiner requires decoded ConvRot execution')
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
    if (not isinstance(value,dict) or set(value)!={'format','manifest_sha256','weights_sha256'}
            or value['format']!='moss-frozen-refiner-v1' or any(not isinstance(value[k],str)
            or re.fullmatch('[0-9a-f]{64}',value[k]) is None for k in ('manifest_sha256','weights_sha256'))):
        raise ValueError('Invalid MOSS frozen-refiner declaration')
    return value


def validate_metadata(metadata,model,*,required=False):
    record=read(metadata)
    if record is None:
        if required and getattr(model,'latent_detail_refiner',None) is not None:
            raise ValueError('MOSS adapter continuation requires its frozen-refiner declaration')
        return
    if record!=declaration(model):raise ValueError('MOSS adapter frozen-refiner source differs')


def configure(trainer):
    model=trainer.transformer
    validate_options(trainer.config)
    from core.adapters import count_quantized_linears
    if count_quantized_linears(model):
        from .execution import metadata_for
        from .convrot_training import packed
        if count_quantized_linears(model)!=len(packed(model)) or not metadata_for(model):
            raise ValueError('MOSS frozen adapter refiner requires declared decoded ConvRot or a floating DiT')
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
    module=getattr(model,'latent_detail_refiner',None)
    if (module is None or model.local_refiner_training_mode!='base_only'
            or any(p.requires_grad for p in module.parameters())
            or canonical_digest(model.local_refiner_manifest)!=record['manifest_sha256']):
        raise ValueError('MOSS frozen-refiner training ownership or manifest changed')
    from core.adapters import count_quantized_linears
    if count_quantized_linears(model):
        from .execution import metadata_for
        from .convrot_training import packed
        layers=packed(model)
        if count_quantized_linears(model)!=len(layers) or not metadata_for(model):
            raise ValueError('MOSS frozen-refiner training requires declared decoded ConvRot')
        if any(value.requires_grad for layer in layers.values() for value in (*layer.parameters(),*layer.buffers())):
            raise ValueError('MOSS frozen-refiner ConvRot storage must remain frozen')
    return True


def metadata(trainer):
    model=trainer.transformer;record=getattr(model,ATTR,None)
    if record is None:return {}
    permitted(model)
    if record!=declaration(model):raise ValueError('MOSS frozen-refiner weights changed during adapter training')
    return {KEY:json.dumps(record,sort_keys=True)}
