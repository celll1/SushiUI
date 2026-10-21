"""Owned Qwen components and self-contained MOSS Full checkpoints."""
import json
from pathlib import Path
import torch

FORMAT='language-full-v1'
VISION_FORMAT='qwen-full-v2'
EXECUTION='moss_full_text_execution'
PREFIX='text_encoder.'


def read_record(path):
    from core.models.common.single_file_format import read_metadata
    from core.models.common.convrot_export import read_safetensors_header
    entry=Path(path)
    if entry.is_dir():
        root=entry/'transformer' if (entry/'transformer/config.json').is_file() else entry
        index=root/'diffusion_pytorch_model.safetensors.index.json'
        entry=index if index.is_file() else root/'diffusion_pytorch_model.safetensors'
        if not entry.is_file():return None
    metadata=read_metadata(str(entry))
    keys=json.loads(entry.read_text(encoding='utf-8-sig'))['weight_map'] if entry.name.endswith('.index.json') else read_safetensors_header(str(entry))[0]
    from .external_artifact import inspect_source
    from .external_vision import PREFIX as VISION_PREFIX
    inspect_source(entry)
    bundled=any(key.startswith(PREFIX) and not key.startswith(VISION_PREFIX) for key in keys)
    marker=metadata.get('moss_full_text')
    if bundled != bool(marker):raise ValueError('MOSS full text declaration/tensor mismatch')
    if not bundled:
        if EXECUTION in metadata:raise ValueError('Orphan MOSS Qwen execution declaration')
        return None
    if marker not in (FORMAT,VISION_FORMAT):raise ValueError('Unsupported MOSS full text format')
    if not {'moss_full_text_config','moss_full_text_scope','moss_full_text_source_sha256','moss_full_text_tokenizer_sha256'} <= set(metadata):
        raise ValueError('Incomplete MOSS full text metadata')
    from .text import text_config
    config=json.loads(metadata['moss_full_text_config']);text_config(config)
    scope=json.loads(metadata['moss_full_text_scope'])
    required={'train_unet','train_adapter','train_text_encoder'}|({'train_image_encoder'} if marker==VISION_FORMAT else set())
    if set(scope)!=required or any(type(value) is not bool for value in scope.values()):
        raise ValueError('Invalid MOSS full text ownership')
    identity=metadata['moss_full_text_source_sha256']
    if len(identity)!=64 or any(char not in '0123456789abcdef' for char in identity):raise ValueError('Invalid MOSS full text source identity')
    packed=sorted(key.removeprefix(PREFIX).removesuffix('.weight_scale') for key in keys if key.startswith(PREFIX) and key.endswith('.weight_scale'))
    execution=None
    if EXECUTION in metadata:
        try:execution=json.loads(metadata[EXECUTION])
        except (TypeError,ValueError) as error:raise ValueError('Invalid MOSS Qwen execution JSON') from error
    if packed:
        if marker!=VISION_FORMAT or scope['train_text_encoder']:
            raise ValueError('Packed bundled MOSS language weights must be frozen in qwen-full-v2')
        from .text import eligible_text_linears
        if set(packed)-set(eligible_text_linears(config)):
            raise ValueError('Invalid packed MOSS Qwen targets')
        from .execution import validate_record,FORMAT as DECODED_FORMAT
        validate_record(execution,packed)
        if execution['format']!=DECODED_FORMAT:
            raise ValueError('MOSS packed Qwen requires decoded-weight execution; optimized DiT formats are unsupported')
    elif execution is not None:raise ValueError('Orphan MOSS Qwen execution declaration')
    return dict(format=marker,config=config,scope=scope,source_sha256=identity,
        tokenizer_sha256=metadata['moss_full_text_tokenizer_sha256'],entry=entry,execution=execution)


def tokenizer_digest(path):
    import hashlib
    from .relora import file_digest
    result=hashlib.sha256()
    for name in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json',
            'tokenizer.model','spiece.model','vocab.txt','vocab.json','merges.txt','chat_template.jinja'):
        file=Path(path)/name
        if file.is_file():result.update((name+file_digest(file)).encode())
    return result.hexdigest()


def validate_tokenizer(record,path):
    if record is not None and record['tokenizer_sha256']!=tokenizer_digest(path):
        raise ValueError('MOSS full text requires its saved tokenizer identity')


def align_cpu_storage(model):
    # CPU reduction order can depend on safetensors storage alignment.
    for parameter in model.parameters():
        if parameter.device.type=='cpu' and (parameter.data_ptr()%64 or not parameter.is_contiguous()):
            parameter.data=parameter.detach().clone(memory_format=torch.contiguous_format)


def load_encoder(record,dtype):
    from .text import build_text_encoder
    from .model import read_weight_state
    from .external_vision import PREFIX as VISION_PREFIX
    state,quant=read_weight_state(record['entry'],dtype=dtype,key_filter=lambda key:key.startswith(PREFIX) and not key.startswith(VISION_PREFIX))
    local={key.removeprefix(PREFIX):value for key,value in state.items()}
    model=build_text_encoder(record['config'])
    if quant:
        if record.get('format')!=VISION_FORMAT:raise ValueError('Bundled MOSS full text weights must be floating')
        from core.models.common.convrot_int8_linear import swap_linears_to_convrot_int8
        swap_linears_to_convrot_int8(model,local,{name.removeprefix(PREFIX):value for name,value in quant.items()} if isinstance(quant,dict) else [name.removeprefix(PREFIX) for name in quant],dtype)
    model.load_state_dict(local,strict=True,assign=True)
    if quant:configure_packed_language(model)
    align_cpu_storage(model)
    return model.eval()


def owns_body(trainer):
    return bool(trainer.train_unet or trainer.config.get('train_adapter') is True)


def scope(trainer):
    from .text_adapters import ownership
    result=dict(ownership(trainer),train_text_encoder=bool(trainer.train_text_encoder))
    from .vision_training import active
    if active(trainer) or (getattr(trainer,'moss_full_text_record',None) or {}).get('format')==VISION_FORMAT:
        result['train_image_encoder']=active(trainer)
    return result


def bind_frozen_conditioner(trainer):
    import hashlib
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    from .relora import base_digest
    record=trainer.moss_full_text_record
    recipe=dict(format=record.get('format',FORMAT) if record is not None else 'external-qwen-frozen-v1',payload_sha256=base_digest(trainer.text_encoder),
        tokenizer_sha256=record['tokenizer_sha256'] if record is not None else tokenizer_digest(trainer.moss_image_component_paths['tokenizer']),max_sequence_length=trainer.config.get(
            'moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']),
        weight_dtype=str(trainer.weight_dtype),training_dtype=str(trainer.training_dtype),mixed_precision=trainer.mixed_precision)
    if record is None:
        recipe['config_sha256']=hashlib.sha256(json.dumps(trainer.text_encoder.config.to_dict(),sort_keys=True).encode()).hexdigest()
        trainer._moss_external_conditioner_cache_recipe=recipe
    else:trainer._moss_frozen_text_recipe=recipe
    prefix='moss-full-text:' if record is not None else 'moss-frozen-text:'
    trainer._text_conditioner_cache_signature=prefix+hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()


def prepare(trainer):
    from .text_adapters import bind_frozen_identity
    record=getattr(trainer,'moss_full_text_record',None)
    if record is not None:
        trainer._moss_text_base_sha256=record['source_sha256']
        if trainer.resume_from_checkpoint and record['scope']!=scope(trainer):
            raise ValueError('MOSS full text continuation requires the same component ownership')
    from .vision_training import active,prepare as prepare_vision
    vision=active(trainer)
    if trainer.train_text_encoder or vision or record is not None:align_cpu_storage(trainer.transformer)
    encoder=trainer.text_encoder
    encoder.requires_grad_(False).eval()
    if trainer.train_text_encoder:
        bind_frozen_identity(trainer)
        from core.training.adapters.base_adapter import reject_quantized_base
        from core.models.common.convrot_int8_linear import materialize_convrot_linears
        if trainer.config.get('full_finetune_dequantize_int8_base'):
            materialize_convrot_linears(encoder,trainer.weight_dtype)
        reject_quantized_base(encoder.language_model,model_label='MOSS Qwen full fine-tuning')
        align_cpu_storage(encoder.language_model)
        encoder.language_model.requires_grad_(True).train()
        if trainer.gradient_checkpointing:encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if vision:
        bind_frozen_identity(trainer)
        configure_packed_language(encoder)
        prepare_vision(trainer)
        encoder.language_model.train()
        if trainer.gradient_checkpointing:encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    elif not trainer.train_text_encoder and record is not None:
        if getattr(trainer,'_moss_frozen_text_recipe',{}).get('format')!=record.get('format',FORMAT):bind_frozen_conditioner(trainer)


def export_metadata(trainer):
    from .vision_training import active
    if not trainer.train_text_encoder and not active(trainer) and getattr(trainer,'moss_full_text_record',None) is None:return {}
    from .text_adapters import bind_frozen_identity
    version=VISION_FORMAT if 'train_image_encoder' in scope(trainer) else FORMAT
    result=dict(moss_full_text=version,moss_full_text_config=json.dumps(trainer.text_encoder.config.to_dict()),
        moss_full_text_scope=json.dumps(scope(trainer),sort_keys=True),moss_full_text_source_sha256=bind_frozen_identity(trainer),
        moss_full_text_tokenizer_sha256=tokenizer_digest(trainer.moss_image_component_paths['tokenizer']))
    packed=packed_language(trainer.text_encoder)
    if packed:
        if version!=VISION_FORMAT or trainer.train_text_encoder or not all(module._force_dequant for module in packed.values()):
            raise ValueError('MOSS packed Qwen export requires its frozen decoded execution contract')
        result[EXECUTION]=json.dumps(dict(format='convrot-decoded-weight-v1',targets=sorted(packed)),sort_keys=True)
    return result


def packed_language(encoder):
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    return {name:module for name,module in encoder.named_modules() if isinstance(module,ConvRotInt8Linear)}


def configure_packed_language(encoder):
    for name,module in packed_language(encoder).items():
        if not name.startswith('language_model.layers.'):
            raise ValueError('MOSS bundled packed Qwen only supports frozen language layers')
        module._force_dequant=True
