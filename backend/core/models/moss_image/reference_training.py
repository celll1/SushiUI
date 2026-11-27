"""Native image conditioning with checkpoint-bound reference sources."""
import hashlib
import json
from pathlib import Path
from PIL import Image
from .reference_buffer import serialized
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.resume_batch_plan import REFERENCE_IDENTITY

from .reference_contract import KEY,CONDITIONING_KEY,FORMAT,FIELDS,read,read_conditioning


def active(trainer):return bool(trainer.config.get('use_reference_images',D['use_reference_images']))


def validate_config(config):
    value=config.get('use_reference_images',D['use_reference_images'])
    if type(value) is not bool:raise ValueError('MOSS use_reference_images must be boolean')
    if not value:return
    mode=config.get('text_encoding_mode',D['text_encoding_mode'])
    if mode not in ('onthefly_gpu','pre_encoded_cache','swap_onthefly','cpu_prefetch'):
        raise ValueError('Invalid MOSS native reference encoding mode')
    if mode!='onthefly_gpu' and (config.get('train_text_encoder',D['train_text_encoder']) or config.get('train_image_encoder',D['train_image_encoder'])):
        raise ValueError('MOSS reference buffers and caches require a frozen Qwen encoder')
    if config.get('danbooru_aug_enable',D['danbooru_aug_enable']) and config.get('resume_dataset_change_policy',D['resume_dataset_change_policy'])=='rebase_remaining':
        raise ValueError('MOSS online native references require a fixed dataset selection')
    if config.get('_moss_reference_resume_pending',False):return
    path=config.get('base_model_path') or config.get('model_path')
    if path:
        from .external_reference import source
        if source(config) is not None:
            if config.get('train_image_encoder',D['train_image_encoder']):
                raise ValueError('MOSS external SigLIP2 references do not execute native Qwen vision updates')
            return
        from .reference_processor import inspect
        try:inspect(path,text_encoder_path=config.get('text_encoder_path'))
        except OSError as exc:
            raise ValueError('MOSS native references require a valid local reference_processor bundle') from exc


def _processor(trainer):
    from .external_reference import processor as external_processor
    external=external_processor(trainer)
    if external is not None:return external
    processor=getattr(trainer,'_moss_reference_processor',None)
    if processor is None:
        from .reference_processor import load
        processor,receipt=load(dict(component_paths=trainer.moss_image_component_paths,
            text_encoder=trainer.text_encoder,tokenizer=trainer.tokenizer))
        trainer._moss_reference_processor=processor;trainer._moss_reference_processor_receipt=receipt
    from .reference_processor import _read,bundle_path
    _,record=_read(bundle_path(trainer.moss_image_component_paths))
    receipt=trainer._moss_reference_processor_receipt
    if record['processor_sha256']!=receipt['processor_sha256']:
        raise ValueError('MOSS reference processor changed during training')
    return processor,receipt


def stable_recipe(trainer):
    if not active(trainer):return None
    _,receipt=_processor(trainer)
    from .external_reference import FORMAT as EXTERNAL_FORMAT,POLICY
    from .external_vision import FORMAT as EXTERNAL_PROCESSOR
    external=receipt['format']==EXTERNAL_PROCESSOR
    from .external_training import active as mutable_external
    from .reference_contract import MUTABLE_FORMAT,lineage_effective
    mutable=external and mutable_external(trainer)
    if mutable:receipt=dict(receipt,effective_sha256=lineage_effective(receipt))
    return dict(format=MUTABLE_FORMAT if mutable else EXTERNAL_FORMAT if external else FORMAT,processor_sha256=receipt['processor_sha256'],effective_sha256=receipt['effective_sha256'],
        null_policy='drop-caption-and-references-v1',reference_policy=POLICY if external else 'native-full-image-v1')


def metadata(trainer):
    current=stable_recipe(trainer)
    if current is not None:return {KEY:json.dumps(current,sort_keys=True)}
    inherited=getattr(trainer,'_moss_reference_inherited_recipe',None)
    return {} if inherited is None else {CONDITIONING_KEY:json.dumps(inherited,sort_keys=True)}


def validate_resume(trainer,values,*,initializing=False):
    saved=read(values);current=stable_recipe(trainer)
    from .reference_contract import EXTERNAL_FORMAT,MUTABLE_FORMAT
    transfer=initializing and saved is not None and current is not None and {saved['format'],current['format']}=={EXTERNAL_FORMAT,MUTABLE_FORMAT}
    if transfer:validate_generation([saved],_processor(trainer)[1])
    if saved!=current and not transfer and not (initializing and (saved is None or current is None)):
        raise ValueError('MOSS continuation requires the same reference mode and processor')
    inherited=read_conditioning(values)
    if inherited is not None:trainer._moss_reference_inherited_recipe=inherited


def validate_generation(recipes,receipt):
    for recipe in recipes:
        if recipe is None:continue
        from .reference_contract import MUTABLE_FORMAT,lineage_effective
        actual=dict(receipt,effective_sha256=lineage_effective(receipt)) if recipe['format']==MUTABLE_FORMAT else receipt
        if any(recipe[key]!=actual[key] for key in ('processor_sha256','effective_sha256')):
            raise ValueError('MOSS reference generation requires the processor used by its trained artifact')


def paths(item):
    values=item.get('reference_images')
    if values is None:values=[]
    if not isinstance(values,(list,tuple)) or any(not isinstance(value,(str,Path)) for value in values):
        raise ValueError('MOSS reference_images must be an ordered list of local paths')
    parent=Path(item['image_path']).resolve().parent
    return tuple(str((Path(value) if Path(value).is_absolute() else parent/Path(value)).resolve()) for value in values)


def load_images(values):
    from .reference_processor import snapshot_images
    images=[]
    try:
        for path in values:
            with Image.open(path) as image:images.append(image.convert('RGB'))
        return snapshot_images(images)
    except (OSError,ValueError) as exc:raise ValueError('MOSS reference image is unavailable or invalid') from exc


def configure(trainer,datasets,enabled,*,resume_policy=None):
    trainer.config['use_reference_images']=bool(enabled)
    policy=resume_policy if resume_policy is not None else trainer.config.get('resume_dataset_change_policy',D['resume_dataset_change_policy'])
    trainer._moss_reference_ledger=policy=='rebase_remaining'
    trainer._moss_reference_bindings={};trainer._moss_reference_sources={}
    trainer._moss_online_reference_bindings=set()
    trainer._moss_reference_dataset_sha256=None
    for dataset in datasets:
        for item in dataset.items:item.pop(REFERENCE_IDENTITY,None)
    if not enabled:return
    from .reference_buffer import initialize
    initialize(trainer)
    _processor(trainer)
    from .external_artifact import current as external_vision
    if external_vision(trainer) is None:
        from .full_text import align_cpu_storage
        align_cpu_storage(trainer.text_encoder.visual)
    manifest=[]
    for dataset in datasets:
        for item in dataset.items:
            if item.get('_ve_reconstruction_mode'):
                raise ValueError('MOSS native references require explicit pairing, not target-image fallback')
            references=paths(item)
            key=(str(dataset.unique_id),str(Path(item['image_path']).resolve()))
            if key in trainer._moss_reference_bindings and trainer._moss_reference_bindings[key]!=references:
                raise ValueError('MOSS target has ambiguous reference pairing')
            trainer._moss_reference_bindings[key]=references
            _,rows=load_images(references)
            for path,row in zip(references,rows):
                if path in trainer._moss_reference_sources and trainer._moss_reference_sources[path]!=row:
                    raise ValueError('MOSS reference image changed while binding the dataset')
                trainer._moss_reference_sources[path]=row
            if trainer._moss_reference_ledger:item[REFERENCE_IDENTITY]=source_identity(references,rows)
            manifest.append([*key,list(zip(references,rows))])
    from .vision_training import active as vision_active
    from .external_training import active as external_active
    if (vision_active(trainer) or external_active(trainer)) and not trainer._moss_reference_sources:
        raise ValueError('MOSS visual updates require at least one explicitly paired reference')
    trainer._moss_reference_dataset_sha256=hashlib.sha256(json.dumps(sorted(manifest),sort_keys=True).encode()).hexdigest()


def recipe(trainer):
    value=stable_recipe(trainer)
    if value is not None:
        result=(dict(value,source_manifest='moss-native-reference-ledger-v1') if getattr(trainer,'_moss_reference_ledger',False)
            else dict(value,dataset_sha256=getattr(trainer,'_moss_reference_dataset_sha256',None)))
        if trainer.config.get('danbooru_aug_enable',D['danbooru_aug_enable']):result['online_items']='moss-native-online-unpaired-v1'
        if trainer.config.get('text_encoding_mode',D['text_encoding_mode'])=='pre_encoded_cache':
            from .reference_cache import FORMAT as cache_format
            result['cache_format']=cache_format
        if trainer.config.get('text_encoding_mode',D['text_encoding_mode']) in ('swap_onthefly','cpu_prefetch'):
            result['buffer_format']='moss-native-reference-buffer-v1'
            result['buffer_mode']=trainer.config['text_encoding_mode']
        return result
    inherited=getattr(trainer,'_moss_reference_inherited_recipe',None)
    return None if inherited is None else dict(format='moss-inherited-reference-v1',conditioning=inherited)


def checked_images(trainer,item,dataset_id):
    key=(str(dataset_id),str(Path(item['image_path']).resolve()));references=paths(item)
    if item.get('_moss_online'):
        _online_source(trainer,item)
        if (key[1],item['_moss_online_identity']) not in getattr(trainer,'_moss_online_reference_bindings',set()):
            raise ValueError('MOSS online reference item is not bound to an owned journal')
        return [],[]
    if trainer._moss_reference_bindings.get(key)!=references:raise ValueError('MOSS reference pairing changed during training')
    images,rows=load_images(references)
    if any(trainer._moss_reference_sources.get(path)!=row for path,row in zip(references,rows)):
        raise ValueError('MOSS reference image content changed during training')
    return images,rows


def _online_source(trainer,item):
    if (not trainer.config.get('danbooru_aug_enable',D['danbooru_aug_enable']) or not item.get('_moss_online')
            or paths(item) or item.get('_ve_reconstruction_mode')):
        raise ValueError('MOSS online items must have no implicit or supplied references')
    identity=item.get('_moss_online_identity')
    if not isinstance(identity,str) or not identity.startswith('danbooru://'):raise ValueError('Invalid MOSS online reference identity')
    from .online_crop import _path
    post,sha=identity[len('danbooru://'):].split('/',1)
    expected=_path(trainer,sha,int(post))
    if expected.resolve()!=Path(item['image_path']).resolve():raise ValueError('MOSS online reference item differs from its owned media')


def bind_online(trainer,item):
    if active(trainer):
        _online_source(trainer,item)
        bindings=getattr(trainer,'_moss_online_reference_bindings',None)
        if bindings is None:raise ValueError('MOSS native references are not configured for online items')
        bindings.add((str(Path(item['image_path']).resolve()),item['_moss_online_identity']))
    return item


def source_identity(references,rows):
    return hashlib.sha256(json.dumps(list(zip(references,rows)),sort_keys=True).encode()).hexdigest()


def refresh(trainer,datasets):
    if not active(trainer) or not getattr(trainer,'_moss_reference_ledger',False):return
    for dataset in datasets:
        for item in dataset.items:
            _,rows=checked_images(trainer,item,dataset.unique_id)
            item[REFERENCE_IDENTITY]=source_identity(paths(item),rows)


@serialized
def encode_item(trainer,item,dataset_id,caption,*,requires_grad,cfg_null=False):
    processor,_=_processor(trainer)
    images,_=checked_images(trainer,item,dataset_id)
    from .external_artifact import current as external_vision
    if external_vision(trainer) is not None:
        from .external_reference import encode
        embeds,mask=encode(trainer,[caption],[images],requires_grad=requires_grad,drop_mask=[cfg_null],reconstruction_mask=[bool(item.get('_ve_reconstruction_mode'))])
        return embeds,mask[0]
    from .conditioning import encode_prompts
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    device=next(trainer.text_encoder.parameters()).device
    extra={} if cfg_null or not images else dict(reference_images=[images],processor=processor)
    from .vision_training import active as vision_active
    from contextlib import nullcontext
    import torch
    precision=(torch.autocast(device_type=device.type,dtype=trainer.training_dtype)
        if requires_grad and vision_active(trainer) and trainer.mixed_precision else nullcontext())
    with precision:
        embeds,mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,['' if cfg_null else caption],device=device,
            max_sequence_length=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']),
            requires_grad=requires_grad,**extra)
    if requires_grad and vision_active(trainer) and not embeds.requires_grad:
        # Image-less/null exposures have no visual parameter path.
        embeds.requires_grad_(True)
    return embeds,mask[0]
