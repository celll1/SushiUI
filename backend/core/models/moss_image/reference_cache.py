"""Content-bound frozen multimodal Qwen rows, published as atomic cache entries."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4
import torch
from safetensors import safe_open,SafetensorError
from safetensors.torch import save_file
from . import reference_training as refs
from api.param_defaults import MOSS_IMAGE_OPTIONS

FORMAT='moss-native-reference-cache-v1'


def _canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'))


def _digest(tensors):
    digest=hashlib.sha256()
    for key,value in sorted(tensors.items()):
        value=value.detach().cpu().contiguous()
        digest.update(_canonical([key,str(value.dtype),list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _recipe(trainer,item,dataset_id,caption,cfg_null):
    if trainer.train_text_encoder:raise ValueError('MOSS reference caches require frozen Qwen weights')
    _,rows=refs.checked_images(trainer,item,dataset_id)
    conditioner=getattr(trainer,'_text_conditioner_cache_signature',None)
    if not conditioner:raise ValueError('MOSS reference cache requires a frozen conditioner identity')
    return dict(format=FORMAT,conditioner=conditioner,processor=refs.stable_recipe(trainer),
        dataset=str(dataset_id),target=str(Path(item['image_path']).resolve()),
        references=list(zip(refs.paths(item),rows)),caption='' if cfg_null else caption,cfg_null=bool(cfg_null))


def _path(cache_dirs,dataset_id,recipe):
    root=Path(cache_dirs[dataset_id])/'native_references_v1'
    return root/(hashlib.sha256(_canonical(recipe).encode()).hexdigest()+'.safetensors')


def _validate(trainer,tensors):
    if set(tensors)!={'embeds','mask'}:raise ValueError('Invalid MOSS reference cache tensors')
    embeds,mask=tensors['embeds'],tensors['mask']
    if (embeds.ndim!=3 or embeds.shape[0]!=1 or embeds.shape[2]!=trainer.transformer.config.text_dim
            or not embeds.is_floating_point() or not torch.isfinite(embeds).all()
            or mask.dtype!=torch.bool or mask.shape!=embeds.shape[1:2] or not mask.all()):
        raise ValueError('Invalid MOSS reference cache shape, values or mask')
    if not 1<=embeds.shape[1]<=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']):
        raise ValueError('Invalid MOSS reference cache token count')


def _read(trainer,path,recipe):
    if not path.is_file():return None
    try:
        with safe_open(str(path),framework='pt',device='cpu') as handle:
            metadata=handle.metadata() or {}
            tensors={key:handle.get_tensor(key) for key in handle.keys()}
        _validate(trainer,tensors)
        if metadata.get('recipe')!=_canonical(recipe) or metadata.get('payload_sha256')!=_digest(tensors):
            return None
        return tensors['embeds'],tensors['mask']
    except (OSError,ValueError,RuntimeError,SafetensorError):return None


def _publish(trainer,path,recipe,embeds,mask):
    tensors=dict(embeds=embeds.detach().cpu().contiguous(),mask=mask.detach().cpu().contiguous())
    _validate(trainer,tensors)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.'+uuid4().hex+'.tmp')
    try:
        save_file(tensors,str(temporary),metadata=dict(recipe=_canonical(recipe),payload_sha256=_digest(tensors)))
        trainer._check_stop_requested()
        os.replace(temporary,path)
    finally:temporary.unlink(missing_ok=True)
    return tensors['embeds'],tensors['mask']


def _encode(trainer,item,dataset_id,caption,cfg_null,path,recipe):
    trainer._check_stop_requested()
    embeds,mask=refs.encode_item(trainer,item,dataset_id,caption,requires_grad=False,cfg_null=cfg_null)
    if _recipe(trainer,item,dataset_id,caption,cfg_null)!=recipe:
        raise ValueError('MOSS reference cache source changed during encoding')
    return _publish(trainer,path,recipe,embeds,mask)


def load_item(trainer,item,dataset_id,caption,cache_dirs,*,cfg_null=False):
    recipe=_recipe(trainer,item,dataset_id,caption,cfg_null);path=_path(cache_dirs,dataset_id,recipe)
    cached=_read(trainer,path,recipe)
    if cached is not None:return cached
    from core.training.optimizer_residency import encoder_refill_residency
    with encoder_refill_residency(trainer,text=True,vae=False):
        trainer.move_text_encoder_to_gpu()
        return _encode(trainer,item,dataset_id,caption,cfg_null,path,recipe)


def generate(trainer,datasets,cache_dirs,progress_callback=None):
    from core.training.optimizer_residency import encoder_refill_residency
    main=trainer._main_model_module()
    restore=main is not None and next(main.parameters()).device.type!='cpu'
    with encoder_refill_residency(trainer,text=True,vae=False,restore_main=restore):
        staged=False
        for dataset in datasets:
            for item in dataset.items:
                for cfg_null in (False,True):
                    trainer._check_stop_requested()
                    caption=item.get('caption','');recipe=_recipe(trainer,item,dataset.unique_id,caption,cfg_null)
                    path=_path(cache_dirs,dataset.unique_id,recipe)
                    if _read(trainer,path,recipe) is not None:continue
                    if not staged:trainer.move_text_encoder_to_gpu();staged=True
                    _encode(trainer,item,dataset.unique_id,caption,cfg_null,path,recipe)
