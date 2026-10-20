"""MOSS owns external VE updates independently of Qwen adapters and merges."""
import math
from pathlib import Path
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from .reference_contract import lineage_effective


def active(trainer):return bool(trainer.config.get('train_vision_encoder',D['train_vision_encoder']))


def validate(config):
    for key in ('train_vision_encoder','gradient_routing_ve'):
        if type(config.get(key,D[key])) is not bool:raise ValueError(f'MOSS {key} must be boolean')
    rate=config.get('vision_encoder_lr',D['vision_encoder_lr'])
    if rate is not None and (isinstance(rate,bool) or not isinstance(rate,(int,float)) or not math.isfinite(rate) or rate<0):
        raise ValueError('MOSS vision_encoder_lr must be finite and nonnegative')
    path=config.get('vision_encoder_path')
    selected=config.get('_moss_external_reference_source')
    from .external_artifact import inspect_source
    resumed=selected and inspect_source(selected) is not None
    pending=config.get('_moss_reference_resume_pending',False)
    if path and not resumed and not pending:
        if not isinstance(path,str) or not Path(path).is_file():raise ValueError('MOSS vision_encoder_path must be a local portable safetensors file')
        from core.models.common.single_file_format import read_metadata
        from core.models.common.vision_processor_artifact import KEY
        from safetensors import SafetensorError
        try:metadata=read_metadata(path)
        except (OSError,ValueError,SafetensorError) as exc:raise ValueError('Invalid MOSS external VE source') from exc
        if KEY not in metadata:raise ValueError('MOSS external VE requires a portable processor')
    if not (path or config.get('train_vision_encoder',D['train_vision_encoder']) or config.get('gradient_routing_ve',D['gradient_routing_ve'])):return
    if not config.get('use_reference_images',D['use_reference_images']):raise ValueError('MOSS external VE requires explicit reference conditioning')
    if config.get('train_image_encoder',D['train_image_encoder']):raise ValueError('MOSS external SigLIP2 references do not execute native Qwen vision updates')
    if config.get('train_vision_encoder',D['train_vision_encoder']) and config.get('text_encoding_mode',D['text_encoding_mode'])!='onthefly_gpu':
        raise ValueError('MOSS mutable VE requires live onthefly_gpu encoding')
    if not pending:
        from .external_reference import source
        if source(config) is None:raise ValueError('MOSS external conditioning requires an owned or explicitly selected external VE')


def compatible(left,right):
    return lineage_effective(left)==lineage_effective(right)


def resume_source(trainer):
    loaded=getattr(trainer,'_moss_loading_checkpoint',None) or getattr(trainer,'_loaded_checkpoint_path',None)
    if loaded is not None:return loaded
    requested=getattr(trainer,'resume_from_checkpoint',None)
    if not requested:return None
    from .partition_offload import trainer_method
    method=trainer_method(trainer)
    if method=='controlnet':return trainer._resolve_controlnet_resume_request()
    if method in ('lora','relora'):
        from core.training.lora_trainer import resolve_lora_resume_checkpoint
        return resolve_lora_resume_checkpoint(trainer,requested)
    if method in ('full','full_finetune'):
        if str(requested).lower()=='latest':
            from core.training.base_trainer import _list_checkpoint_entries,_checkpoint_step_from_name,EMA_ENTRY_MARKER,QUARANTINE_ENTRY_MARKER
            paths=_list_checkpoint_entries(trainer.output_dir,exclude_substr=('vision_encoder',EMA_ENTRY_MARKER,QUARANTINE_ENTRY_MARKER))
            return max(paths,key=lambda path:_checkpoint_step_from_name(path.name) or 0) if paths else None
        candidate=trainer.output_dir/requested
        return candidate if candidate.exists() else Path(requested) if Path(requested).exists() else None
    return None


def bootstrap(trainer):
    from .external_artifact import inspect_source,adopt
    resumed=resume_source(trainer)
    if resumed is not None and inspect_source(resumed) is not None:
        adopt(trainer,resumed)
        return
    path=trainer.config.get('vision_encoder_path')
    if not path:return
    from .external_generation import load_source
    from .external_artifact import current
    previous=current(trainer)
    with torch.random.fork_rng(devices=[]):vision=load_source(path,target_dim=trainer.transformer.config.text_dim)
    if previous is not None and previous._moss_external_record!=vision._moss_external_record:
        raise ValueError('MOSS selected external VE differs from the base asset')
    vision.model.requires_grad_(False).eval();vision.header_token.requires_grad_(False)
    trainer._moss_external_vision=vision;trainer._moss_external_source=str(Path(path).resolve())
    trainer._moss_external_expected=vision._moss_external_record


def prepare(trainer,*,train_vision_encoder,vision_encoder_path,vision_encoder_lr,gradient_routing_ve):
    trainer.config.update(train_vision_encoder=train_vision_encoder,vision_encoder_path=vision_encoder_path,
        vision_encoder_lr=vision_encoder_lr,gradient_routing_ve=gradient_routing_ve)
    from .external_artifact import current
    vision=current(trainer)
    if train_vision_encoder and vision is None:raise ValueError('MOSS mutable VE has no owned asset')
    trainer._train_vision_encoder=train_vision_encoder
    trainer._gradient_routing_ve=gradient_routing_ve;trainer._vision_encoder_lr=vision_encoder_lr
    trainer.vision_encoder=vision
    if vision is None:return
    vision.model.requires_grad_(train_vision_encoder).train(train_vision_encoder)
    vision.header_token.requires_grad_(train_vision_encoder)
    if train_vision_encoder:
        vision.model.float();vision.header_token.data=vision.header_token.data.float()
        vision.to(trainer.device)
        for layer in vision.model.encoder.layers:
            bias=layer.self_attn.k_proj.bias
            if bias is not None and not getattr(bias,'_moss_key_bias_gradient',False):
                # Softmax is invariant to uniform key bias; remove cancellation residue.
                bias.register_hook(torch.zeros_like);bias._moss_key_bias_gradient=True
        if trainer.gradient_checkpointing:
            vision.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        owner=torch.nn.Module();owner.add_module('model',vision.model);owner.register_parameter('header_token',vision.header_token)
        from .full_text import align_cpu_storage
        align_cpu_storage(owner)
        align_cpu_storage(trainer.transformer);align_cpu_storage(trainer.text_encoder)
        trainer.moss_external_parameters=owner
    trainer._moss_external_training_prepared=True


def runtime(trainer):
    if not active(trainer):return None
    from .external_artifact import current
    vision=current(trainer)
    if vision is None:raise ValueError('MOSS mutable VE has no owned asset')
    value=dict(format='moss-external-vision-update-v1',lineage_sha256=lineage_effective(vision._moss_external_record),
        gradient_routing=trainer.config.get('gradient_routing_ve',D['gradient_routing_ve']),
        parameters='full-fp32-backbone-and-header-v1',text_encoding='live-v1',key_bias_gradient='analytic-zero-v1')
    topology=getattr(trainer.transformer,'_residual_unet_spec',None)
    if topology is not None and not trainer.train_unet and trainer.config.get('train_adapter') is not True:
        value['frozen_dit_topology']=topology
    return value


def live_receipt(trainer):
    from .external_artifact import current
    from .external_generation import receipt
    from core.rewiring.fitting import state_digest
    import hashlib,json
    vision=current(trainer)
    result=receipt(vision,target_dim=trainer.transformer.config.text_dim,path=trainer._moss_external_source)
    record=dict(vision._moss_external_record,state_sha256=state_digest(vision.state_dict_for_save()))
    return dict(result,**record,effective_sha256=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest())


def request_source(*,model_path,method,requested,output_dir,run_name,controlnet_type=None):
    if not requested or not output_dir:return None
    from types import SimpleNamespace,MethodType
    owner=SimpleNamespace(config=dict(training_method=method),model_path=model_path,
        resume_from_checkpoint=requested,output_dir=Path(output_dir),run_name=run_name,log_prefix='[MOSS preflight]')
    if method=='controlnet':
        from core.training.controlnet_trainer import ControlNetTrainer
        owner.controlnet_type=controlnet_type
        for name in ('_resolve_controlnet_resume_request','_find_latest_controlnet_checkpoint','_is_complete_controlnet_checkpoint'):
            setattr(owner,name,MethodType(getattr(ControlNetTrainer,name),owner))
    return resume_source(owner)
