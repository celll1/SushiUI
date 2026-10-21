"""Qwen language-layer adapter targets shared by MOSS training and inference."""
import torch
from torch import nn
from core.adapters import AdapterComponent,is_adapter_covered,count_quantized_linears
from core.models.common.convrot_int8_linear import ConvRotInt8Linear

PREFIX='text_encoder.'


def targets(model):
    covered=[]
    for path,layer in list(model.named_modules()):
        if not path.startswith('language_model.layers.') or any(path.startswith(root+'.') for root in covered):continue
        if is_adapter_covered(layer):covered.append(path)
        if isinstance(layer,(nn.Linear,ConvRotInt8Linear)) or is_adapter_covered(layer):
            parent_path,slot=path.rsplit('.',1)
            yield PREFIX+path,model.get_submodule(parent_path),slot,layer


def component(model):
    from .lora import build_branch
    def slots(owner):
        for path,parent,slot,_ in targets(owner):yield parent,slot,path
    from .vision_adapters import targets as visual_targets
    def all_slots(owner):
        yield from slots(owner)
        for path,parent,slot,_ in visual_targets(owner):yield parent,slot,path
    return AdapterComponent(name='text_encoder',kind='text_encoder',module=model,iter_targets=all_slots,build_branch=build_branch)


def install_training(adapter,layers):
    from core.training.adapters.base_adapter import LORA_COMPONENT_TEXT_ENCODER
    from .lora import flatten_to_key
    from core.models.common.quantized_frozen_training import enable_frozen_training_fused
    trainer=adapter.trainer
    from .vision_training import active as visual_active
    frozen=getattr(trainer,'_moss_lora_frozen_text',False)
    visual=visual_active(trainer) or bool(getattr(trainer,'_moss_frozen_visual_record',None))
    language=bool(trainer.train_text_encoder) or frozen and (not visual or trainer._moss_frozen_visual_record['language'])
    bind_frozen_identity(trainer)
    if language and hasattr(trainer,'relora_merge_every') and not getattr(trainer,'_moss_lora_frozen_text',False) and count_quantized_linears(trainer.text_encoder):
        raise ValueError('MOSS Qwen ReLoRA requires floating text weights')
    if language and trainer.weight_decompose and count_quantized_linears(trainer.text_encoder):
        family={'lora':'DoRA','loha':'DoHa','lokr':'DoKr'}[adapter.adapter_spec.algorithm]
        raise ValueError(f'MOSS {family} text training requires a floating Qwen encoder')
    for model in (trainer.transformer,trainer.text_encoder):enable_frozen_training_fused(model,label='MOSS TE training')
    trainer.text_encoder.requires_grad_(False).train();trainer.transformer.train()
    if trainer.gradient_checkpointing:
        trainer.transformer.enable_gradient_checkpointing()
        trainer.text_encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    from .full_text import align_cpu_storage
    if visual:
        align_cpu_storage(trainer.text_encoder);align_cpu_storage(trainer.transformer)
    count=0
    for path,parent,slot,current in (targets(trainer.text_encoder) if language else ()):
        if is_adapter_covered(current):continue
        name=flatten_to_key(path);branch=adapter.build_branch(current,name)
        setattr(parent,slot,branch)
        adapter.register_lora_layer(layers,name,branch,LORA_COMPONENT_TEXT_ENCODER)
        count+=1
    if language and not count:raise ValueError('MOSS Qwen encoder has no supported language Linear adapter targets')
    if visual:
        from .vision_adapters import install
        count+=install(adapter,layers)
    return count


@torch.no_grad()
def null_rows(trainer,count,device,dtype):
    from .conditioning import encode_prompts
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    encoder=trainer.text_encoder
    modes=[(module,module.training) for module in encoder.modules()]
    try:
        encoder.eval()
        value,mask=encode_prompts(encoder,trainer.tokenizer,[''],device=next(encoder.parameters()).device,
            max_sequence_length=trainer.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length']))
    finally:
        for module,mode in modes:module.training=mode
    return value.to(device=device,dtype=dtype).expand(count,-1,-1),mask.to(device).expand(count,-1)


def frozen_identity_members(trainer):
    import hashlib,json
    from pathlib import Path
    from .relora import file_digest
    from .model import _package_files
    members=[]
    def weights(label,entry):
        entry=Path(entry)
        files=[entry]
        if entry.name.endswith('.index.json'):
            index=json.loads(entry.read_text(encoding='utf-8-sig'))
            for relative in sorted(set(index['weight_map'].values())):
                part=Path(relative)
                if part.is_absolute() or '..' in part.parts:raise ValueError('MOSS base shard must stay in its component directory')
                files.append(entry.parent/part)
        for file in files:members.append((label,file.name,file_digest(file)))
    paths=trainer.moss_image_component_paths
    _,config,entry=_package_files(Path(trainer.model_path));weights('transformer',entry)
    members.append(('transformer','native_config',hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()))
    from .full_text import read_record
    bundled=read_record(trainer.model_path)
    if bundled is None:
        root=Path(paths['text_encoder'])
        members.append(('text_encoder','config.json',file_digest(root/'config.json')))
        index=root/'model.safetensors.index.json';weights('text_encoder',index if index.is_file() else root/'model.safetensors')
    root=Path(paths['tokenizer'])
    for name in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json',
                 'tokenizer.model','spiece.model','vocab.txt','vocab.json','merges.txt','chat_template.jinja'):
        file=root/name
        if file.is_file():members.append(('tokenizer',name,file_digest(file)))
    return members


def frozen_identity(trainer):
    import hashlib,json
    return hashlib.sha256(json.dumps(frozen_identity_members(trainer),sort_keys=True).encode()).hexdigest()


def bind_frozen_identity(trainer):
    identity=getattr(trainer,'_moss_text_base_sha256',None)
    if identity is None:
        identity=frozen_identity(trainer);trainer._moss_text_base_sha256=identity
    return identity


def ownership(trainer):
    dit=bool(trainer.train_unet);bridge=trainer.config.get('train_adapter')
    value=dict(train_unet=dit,train_adapter=dit if bridge is None else bool(bridge))
    from .vision_training import active
    if active(trainer) or getattr(trainer,'_moss_frozen_visual_record',None):
        value.update(train_text_encoder=bool(trainer.train_text_encoder),train_image_encoder=active(trainer))
    return value
