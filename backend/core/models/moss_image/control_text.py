"""Self-contained Control artifacts with global conditioning adapters."""
import json
from pathlib import Path
import torch

KEY='moss_control_text'
FORMAT='language-adapters-v1'
VISION_FORMAT='qwen-adapters-v2'
BRIDGE_FORMAT='conditioning-adapters-v3'
BRIDGE_PREFIX='lora_unet_text_embedder__'
UPDATE='moss_control_text_update'
PAYLOAD='moss_control_text_payload_sha256'
CONDITIONER='moss_control_text_condition_sha256'
PREFIX='lora_unet_text_encoder__'
NETWORK_FIELDS=(('lora_rank','linear'),('lora_alpha','linear_alpha'),('lora_dtype','lora_dtype'),
    ('adapter_algorithm','adapter_algorithm'),('weight_decompose','weight_decompose'),('adapter_config','adapter_config'))


def from_network(network,config):
    from api.param_defaults import TRAINING_DEFAULTS as D
    return dict(config,**{param:D[param] if network.get(key) is None else network[key] for param,key in NETWORK_FIELDS})


def split(tensors,metadata):
    text={key:value for key,value in tensors.items() if key.startswith((PREFIX,BRIDGE_PREFIX))}
    enabled=metadata.get(KEY)
    if enabled is None:
        if text:raise ValueError('MOSS Control has undeclared text adapters')
        return dict(tensors),{}
    if enabled not in (FORMAT,VISION_FORMAT,BRIDGE_FORMAT) or not text:raise ValueError('Invalid MOSS Control text adapter declaration')
    if any(not value.is_floating_point() or not torch.isfinite(value).all() for value in text.values()):
        raise ValueError('MOSS Control text tensors must be finite floating values')
    from .vision_adapters import read as read_visual
    visual=read_visual(metadata,text)
    if enabled!=BRIDGE_FORMAT and (visual is not None)!=(enabled==VISION_FORMAT):raise ValueError('MOSS Control visual layout declaration differs')
    from .topology_adapter import text_only
    if enabled==BRIDGE_FORMAT:
        from .lora import declared_paths
        paths=declared_paths(text)
        if (not any(path.startswith('text_embedder.') for path in paths)
                or any(not path.startswith(('text_embedder.','text_encoder.')) for path in paths)
                or metadata.get('moss_dit_lora')!='true'
                or any(key.startswith('lora_unet_') and key not in text for key in tensors)):
            raise ValueError('MOSS Control conditioning adapters require caption/Qwen targets only')
    elif not text_only(metadata,text):raise ValueError('MOSS Control requires TE-only adapter targets')
    from .control_conditioning import read as read_ownership
    read_ownership(metadata,text)
    return {key:value for key,value in tensors.items() if key not in text},text


def install(adapter,source=None):
    from .control_conditioning import installation
    with installation(adapter,source):_install(adapter)


def _install(adapter):
    owner=adapter.trainer
    adapter.text_adapter=None;adapter.text_layers={}
    adapter.frozen_text=None;adapter.frozen_session=None
    from .vision_training import active as visual_active
    bridge=owner.config.get('train_adapter') is True
    if not bridge and not owner.train_text_encoder and not visual_active(owner):return
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    from core.training.base_trainer import get_torch_dtype
    from api.param_defaults import TRAINING_DEFAULTS as D
    owner.adapter_algorithm=owner.config.get('adapter_algorithm',D['adapter_algorithm'])
    owner.adapter_config=owner.config.get('adapter_config',D['adapter_config'])
    owner.weight_decompose=owner.config.get('weight_decompose',D['weight_decompose'])
    def value(key):return D[key] if owner.config.get(key) is None else owner.config[key]
    owner.lora_dtype=get_torch_dtype(value('lora_dtype'))
    adapter.text_adapter=MossImageLoRAAdapter(owner,value('lora_rank'),value('lora_alpha'),owner.lora_dtype)
    adapter.text_adapter.apply_lora_to_text_encoders(adapter.text_layers)
    if bridge:
        from .lora import iter_targets,flatten_to_key
        from core.training.adapters.base_adapter import LORA_COMPONENT_ADAPTER
        from .relora import parent_source_digest
        if (getattr(owner.transformer,'_residual_unet_spec',None) or {}).get('parent_grid'):
            owner._moss_parent_lora_base_digest=parent_source_digest(owner.transformer)
        for path,parent,slot,current in iter_targets(owner.transformer):
            if not path.startswith('text_embedder.'):continue
            name=flatten_to_key(path);branch=adapter.text_adapter.build_branch(current,name)
            setattr(parent,slot,branch)
            adapter.text_adapter.register_lora_layer(adapter.text_layers,name,branch,LORA_COMPONENT_ADAPTER)
        from .text_adapters import bind_frozen_identity
        bind_frozen_identity(owner)


def export(adapter,step,epoch):
    if adapter.frozen_text is not None:
        from core.training.adapters.base_adapter import base_latent_metadata
        from .text_adapters import bind_frozen_identity,ownership
        metadata,tensors=adapter.frozen_text
        return dict(metadata,**base_latent_metadata(adapter.trainer),**{
            'moss_text_base_sha256':bind_frozen_identity(adapter.trainer),
            'moss_text_scope':json.dumps(ownership(adapter.trainer),sort_keys=True),UPDATE:'frozen',
            PAYLOAD:payload_digest(tensors,metadata),CONDITIONER:adapter.trainer._text_conditioner_cache_signature}),tensors
    if adapter.text_adapter is None:return {},{}
    from core.training.adapters.base_adapter import base_latent_metadata
    text=adapter.text_adapter
    bridge=any(name.startswith(BRIDGE_PREFIX) for name in adapter.text_layers)
    metadata={**text.adapter_spec.metadata(),**base_latent_metadata(adapter.trainer),
        **text.checkpoint_metadata(adapter.text_layers,step,epoch),KEY:BRIDGE_FORMAT if bridge else VISION_FORMAT if getattr(adapter.trainer,'_moss_visual_record',None) else FORMAT,UPDATE:'trainable'}
    if bridge:
        from .text_adapters import bind_frozen_identity,ownership
        metadata.update(moss_lora_layout='paths-v2',moss_text_base_sha256=bind_frozen_identity(adapter.trainer),
            moss_text_scope=json.dumps(ownership(adapter.trainer),sort_keys=True))
    tensors=text.export_state_dict(adapter.text_layers)
    from .control_conditioning import metadata as ownership_metadata,payload
    tensors=payload(adapter,tensors)
    return ownership_metadata(adapter,metadata,tensors),tensors


def restore(adapter,tensors,metadata,*,resuming=True,path=None):
    _,text=split(tensors,metadata)
    update=metadata.get(UPDATE,'trainable')
    if update not in ('trainable','frozen','mixed'):raise ValueError('Invalid MOSS Control text update mode')
    from .vision_training import active as visual_active
    trainable=bool(adapter.trainer.config.get('train_adapter') is True or adapter.trainer.train_text_encoder or visual_active(adapter.trainer))
    if resuming and text and (update in ('trainable','mixed'))!=trainable:
        raise ValueError('MOSS Control continuation requires the same text adapter ownership')
    if text and not trainable:
        return inherit_frozen(adapter,path,text,metadata,resuming=resuming)
    if not text and adapter.frozen_text is not None:
        raise ValueError('MOSS Control continuation requires the same text adapter ownership')
    if bool(text)!=(adapter.text_adapter is not None):
        raise ValueError('MOSS Control continuation requires the same text adapter ownership')
    if not text:return
    owner=adapter.trainer;target=adapter.text_adapter
    if resuming:
        from core.training.adapters.base_adapter import base_latent_metadata
        if any(metadata.get(key)!=value for key,value in base_latent_metadata(owner).items()):
            raise ValueError('MOSS Control text continuation requires the same base latent identity')
    from .text_adapters import bind_frozen_identity,ownership
    if resuming and metadata.get('moss_text_base_sha256')!=bind_frozen_identity(owner):
        raise ValueError('MOSS Control text continuation requires the same frozen base and tokenizer')
    if resuming and metadata.get('moss_text_scope')!=json.dumps(ownership(owner),sort_keys=True):
        raise ValueError('MOSS Control text continuation requires the same component scope')
    for key,value in target.adapter_spec.metadata().items():
        if metadata.get(key)!=value:raise ValueError('MOSS Control text adapter specification differs from this run')
    expected=target.export_state_dict(adapter.text_layers)
    from .control_conditioning import component,bind
    states=getattr(adapter,'conditioning_components',None)
    if states is None or resuming:
        valid=set(text)==set(expected)
    else:
        supplied={component(key) for key in text}
        valid=set(text)=={key for key in expected if component(key) in supplied}
    if not valid:raise ValueError('MOSS Control text adapter target scope differs from this run')
    for key,value in text.items():
        other=expected[key]
        if value.shape!=other.shape or not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError('Invalid MOSS Control text tensor: '+key)
        if key.endswith('.alpha') and not torch.equal(value.float(),other.float()):
            raise ValueError('MOSS Control text alpha differs from this run')
    from .control_conditioning import frozen_precision
    with frozen_precision(adapter,text):
        prepared=[]
        for name,layer in adapter.text_layers.items():
            if not any(key.startswith(name+'.') for key in text):continue
            values={key:text[name+'.'+key].to(value) for key,value in layer.branch_tensors().items()}
            if any(not torch.isfinite(value).all() for value in values.values()):raise ValueError('MOSS Control text tensor overflow')
            prepared.append((layer,values,{key:value.detach().clone() for key,value in layer.branch_tensors().items()}))
        try:
            for layer,values,_ in prepared:layer.load_tensors(values)
            if states is not None:bind(adapter,text)
        except BaseException:
            with torch.no_grad():
                for layer,_,previous in prepared:
                    constants=layer.spec_constants()
                    for key,value in layer.branch_tensors().items():
                        if key in constants:layer.load_spec_constant(key,previous[key])
                        else:value.copy_(previous[key])
            raise


def payload_digest(tensors,metadata):
    import hashlib
    digest=hashlib.sha256()
    spec={key:value for key,value in metadata.items() if key.startswith('sushi.adapter.') or key in ('lora_rank','lora_alpha','moss_lora_layout','moss_visual_adapter')}
    digest.update(json.dumps(spec,sort_keys=True).encode())
    for key,value in sorted(tensors.items()):
        value=value.detach().cpu().contiguous()
        digest.update(json.dumps([key,str(value.dtype),list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def inherit_frozen(adapter,path,text,metadata,*,resuming):
    import hashlib
    from .text_adapters import bind_frozen_identity,component,ownership
    from .lora import make_session
    from core.training.adapters.base_adapter import base_latent_metadata
    from core.adapters.base_identity import BaseLatentIdentity
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    owner=adapter.trainer
    from .vision_adapters import read as read_visual
    visual_record=read_visual(metadata,text)
    owner._moss_frozen_visual_record=visual_record
    base=base_latent_metadata(owner);identity=bind_frozen_identity(owner)
    payload=payload_digest(text,metadata)
    if metadata.get(PAYLOAD,payload)!=payload or metadata.get(UPDATE)=='frozen' and PAYLOAD not in metadata:
        raise ValueError('MOSS frozen text payload digest mismatch')
    if resuming:
        if any(metadata.get(key)!=value for key,value in base.items()):raise ValueError('MOSS Control text continuation requires the same base latent identity')
        if metadata.get('moss_text_base_sha256')!=identity:raise ValueError('MOSS frozen text continuation requires the same frozen base and tokenizer')
    expected_scope=ownership(owner);saved_scope=json.loads(metadata.get('moss_text_scope','{}'))
    if not resuming and visual_record is not None:
        for key in ('train_image_encoder','train_text_encoder'):saved_scope[key]=expected_scope[key]
    bridge=metadata.get(KEY)==BRIDGE_FORMAT
    if not resuming and bridge:saved_scope['train_adapter']=expected_scope['train_adapter']
    if saved_scope!=expected_scope:raise ValueError('MOSS frozen text component scope mismatch')
    sequence=owner.config.get('moss_image_max_sequence_length',MOSS_IMAGE_OPTIONS['max_sequence_length'])
    signature=hashlib.sha256(json.dumps([payload,identity,sequence,str(owner.weight_dtype)],sort_keys=True).encode()).hexdigest()
    if resuming and metadata.get(CONDITIONER)!=signature:raise ValueError('MOSS frozen conditioner settings changed during continuation')
    if adapter.frozen_text is not None:
        if signature!=owner._text_conditioner_cache_signature:raise ValueError('MOSS frozen text conditioner changed within the run')
        return
    if path is None:raise ValueError('MOSS frozen text requires its self-contained artifact')
    session=make_session(lambda value:value,lambda message,code:print(message),base_latent=BaseLatentIdentity.from_metadata(base))
    try:
        files=session.parse([dict(path=str(path),apply_to_unet=bridge)])
        saved={key:value.detach().cpu().clone() for key,value in text.items()}
        from .control_global import strip_text_metadata
        for file in files:
            file.tensors=saved;file.metadata=strip_text_metadata(file.metadata)
        text_component=component(owner.text_encoder)
        if bridge:
            from .topology_adapter import load_session
            from .lora import component as dit_component
            load_session(session,[dict(path=str(path),apply_to_unet=True)],owner.transformer,
                dit_component(owner.transformer),[text_component])
        else:session.load(files,[text_component])
        if bridge:owner.transformer.text_embedder.requires_grad_(False)
        if visual_record is not None and not bridge:
            from .vision_adapters import install_generation
            from .lora import component as dit_component
            cleanup=install_generation(session,files,[dit_component(owner.transformer),text_component])
            session.own_cleanup(text_component,cleanup)
        owner.text_encoder.requires_grad_(False).eval()
    except BaseException:
        session.release();raise
    keep=('model_type','moss_lora_layout','moss_dit_lora','lora_rank','lora_alpha','moss_text_scope',KEY,'moss_visual_adapter')
    saved_metadata={key:value for key,value in metadata.items() if key in keep or key.startswith('sushi.adapter.')}
    if bridge:
        from .residual_unet import model_topology_metadata
        from .native_io_adapters import metadata as native_metadata
        saved_metadata.update(model_topology_metadata(owner.transformer))
        saved_metadata.update(native_metadata(owner.transformer,dit=True))
        if 'moss_parent_lora_base_sha256' in metadata:saved_metadata['moss_parent_lora_base_sha256']=metadata['moss_parent_lora_base_sha256']
    adapter.frozen_text=(saved_metadata,saved);adapter.frozen_session=session
    owner._text_conditioner_cache_signature=signature
    owner._moss_frozen_text_recipe=dict(format='control-qwen-frozen-v1',signature=signature,payload_sha256=payload,
        training_dtype=str(owner.training_dtype),mixed_precision=owner.mixed_precision)


def generation_configs(records,explicit,resolve_lora):
    from safetensors import safe_open,SafetensorError
    from core.extensions.controlnet_manager import controlnet_manager
    from api.param_defaults import CONTROLNET_ITEM_DEFAULTS as D
    result=list(explicit or []);automatic=[]
    if not records:return result,automatic
    selected={Path(resolve_lora(item['path'])).resolve() for item in result}
    for record in records or []:
        path=Path(controlnet_manager._resolve_controlnet_path(record['model_path'])).resolve()
        try:
            with safe_open(str(path),framework='pt',device='cpu') as handle:
                metadata=handle.metadata() or {};details={}
                if metadata.get(KEY)==BRIDGE_FORMAT:
                    keys=[key for key in handle.keys() if key.startswith((PREFIX,BRIDGE_PREFIX))]
                    visual=PREFIX+'visual__'
                    components=[]
                    if any(key.startswith(BRIDGE_PREFIX) for key in keys):components.append('caption')
                    if any(key.startswith(PREFIX) and not key.startswith(visual) for key in keys):components.append('qwen_language')
                    if any(key.startswith(visual) for key in keys):components.append('qwen_visual')
                    details=dict(format=BRIDGE_FORMAT,components=components,
                        stored_factor_dtypes=sorted({handle.get_slice(key).get_dtype() for key in keys if not key.endswith('.alpha')}))
        except (OSError,SafetensorError) as exc:raise ValueError('Invalid MOSS Control artifact header') from exc
        from .control_conditioning import read as read_updates
        updates=read_updates(metadata)
        if updates is not None:details['component_updates']=updates['components']
        if KEY not in metadata or path in selected or not record.get('strength',D['strength']):continue
        if metadata[KEY] not in (FORMAT,VISION_FORMAT,BRIDGE_FORMAT):raise ValueError('Unsupported MOSS Control text adapter format')
        result.append(dict(path=str(path),apply_to_unet=metadata[KEY]==BRIDGE_FORMAT,apply_to_text_encoder=True))
        selected.add(path);automatic.append(dict(file=path.name,scope='global',strength=1.,**details))
    return result,automatic
