"""Self-contained Control artifacts with optional global Qwen language adapters."""
import json
from pathlib import Path
import torch

KEY='moss_control_text'
FORMAT='language-adapters-v1'
PREFIX='lora_unet_text_encoder__'
NETWORK_FIELDS=(('lora_rank','linear'),('lora_alpha','linear_alpha'),('lora_dtype','lora_dtype'),
    ('adapter_algorithm','adapter_algorithm'),('weight_decompose','weight_decompose'),('adapter_config','adapter_config'))


def from_network(network,config):
    from api.param_defaults import TRAINING_DEFAULTS as D
    return dict(config,**{param:D[param] if network.get(key) is None else network[key] for param,key in NETWORK_FIELDS})


def split(tensors,metadata):
    text={key:value for key,value in tensors.items() if key.startswith(PREFIX)}
    enabled=metadata.get(KEY)
    if enabled is None:
        if text:raise ValueError('MOSS Control has undeclared text adapters')
        return dict(tensors),{}
    if enabled!=FORMAT or not text:raise ValueError('Invalid MOSS Control text adapter declaration')
    if any(not value.is_floating_point() or not torch.isfinite(value).all() for value in text.values()):
        raise ValueError('MOSS Control text tensors must be finite floating values')
    from .topology_adapter import text_only
    if not text_only(metadata,text):raise ValueError('MOSS Control requires TE-only adapter targets')
    return {key:value for key,value in tensors.items() if key not in text},text


def install(adapter):
    owner=adapter.trainer
    adapter.text_adapter=None;adapter.text_layers={}
    if not owner.train_text_encoder:return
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


def export(adapter,step,epoch):
    if adapter.text_adapter is None:return {},{}
    from core.training.adapters.base_adapter import base_latent_metadata
    text=adapter.text_adapter
    metadata={**text.adapter_spec.metadata(),**base_latent_metadata(adapter.trainer),
        **text.checkpoint_metadata(adapter.text_layers,step,epoch),KEY:FORMAT}
    return metadata,text.export_state_dict(adapter.text_layers)


def restore(adapter,tensors,metadata,*,resuming=True):
    _,text=split(tensors,metadata)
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
    if metadata.get('moss_text_scope')!=json.dumps(ownership(owner),sort_keys=True):
        raise ValueError('MOSS Control text continuation requires the same component scope')
    for key,value in target.adapter_spec.metadata().items():
        if metadata.get(key)!=value:raise ValueError('MOSS Control text adapter specification differs from this run')
    expected=target.export_state_dict(adapter.text_layers)
    if set(text)!=set(expected):raise ValueError('MOSS Control text adapter target scope differs from this run')
    for key,value in text.items():
        other=expected[key]
        if value.shape!=other.shape or not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError('Invalid MOSS Control text tensor: '+key)
        if key.endswith('.alpha') and not torch.equal(value.float(),other.float()):
            raise ValueError('MOSS Control text alpha differs from this run')
    prepared=[]
    for name,layer in adapter.text_layers.items():
        values={key:text[name+'.'+key].to(value) for key,value in layer.branch_tensors().items()}
        if any(not torch.isfinite(value).all() for value in values.values()):raise ValueError('MOSS Control text tensor overflow')
        prepared.append((layer,values,{key:value.detach().clone() for key,value in layer.branch_tensors().items()}))
    try:
        for layer,values,_ in prepared:layer.load_tensors(values)
    except BaseException:
        with torch.no_grad():
            for layer,_,previous in prepared:
                constants=layer.spec_constants()
                for key,value in layer.branch_tensors().items():
                    if key in constants:layer.load_spec_constant(key,previous[key])
                    else:value.copy_(previous[key])
        raise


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
            with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
        except (OSError,SafetensorError) as exc:raise ValueError('Invalid MOSS Control artifact header') from exc
        if KEY not in metadata or path in selected or not record.get('strength',D['strength']):continue
        if metadata[KEY]!=FORMAT:raise ValueError('Unsupported MOSS Control text adapter format')
        result.append(dict(path=str(path),apply_to_unet=False,apply_to_text_encoder=True))
        selected.add(path);automatic.append(dict(file=path.name,scope='global',strength=1.))
    return result,automatic
