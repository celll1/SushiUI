"""Select one full VE asset independently of factor/residual multipliers."""
from pathlib import Path
from api.param_defaults import LORA_ITEM_DEFAULTS as L,CONTROLNET_ITEM_DEFAULTS as C
from .external_artifact import inspect_source,entry
from .external_generation import load_source,receipt


def select(manager,values,controls):
    from core.extensions.lora_manager import lora_manager
    from core.extensions.controlnet_manager import controlnet_manager
    owners=[]
    base=manager.moss_image_components.get('external_vision_source')
    base_record=None if base is None else inspect_source(base)
    expected=manager.moss_image_components.get('external_vision_record')
    if base is not None and (base_record is None or expected is not None and base_record!=expected):
        raise ValueError('MOSS model external vision asset changed or is unavailable')
    for config in values.get('loras') or []:
        if not config.get('strength',L['strength']):continue
        if not any(config.get(key,L[key]) for key in ('apply_to_unet','apply_to_text_encoder')):continue
        path=lora_manager._resolve_lora_path(config['path'])
        record=inspect_source(path)
        if record is not None:owners.append(('adapter',str(entry(path)),record))
    for config in controls:
        if not config.get('strength',C['strength']):continue
        path=controlnet_manager._resolve_controlnet_path(config['model_path'])
        record=inspect_source(path)
        if record is not None:owners.append(('control',str(entry(path)),record))
    if owners and any(record!=owners[0][2] for _,_,record in owners):
        raise ValueError('Conflicting MOSS external vision assets in active adapters/Control')
    selected=owners[0] if owners else (('base',str(entry(base)),base_record) if base_record is not None else None)
    if base_record is not None and selected is not None:
        if any(base_record[key]!=selected[2][key] for key in ('source_sha256','processor_sha256','target_dim')):
            raise ValueError('MOSS external vision asset lineage differs from the model')
    if values.get('vision_encoder_path'):manager.load_vision_encoder(values['vision_encoder_path'])
    vision=getattr(manager,'vision_encoder',None)
    if vision is not None:
        path=getattr(manager,'_vision_encoder_path',None)
        if not path:raise ValueError('MOSS external reference encoder has no source identity')
        manager.load_vision_encoder(path);vision=manager.vision_encoder
        if selected is not None and vision._moss_external_record!=selected[2]:
            raise ValueError('Resident MOSS external vision differs from the artifact asset')
        origin='resident'
    elif selected is not None:
        path=selected[1];vision=load_source(path,target_dim=manager.moss_image_components['transformer'].config.text_dim)
        if vision._moss_external_record!=selected[2]:raise ValueError('MOSS external vision asset changed during selection')
        origin='artifact'
    else:return None,None,None
    result=receipt(vision,target_dim=manager.moss_image_components['transformer'].config.text_dim,path=path)
    selection=dict(origin=origin,owners=[dict(kind=kind,name=Path(source).name,state_sha256=record['state_sha256'])
        for kind,source,record in owners or ([selected] if selected is not None else [])],asset_scope='whole-generation-v1')
    return vision,result,selection
