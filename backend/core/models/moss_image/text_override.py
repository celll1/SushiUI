"""Local Qwen replacement with retained tokenizer and transactional restoration."""
from pathlib import Path
import json
import torch


def validate_config(manager,config):
    components=manager.moss_image_components
    original=(manager._original_te[0]['text_encoder'] if getattr(manager,'_override_te_path',None)
        and manager._original_te and manager._original_te[0].get('mode')=='moss' else components['text_encoder'])
    loaded=original.config
    if (config.text_config.hidden_size!=components['transformer'].config.text_dim
            or config.text_config.vocab_size!=loaded.text_config.vocab_size):
        raise ValueError('MOSS Qwen override hidden width or vocabulary differs')
    from .reference_processor import _vision
    if _vision(config)!=_vision(loaded):
        raise ValueError('MOSS Qwen override visual geometry differs from the loaded processor')
    for key in ('image_token_id','video_token_id','vision_start_token_id','vision_end_token_id'):
        if getattr(config,key,None)!=getattr(loaded,key,None):
            raise ValueError('MOSS Qwen override special-token IDs differ')


def validate_request(manager,path):
    components=getattr(manager,'moss_image_components',None)
    if not isinstance(components,dict) or components.get('text_encoder') is None:
        raise ValueError('Load a MOSS model before selecting a Qwen override')
    candidate=Path(path)
    if not candidate.is_dir() and (not candidate.is_file() or not (candidate.suffix=='.safetensors' or candidate.name.endswith('.safetensors.index.json'))):
        raise ValueError('MOSS Qwen override requires local safetensors/index or an encoder directory')
    from api.generation_overrides import _te_config_dir
    folder=_te_config_dir(str(candidate.parent if candidate.is_file() else candidate))
    if folder is None:raise ValueError('MOSS Qwen override requires adjacent config.json')
    from .text import text_config
    config=text_config(json.loads((Path(folder)/'config.json').read_text(encoding='utf-8-sig')))
    validate_config(manager,config)
    from .full_text import tokenizer_digest
    if any((Path(folder)/name).is_file() for name in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','tokenizer.model','spiece.model','vocab.txt','vocab.json','merges.txt','chat_template.jinja')):
        source=components['component_paths']['tokenizer']
        if tokenizer_digest(folder)!=tokenizer_digest(source):
            raise ValueError('MOSS Qwen override tokenizer differs; the loaded tokenizer is retained')
    return candidate,Path(folder)


def apply(manager,path):
    if not path:
        manager._restore_override_te();return
    try:
        candidate,folder=validate_request(manager,path)
        selected=str(candidate.resolve())
        if getattr(manager,'_override_te_path',None)==selected:return
        components=manager.moss_image_components
        original=(manager._original_te[0]['text_encoder'] if getattr(manager,'_override_te_path',None) else components['text_encoder'])
        from .text import load_text_encoder
        with torch.random.fork_rng(devices=[]):
            replacement=load_text_encoder(folder,dtype=next(original.parameters()).dtype,
                weight_path=candidate if candidate.is_file() else None).requires_grad_(False).eval()
        validate_config(manager,replacement.config)
        from .full_text import align_cpu_storage
        align_cpu_storage(replacement)
        if getattr(manager,'_override_te_path',None) is None:
            manager._original_te=[dict(mode='moss',components=components,text_encoder=components['text_encoder'])]
        components['text_encoder']=replacement
        manager._override_te_path=selected
    except Exception:
        manager._restore_override_te()
        raise


def receipt(manager,params):
    components=manager.moss_image_components;encoder=components['text_encoder']
    active=getattr(manager,'_override_te_path',None)
    return dict(requested_path=params.get('text_encoder_path') or params.get('text_encoder_override_path'),
        applied=active is not None,active_path=active or components.get('component_paths',{}).get('text_encoder'),
        model_type=encoder.config.model_type,hidden_size=encoder.config.text_config.hidden_size,
        vocab_size=encoder.config.text_config.vocab_size,precision=str(next(encoder.parameters()).dtype),tokenizer_replaced=False)
