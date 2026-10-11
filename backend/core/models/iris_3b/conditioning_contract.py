"""Semantic identity of native Iris prompt conditioning, independent of residency."""
import hashlib
import json
import re
from core.rewiring.spec import canonical_json

METADATA_KEY = "sushi.iris.text_conditioning"
_RECIPE = "qwen3_vl_caption_suffix_mask_v1"
_KEYS = {"schema_version", "recipe", "dim", "max_length", "hidden_layers", "prefix_ids",
         "suffix_ids", "pad_id", "caption_budget", "overflow", "tokenizer_sha256", "split_special_tokens"}


def validate_contract(value):
    if not isinstance(value, dict) or set(value) != _KEYS:
        raise ValueError("Iris text conditioning declaration keys disagree")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1 or value["recipe"] != _RECIPE:
        raise ValueError("Unsupported Iris text conditioning recipe")
    for key in ("dim", "max_length", "caption_budget"):
        if type(value[key]) is not int or value[key] < 1:
            raise ValueError(f"Invalid Iris text conditioning {key}")
    if type(value["pad_id"]) is not int or value["pad_id"] < 0:
        raise ValueError("Invalid Iris text conditioning pad_id")
    for key in ("hidden_layers", "prefix_ids", "suffix_ids"):
        ids=value[key]
        if not isinstance(ids,list) or len(ids)>4096 or any(type(i) is not int or i<0 for i in ids):
            raise ValueError(f"Invalid Iris text conditioning {key}")
    layers=value["hidden_layers"]
    if layers and (layers[0]<1 or layers!=sorted(set(layers))):
        raise ValueError("Invalid Iris text conditioning hidden layers")
    if not value["prefix_ids"] or not value["suffix_ids"] or value["caption_budget"]!=value["max_length"]-len(value["suffix_ids"]):
        raise ValueError("Invalid Iris text conditioning caption/template budget")
    if type(value["split_special_tokens"]) is not bool:
        raise ValueError("Invalid Iris text conditioning special-token policy")
    if value["overflow"] not in ("error","truncate") or not isinstance(value["tokenizer_sha256"],str) or re.fullmatch(r"[0-9a-f]{64}",value["tokenizer_sha256"]) is None:
        raise ValueError("Invalid Iris text conditioning overflow/tokenizer identity")
    raw=canonical_json(value)
    if len(raw.encode("utf-8"))>65536:
        raise ValueError("Oversized Iris text conditioning declaration")
    return json.loads(raw)


def _object(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError("Duplicate Iris text conditioning declaration key")
        result[key]=value
    return result


def read_contract(metadata):
    raw=metadata.get(METADATA_KEY)
    if raw is None:return None
    if not isinstance(raw,str) or len(raw.encode("utf-8"))>65536:
        raise ValueError("Missing or oversized Iris text conditioning declaration")
    try:
        return validate_contract(json.loads(raw,object_pairs_hook=_object))
    except (TypeError,ValueError,RecursionError) as exc:
        raise ValueError("Invalid Iris text conditioning declaration") from exc


def conditioning_contract(encoder):
    if encoder is None or not hasattr(encoder,"tokenizer"):
        raise ValueError("Iris text conditioning requires its native encoder")
    backend=getattr(encoder.tokenizer,"backend_tokenizer",None)
    if backend is None:
        raise ValueError("Iris text conditioning requires a serializable native tokenizer")
    tokenizer=json.loads(backend.to_str())
    # Captions are tokenized without backend padding/truncation; Iris assembles the batch.
    tokenizer.pop("padding",None);tokenizer.pop("truncation",None)
    value=dict(schema_version=1,recipe=_RECIPE,dim=encoder.dim,max_length=encoder.max_length,
               hidden_layers=list(encoder.hidden_layers),prefix_ids=encoder._prefix_ids.tolist(),
               suffix_ids=encoder._suffix_ids.tolist(),pad_id=encoder._pad_id,
               caption_budget=encoder.caption_budget,
               split_special_tokens=getattr(encoder.tokenizer,"split_special_tokens",False),
               overflow="error" if encoder.cfg.on_caption_overflow=="error" else "truncate",
               tokenizer_sha256=hashlib.sha256(canonical_json(tokenizer).encode("utf-8")).hexdigest())
    return validate_contract(value)


def validate_conditioning(network,encoder,*,required=False):
    expected=getattr(network,"_iris_text_conditioning_contract",None)
    if expected is None:
        if required:raise ValueError("Iris Control TE resume requires its text conditioning declaration")
        return
    if canonical_json(expected)!=canonical_json(conditioning_contract(encoder)):
        raise ValueError("Iris Control text conditioning/tokenizer disagrees with loaded encoder")


def validate_model_conditioning(model,contract):
    if contract is None:return
    cfg=model.cfg
    if (contract['dim']!=cfg.text_dim or contract['max_length']!=cfg.text_len
            or cfg.text_adapter=='lap_blocks2' and len(contract['hidden_layers'])!=cfg.text_lap_num_layers):
        raise ValueError('Iris text conditioning and base model text configuration disagree')
