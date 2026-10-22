"""Atomic generation-only Qwen3-VL encoder selection."""

import json
from pathlib import Path


def inspect_encoder(path, cfg):
    selected = Path(path)
    if not (selected / "config.json").is_file() and (selected / "text_encoder" / "config.json").is_file():
        selected /= "text_encoder"
    try:
        data = json.loads((selected / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Iris text encoder requires a local Qwen3-VL config.json") from exc
    text = data.get("text_config") if isinstance(data, dict) else None
    if not isinstance(data, dict) or data.get("model_type") != "qwen3_vl" or not isinstance(text, dict):
        raise ValueError("Iris text encoder must be Qwen3-VL with text_config")
    if data.get("quantization_config") or text.get("quantization_config"):
        raise ValueError("Iris text encoder override currently requires dense weights")
    width, depth = text.get("hidden_size"), text.get("num_hidden_layers")
    if type(width) is not int or width != cfg.dim:
        raise ValueError(f"Iris text encoder hidden width must be {cfg.dim}, got {width}")
    if type(depth) is not int or depth < 1 or any(index < 1 or index > depth for index in cfg.hidden_layers):
        raise ValueError(f"Iris text encoder depth {depth} lacks configured layers {cfg.hidden_layers}")
    return str(selected.resolve())


def select_encoder(owner, path):
    components = owner.iris_3b_components
    original = next((item for item in owner._original_te if item.get("mode") == "iris_3b"), None)
    if not path:
        if original is not None:
            components["text_encoder"] = original["encoder"]
            components["tokenizer"] = original["tokenizer"]
            components["config"].text_encoder = original["config"]
        owner._original_te = []
        owner._override_te_path = None
        return
    cfg = original["config"] if original is not None else components["config"].text_encoder
    selected = inspect_encoder(path, cfg)
    if selected == owner._override_te_path:
        return
    from .training_references import reference_capable
    if reference_capable(components["text_encoder"]):
        from dataclasses import replace
        from .reference_encoder import IrisReferenceTextEncoder
        from .reference_loading import preflight_source
        from .reference_artifacts import reference_artifact, restore_components
        from .text_artifacts import decoder_artifact
        source = components["text_encoder"]
        local, budget = preflight_source(replace(cfg, pretrained=selected), source.max_reference_tokens)
        replacement = IrisReferenceTextEncoder(local, max_reference_tokens=budget, device="cpu")
        restore_components(replacement, reference_artifact(source), decoder_artifact(replacement.decoder))
        if getattr(source,'_iris_native_reference_source',False):replacement._iris_native_reference_source=True
    else:
        from .loader import load_text_encoder
        replacement = load_text_encoder(components["config"], selected, selected)
    if original is None:
        owner._original_te.append({"mode": "iris_3b", "encoder": components["text_encoder"],
            "tokenizer": components["tokenizer"], "config": components["config"].text_encoder})
    components["text_encoder"] = replacement
    components["tokenizer"] = replacement.tokenizer
    components["config"].text_encoder = replacement.cfg
    owner._override_te_path = selected
