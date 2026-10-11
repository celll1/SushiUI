"""Live-encoder scoped generation conditioning cache."""

from core.inference.prompt_embedding_cache import conditioning_cache_key, generation_prompt_cache
from .guidance import requires_negative
from .nag import enabled as nag_enabled
from .vendor.text.base import TextEncoding


def _template_ids(encoder, name):
    ids = getattr(encoder, name, None)
    return None if ids is None else tuple(ids.tolist())


def encode_conditioning(encoder, cfg, params, guidance, device, model_key=None, *, cache_identity=None, cache_enabled=True):
    negative = params["negative_prompt"] if requires_negative(float(params["cfg_scale"]), guidance) else None
    nag = (guidance["nag_negative_prompt"] or params["negative_prompt"]) if nag_enabled(guidance) else None
    key = conditioning_cache_key(
        "iris_3b", model_key, cache_identity, getattr(encoder, "tokenizer", None), device, cfg.dtype,
        cfg.pretrained, cfg.dim, cfg.max_length, tuple(cfg.hidden_layers),
        getattr(getattr(encoder,"decoder",None),"_iris_runtime_quantization",{}).get("selection"),
        cfg.attn_implementation, cfg.on_caption_overflow,
        _template_ids(encoder, "_prefix_ids"), _template_ids(encoder, "_suffix_ids"),
        getattr(encoder, "_pad_id", None), params["prompt"], negative, nag,
    )
    cached, hit = generation_prompt_cache.get(encoder, key, "cpu") if cache_enabled else (None, False)
    if hit:
        return tuple(None if value is None else TextEncoding(*value) for value in cached)
    try:
        encoder.to(device)
        positive = encoder.encode([params["prompt"]])
        unconditional = encoder.null(negative) if negative is not None else None
        nag_negative = encoder.null(nag) if nag is not None else None
        result = (positive, unconditional, nag_negative)
        # Cache tensors explicitly: the shared tree copier does not copy dataclasses.
        if cache_enabled:
            generation_prompt_cache.put(encoder, key, tuple(
                None if value is None else (value.embeddings, value.mask) for value in result))
        return result
    finally:
        encoder.to("cpu")
