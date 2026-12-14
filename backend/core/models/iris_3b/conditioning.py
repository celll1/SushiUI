"""Live-encoder scoped generation conditioning cache."""

from core.inference.prompt_embedding_cache import conditioning_cache_key, generation_prompt_cache
from .guidance import requires_negative
from .nag import enabled as nag_enabled
from .vendor.text.base import TextEncoding


def _template_ids(encoder, name):
    ids = getattr(encoder, name, None)
    return None if ids is None else tuple(ids.tolist())


def encode_conditioning(encoder, cfg, params, guidance, device, model_key=None, *, cache_identity=None, cache_enabled=True,
                        reference_image_paths=None, reference_images=None, cancelled=None):
    def check_cancelled():
        if cancelled is not None and cancelled():
            from .runtime import IrisCancelled
            raise IrisCancelled('Iris generation conditioning cancelled')
    check_cancelled()
    if reference_image_paths is not None and reference_images is not None:
        raise ValueError("Iris conditioning requires paths or images, not both")
    if reference_image_paths is not None or reference_images is not None:
        cache_enabled = False
    from core.inference.negative_attention import routed_negative_prompt, routing_enabled
    # Routing moves the Negative Prompt out of CFG's unconditional branch.
    negative = (("" if routing_enabled(params) else params["negative_prompt"])
                if requires_negative(float(params["cfg_scale"]), guidance) else None)
    routed = routed_negative_prompt(params)
    nag = (guidance["nag_negative_prompt"] or params["negative_prompt"]) if nag_enabled(guidance) else None
    key = conditioning_cache_key(
        "iris_3b", model_key, cache_identity, getattr(encoder, "tokenizer", None), device, cfg.dtype,
        cfg.pretrained, cfg.dim, cfg.max_length, tuple(cfg.hidden_layers),
        getattr(getattr(encoder,"decoder",None),"_iris_runtime_quantization",{}).get("selection"),
        cfg.attn_implementation, cfg.on_caption_overflow,
        _template_ids(encoder, "_prefix_ids"), _template_ids(encoder, "_suffix_ids"),
        getattr(encoder, "_pad_id", None), params["prompt"], negative, nag, routed,
    )
    cached, hit = generation_prompt_cache.get(encoder, key, "cpu") if cache_enabled else (None, False)
    if hit:
        return tuple(None if value is None else TextEncoding(*value) for value in cached)
    try:
        encoder.to(device)
        if reference_images is not None:
            from .generation_references import owned_rgb
            with owned_rgb(reference_images,cancelled=cancelled) as images:
                positive = encoder.encode([params["prompt"]],[images],cancelled=cancelled)
        elif reference_image_paths is None:
            positive = encoder.encode([params["prompt"]])
        else:
            from .training_references import load_rows
            with load_rows(encoder, [params["prompt"]], [reference_image_paths],
                           cancelled=cancelled) as (captions, rows):
                positive = (encoder.encode(captions, rows, cancelled=cancelled)
                            if rows is not None else encoder.encode(captions))
        check_cancelled()
        unconditional = encoder.null(negative) if negative is not None else None
        check_cancelled()
        nag_negative = encoder.null(nag) if nag is not None else None
        check_cancelled()
        routed_negative = routed_null = None
        if routed is not None:
            routed_negative = encoder.null(routed)
            routed_null = unconditional if negative == "" else encoder.null("")
            check_cancelled()
        result = (positive, unconditional, nag_negative, routed_negative, routed_null)
        # Cache tensors explicitly: the shared tree copier does not copy dataclasses.
        if cache_enabled:
            generation_prompt_cache.put(encoder, key, tuple(
                None if value is None else (value.embeddings, value.mask) for value in result))
        return result
    finally:
        encoder.to("cpu")
