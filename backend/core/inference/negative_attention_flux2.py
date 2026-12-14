"""FLUX.2 hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

A routed positive forward packs ``[positive ; negative ; empty]`` into the text
stream with one shared image stream. FLUX.2 embeds text token-wise, modulates it
per batch, never masks it, and its text RoPE ids ``(0, 0, 0, l)`` restart per text
while image ids do not depend on the text, so each text keeps its own forward's
positions. In every dual- and single-stream attention, image queries (Image-Edit
reference tokens included) go through ``packed_routed_attention``; each text's
queries attend ``[own text ; image]``. Signed NegPip weights scale each text's V.
"""
from contextlib import contextmanager

import torch

from core.inference.negative_attention import NegativeAttention, packed_routed_attention


def conflicts(params, transformer):
    """Request features routing cannot compose with exactly."""
    from api.param_defaults import GENERATION_DEFAULTS
    nag = (bool(params.get("nag_enable", GENERATION_DEFAULTS["nag_enable"]))
           and float(params.get("nag_scale", GENERATION_DEFAULTS["nag_scale"])) > 1.0)
    styles = [params.get("style_transfer"), *(params.get("style_transfers") or [])]
    style = any(isinstance(entry, dict) and entry.get("image") for entry in styles)
    residual = getattr(transformer, "_residual_unet_spec", None) is not None
    return [name for name, active in (("NAG", nag), ("style transfer", style),
                                      ("residual U-Net topology", residual)) if active]


def validate(transformer, params):
    refused = conflicts(params, transformer)
    if refused:
        raise ValueError("FLUX.2 negative attention routing cannot be combined with " + ", ".join(refused))


def _kernel(base):
    """The base processor's own kernel, BSHD in and out."""
    backend = getattr(base, "_conduit_backend", None)
    if backend is not None:
        from core.inference.conduit_flux2 import dispatch_attention_conduit
        mode = base._conduit_mode
        return lambda q, k, v, prefix: dispatch_attention_conduit(q, k, v, None, backend, mode, sparse_prefix=prefix)
    from diffusers.models.transformers.transformer_flux2 import dispatch_attention_fn
    return lambda q, k, v, prefix: dispatch_attention_fn(
        q, k, v, attn_mask=None, backend=base._attention_backend, parallel_config=base._parallel_config)


class _Frame:
    """One armed forward: packed text lengths, per-text signed weights, routing (None: one text)."""

    def __init__(self, lengths, weights, routing):
        self.lengths, self.weights, self.routing = lengths, weights, routing
        self.text_length = sum(lengths)

    def check(self, hidden_states, encoder_hidden_states, attention_mask):
        # The routed kernels have no backward; the single-file loader leaves the module in train mode.
        if torch.is_grad_enabled():
            raise ValueError("FLUX.2 negative attention routing is inference-only")
        if attention_mask is not None:
            raise ValueError("FLUX.2 negative attention routing does not support attention masks")
        if encoder_hidden_states is not None and (encoder_hidden_states.shape[1] != self.text_length
                                                  or encoder_hidden_states.shape[0] != hidden_states.shape[0]):
            raise ValueError("FLUX.2 negative attention routing text stream does not match its packed layout")

    def scale_text(self, value):
        """``value`` [B, T, H, D] packed text V."""
        if all(weights is None for weights in self.weights):
            return value
        scale = torch.cat([value.new_ones(length) if weights is None else weights.to(value)
                           for length, weights in zip(self.lengths, self.weights)])
        return value * scale[None, :, None, None]

    def attend(self, query, key, value, kernel):
        """BSHD ``[texts ; image]`` -> BSHD."""
        if self.routing is None:
            return kernel(query, key, value, self.text_length)
        bounds = [0]
        for length in self.lengths:
            bounds.append(bounds[-1] + length)

        def bhsd(tensor):
            return tensor.transpose(1, 2)

        out = packed_routed_attention(
            bhsd(query), bhsd(key), bhsd(value), (bounds[-1], query.shape[1]), list(zip(bounds, bounds[1:])),
            self.routing, lambda q, k, v: bhsd(kernel(bhsd(q), bhsd(k), bhsd(v), None)))
        return bhsd(out)


class RoutedFlux2AttnProcessor:
    """Dual-stream processor; runs ``base`` unchanged unless a frame is armed."""

    _attention_backend = None
    _parallel_config = None

    def __init__(self, base, owner):
        self.base, self.owner, self.kernel = base, owner, _kernel(base)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        frame = self.owner.frame
        if frame is None or encoder_hidden_states is None:
            return self.base(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)
        from diffusers.models.embeddings import apply_rotary_emb
        from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections
        frame.check(hidden_states, encoder_hidden_states, attention_mask)
        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))
        encoder_query = attn.norm_added_q(encoder_query.unflatten(-1, (attn.heads, -1)))
        encoder_key = attn.norm_added_k(encoder_key.unflatten(-1, (attn.heads, -1)))
        encoder_value = frame.scale_text(encoder_value.unflatten(-1, (attn.heads, -1)))
        query = torch.cat([encoder_query, query], dim=1)
        key = torch.cat([encoder_key, key], dim=1)
        value = torch.cat([encoder_value, value], dim=1)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        hidden_states = frame.attend(query, key, value, self.kernel).flatten(2, 3).to(query.dtype)
        encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
            [frame.text_length, hidden_states.shape[1] - frame.text_length], dim=1)
        hidden_states = attn.to_out[1](attn.to_out[0](hidden_states))
        return hidden_states, attn.to_add_out(encoder_hidden_states)


class RoutedFlux2ParallelSelfAttnProcessor:
    """Single-stream processor over ``[text ; image]``; runs ``base`` unchanged unless a frame is armed."""

    _attention_backend = None
    _parallel_config = None

    def __init__(self, base, owner):
        self.base, self.owner, self.kernel = base, owner, _kernel(base)

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        frame = self.owner.frame
        if frame is None:
            return self.base(attn, hidden_states, attention_mask, image_rotary_emb)
        from diffusers.models.embeddings import apply_rotary_emb
        frame.check(hidden_states, None, attention_mask)
        hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden_states = torch.split(
            hidden_states, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1)
        query, key, value = qkv.chunk(3, dim=-1)
        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))
        value = torch.cat([frame.scale_text(value[:, :frame.text_length]), value[:, frame.text_length:]], dim=1)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        hidden_states = frame.attend(query, key, value, self.kernel).flatten(2, 3).to(query.dtype)
        return attn.to_out(torch.cat([hidden_states, attn.mlp_act_fn(mlp_hidden_states)], dim=-1))


def _fresh_bank(cache):
    from core.inference.fbcache import FirstBlockCache
    return FirstBlockCache(cache.threshold, cache.warmup_steps, max_consecutive_hits=cache.max_consecutive_hits,
                           total_steps=cache.total_steps, tail_steps=cache.tail_steps)


def _id_rows(ids):
    return ids[0] if ids.ndim == 3 else ids


class Flux2NegativeAttention:
    """Routing for one FLUX.2 generation: wraps the trunk attention processors until ``restore``.

    ``set_segment`` takes the conditioning's routed entry, a dict with ``negative`` and
    ``null`` (``(embeds, text_ids)``, both None for a segment without a negative) and
    ``weights`` (positive, negative signed NegPip vectors or None).
    """

    def __init__(self, transformer, params, alpha, *, fbcache_target=None, fbcache=None):
        from diffusers.models.transformers.transformer_flux2 import Flux2AttnProcessor, Flux2ParallelSelfAttnProcessor
        from core.inference.conduit_flux2 import ConduitFlux2AttnProcessor, ConduitFlux2ParallelSelfAttnProcessor
        validate(transformer, params)
        self.alpha = alpha
        self.frame = None
        self.segment = None
        self._fbcache_target = fbcache_target
        # A routed row carries extra text, so the CFG branches run apart and never share a bank.
        self._banks = None if fbcache is None else {True: fbcache, False: _fresh_bank(fbcache)}
        self._saved = []
        sites = [(block.attn, (Flux2AttnProcessor, ConduitFlux2AttnProcessor), RoutedFlux2AttnProcessor)
                 for block in transformer.transformer_blocks]
        sites += [(block.attn, (Flux2ParallelSelfAttnProcessor, ConduitFlux2ParallelSelfAttnProcessor),
                   RoutedFlux2ParallelSelfAttnProcessor) for block in transformer.single_transformer_blocks]
        if any(type(module.processor) not in defaults for module, defaults, _ in sites):
            raise ValueError("FLUX.2 negative attention routing requires the default attention processors")
        for module, _, routed in sites:
            self._saved.append((module, module.processor))
            module.set_processor(routed(module.processor, self))

    def restore(self):
        for module, processor in self._saved:
            module.set_processor(processor)
        self._saved = []
        self.frame = None

    def set_segment(self, routed):
        if routed is None:
            raise ValueError("FLUX.2 negative attention routing requires routed conditioning for every segment")
        self.segment = routed
        for bank in (self._banks or {}).values():
            bank.invalidate()

    @contextmanager
    def _forward(self, conditional, frame=None):
        if self._banks is not None:
            self._fbcache_target._fbcache = self._banks[conditional]
        self.frame = frame
        try:
            yield
        finally:
            self.frame = None

    def predict(self, call, hidden_states, timestep, img_ids, positive, positive_ids, unconditional,
                cfg_scale, guidance):
        """Velocity for one step. ``unconditional`` is the CFG ``(embeds, text_ids)`` or None
        (CFG off: one routed forward with the guidance vector); ``call(**kwargs)`` runs the transformer."""
        if unconditional is None:
            vector = torch.full((hidden_states.shape[0],), guidance, device=hidden_states.device,
                                dtype=hidden_states.dtype)
            return self._conditional(call, hidden_states, timestep, img_ids, positive, positive_ids, vector)
        with self._forward(False):
            uncond = call(hidden_states=hidden_states, timestep=timestep, guidance=None,
                          encoder_hidden_states=unconditional[0], txt_ids=unconditional[1], img_ids=img_ids)
        cond = self._conditional(call, hidden_states, timestep, img_ids, positive, positive_ids, None)
        return uncond + cfg_scale * (cond - uncond)

    def _conditional(self, call, hidden_states, timestep, img_ids, positive, positive_ids, guidance):
        segment = self.segment
        texts, weights, routing = [(positive, positive_ids)], [segment["weights"][0]], None
        if segment["negative"] is not None:
            texts += [segment["negative"], segment["null"]]
            weights += [segment["weights"][1], None]
            routing = NegativeAttention(segment["negative"][0], segment["null"][0], self.alpha)
        batch = positive.shape[0]
        embeds = torch.cat([text.to(positive).expand(batch, -1, -1) for text, _ in texts], dim=1)
        ids = torch.cat([_id_rows(text_ids).to(positive_ids.device) for _, text_ids in texts])[None]
        frame = (None if routing is None and weights[0] is None
                 else _Frame(tuple(text.shape[1] for text, _ in texts), tuple(weights), routing))
        with self._forward(True, frame):
            return call(hidden_states=hidden_states, timestep=timestep, guidance=guidance,
                        encoder_hidden_states=embeds, txt_ids=ids, img_ids=img_ids)
