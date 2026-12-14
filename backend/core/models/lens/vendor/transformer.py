"""Lens denoising transformer (DiT).

The model uses a double-stream architecture with joint image+text attention,
RoPE on both streams, and SwiGLU MLPs.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.models.attention import FeedForward
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import AdaLayerNormContinuous, RMSNorm

from core.attention import AttentionMode, dispatch_attention


def get_timestep_embedding(timesteps, embedding_dim, flip_sin_to_cos=False,
    downscale_freq_shift=1.0, scale=1.0, max_period=10000):
    assert timesteps.ndim == 1
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(0, half_dim, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent).to(timesteps.dtype)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb

def apply_rotary_emb_lens(x, freqs_cis):
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.unsqueeze(1)
    x_out = torch.view_as_real(x_complex * freqs_cis).flatten(3)
    return x_out.type_as(x)

class GateMLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class LensTimestepProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)
    def forward(self, timestep, hidden_states):
        proj = self.time_proj(timestep)
        return self.timestep_embedder(proj.to(dtype=hidden_states.dtype))

class LensEmbedRope(nn.Module):
    def __init__(self, theta, axes_dim, scale_rope=False):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim
        self.scale_rope = scale_rope
        pos_index = torch.arange(4096)
        neg_index = torch.arange(4096).flip(0) * -1 - 1
        self.pos_freqs = torch.cat([self._rope_params(pos_index, d, theta) for d in axes_dim], dim=1)
        self.neg_freqs = torch.cat([self._rope_params(neg_index, d, theta) for d in axes_dim], dim=1)
        self.rope_cache: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _rope_params(index, dim, theta=10000):
        assert dim % 2 == 0
        freqs = torch.outer(index, 1.0 / torch.pow(theta, torch.arange(0, dim, 2).float().div(dim)))
        return torch.polar(torch.ones_like(freqs), freqs)

    def forward(self, video_fhw, txt_seq_lens, device=torch.device("cuda")):
        if self.pos_freqs.device != device:
            self.pos_freqs = self.pos_freqs.to(device)
            self.neg_freqs = self.neg_freqs.to(device)
        if isinstance(video_fhw, list):
            video_fhw = video_fhw[0]
        if not isinstance(video_fhw, list):
            video_fhw = [video_fhw]
        if not isinstance(txt_seq_lens, list):
            txt_seq_lens = [txt_seq_lens]
        assert len(video_fhw) == 1
        vid_freqs = []
        max_vid_index = 0
        for idx, fhw in enumerate(video_fhw):
            frame, height, width = fhw
            rope_key = f"{idx}_{height}_{width}"
            if rope_key not in self.rope_cache:
                self.rope_cache[rope_key] = self._compute_video_freqs(frame, height, width, idx=0).to("cpu")
            video_freq = self.rope_cache[rope_key].to(device)
            if self.scale_rope:
                max_vid_index = max(height // 2, width // 2, max_vid_index)
            else:
                max_vid_index = max(height, width, max_vid_index)
            vid_freqs.append(video_freq)
        max_len = max(txt_seq_lens)
        txt_freqs = self.pos_freqs[max_vid_index: max_vid_index + max_len, ...]
        return torch.cat(vid_freqs, dim=0), txt_freqs

    def _compute_video_freqs(self, frame, height, width, idx=0):
        seq_lens = frame * height * width
        freqs_pos = self.pos_freqs.split([d // 2 for d in self.axes_dim], dim=1)
        freqs_neg = self.neg_freqs.split([d // 2 for d in self.axes_dim], dim=1)
        freqs_frame = freqs_pos[0][idx: idx + frame].view(frame, 1, 1, -1).expand(frame, height, width, -1)
        if self.scale_rope:
            freqs_height = torch.cat([freqs_neg[1][-(height - height // 2):], freqs_pos[1][:height // 2]], dim=0).view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = torch.cat([freqs_neg[2][-(width - width // 2):], freqs_pos[2][:width // 2]], dim=0).view(1, 1, width, -1).expand(frame, height, width, -1)
        else:
            freqs_height = freqs_pos[1][:height].view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = freqs_pos[2][:width].view(1, 1, width, -1).expand(frame, height, width, -1)
        freqs = torch.cat([freqs_frame, freqs_height, freqs_width], dim=-1).reshape(seq_lens, -1)
        return freqs.clone().contiguous()

class LensJointAttention(nn.Module):
    # Training-free reference-style KV injection (see core.inference.reference_style).
    # Both default to None at the class level: attention modules that are never
    # stamped (i.e. every module, unless a style-active generation is running)
    # take the byte-identical original code path -- mirrors Krea2Attention's
    # ``_style_ctx``/``block_idx`` class-attr pattern.
    _style_ctx = None
    block_idx = None
    # SushiUI negative attention routing (core.models.lens.negative_attention), armed per forward.
    _negative_attention = None

    def __init__(self, query_dim, added_kv_proj_dim, dim_head=64, heads=8, out_dim=None, eps=1e-5):
        super().__init__()
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.heads = self.inner_dim // dim_head
        self.dim_head = dim_head
        self.out_dim = out_dim if out_dim is not None else query_dim
        self.norm_q = RMSNorm(dim_head, eps=eps)
        self.norm_k = RMSNorm(dim_head, eps=eps)
        self.norm_added_q = RMSNorm(dim_head, eps=eps)
        self.norm_added_k = RMSNorm(dim_head, eps=eps)
        self.img_qkv = nn.Linear(query_dim, 3 * self.inner_dim, bias=True)
        self.txt_qkv = nn.Linear(added_kv_proj_dim, 3 * self.inner_dim, bias=True)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, self.out_dim, bias=True), nn.Identity()])
        self.to_add_out = nn.Linear(self.inner_dim, query_dim, bias=True)

    def forward(self, hidden_states, encoder_hidden_states, image_rotary_emb, attention_mask=None):
        bsz, seq_img, _ = hidden_states.shape
        seq_txt = encoder_hidden_states.shape[1]
        img_qkv = self.img_qkv(hidden_states).view(bsz, seq_img, 3, self.heads, self.dim_head)
        txt_qkv = self.txt_qkv(encoder_hidden_states).view(bsz, seq_txt, 3, self.heads, self.dim_head)
        img_q, img_k, img_v = img_qkv.unbind(dim=2)
        txt_q, txt_k, txt_v = txt_qkv.unbind(dim=2)
        routed = self._negative_attention
        # NegPip (negative-emphasis prompting) branch — OFF by default, installed only
        # by core.inference.negpip_lens.install_negpip when the prompt has a negative
        # emphasis weight. It scales the TEXT value (txt_v) per-token by a signed weight
        # (negative -> subtract the concept); Q and K are untouched, so the attention
        # pattern is unchanged and no extra forward is added. V is neither normed nor
        # RoPE'd, so scaling it here (pre-transpose) is the correct interception point.
        if getattr(self, "_negpip_enabled", False) and self._negpip_weights is not None:
            from core.inference.negpip_lens import scale_text_value
            weights = self._negpip_weights if routed is None else routed.text_weights(self._negpip_weights)
            txt_v = scale_text_value(txt_v, weights)
        img_q = self.norm_q(img_q)
        img_k = self.norm_k(img_k)
        txt_q = self.norm_added_q(txt_q)
        txt_k = self.norm_added_k(txt_k)
        img_freqs, txt_freqs = image_rotary_emb
        if img_freqs.shape[0] < seq_img:
            raise ValueError(f"Image RoPE length {img_freqs.shape[0]} is shorter than image sequence length {seq_img}.")
        img_freqs = img_freqs[:seq_img]
        img_q = apply_rotary_emb_lens(img_q, img_freqs)
        img_k = apply_rotary_emb_lens(img_k, img_freqs)
        if seq_txt > 0:
            if txt_freqs.shape[0] < seq_txt:
                raise ValueError(f"Text RoPE length {txt_freqs.shape[0]} is shorter than text sequence length {seq_txt}.")
            txt_freqs = txt_freqs[:seq_txt]
            txt_q = apply_rotary_emb_lens(txt_q, txt_freqs)
            txt_k = apply_rotary_emb_lens(txt_k, txt_freqs)
        if routed is not None:
            img_hs, txt_hs = routed.attend(self, img_q, img_k, img_v, txt_q, txt_k, txt_v)
            return self.to_out[1](self.to_out[0](img_hs)), self.to_add_out(txt_hs)

        # Training-free reference-style KV injection (StyleAligned/VSP-style) --
        # OFF by default (_style_ctx is None -> byte-identical, including the
        # attention_mask path below since img_k/img_v/img_q are unchanged and no
        # padding is ever appended). Must run strictly AFTER qk-RMSNorm and AFTER
        # RoPE (same reasoning as Krea2Attention: RMSNorm would erase pre-norm
        # scaling, and RoPE must already carry the token position before K is
        # stashed/injected) and strictly BEFORE the img/txt concat below, since
        # Lens's dual-stream projections keep the image tokens as their own BSHD
        # tensor (img_q/img_k/img_v, [bsz, seq_img, heads, dim_head]) until this
        # point -- there is no need to slice a combined stream by img_start/
        # img_end the way Krea2/FLUX.2 do; the whole tensor IS the image region.
        ctx = self._style_ctx
        if ctx is not None and self.block_idx is not None and ctx.active_for_block(self.block_idx):
            if ctx.mode == "capture":
                ctx.store[self.block_idx] = (
                    img_q.detach().clone(),
                    img_k.detach().clone(),
                    img_v.detach().clone(),
                )
            elif ctx.mode == "inject" and ctx.refs is not None:
                # Multi-reference ("stack" / "common_concept"): centralizes the
                # per-ref active/freq/make_ref_value logic in
                # StyleContext.collect_block_refs so this hook stays thin. The
                # single-ref branch below (``ctx.mode == "inject"`` reached only
                # when ``ctx.refs is None``) is completely untouched -- this
                # branch is only ever reached for 2+ refs (see
                # ``lens_pipeline_ops._lens_style_step_multi``'s multi-ref
                # capture and the ``style_refs``/``StyleContext(refs=...)``
                # wiring in ``pipeline_backends.lens``). Same img_start=0/
                # img_end=seq_img slicing as the single-ref branch below, since
                # Lens's dual-stream image tokens are their own BSHD tensor.
                from core.inference.reference_style import inject_kv_multi

                block_refs = ctx.collect_block_refs(self.block_idx, img_v, img_k.device, img_k.dtype)
                if block_refs:
                    ref_len_before = img_k.shape[1]
                    img_k, img_v, img_q = inject_kv_multi(
                        img_k, img_v, img_q, 0, ref_len_before, block_refs, ctx.combine_mode
                    )
                    if attention_mask is not None and img_k.shape[1] != ref_len_before:
                        extra = img_k.shape[1] - ref_len_before
                        pad = attention_mask.new_zeros((attention_mask.shape[0], 1, 1, extra))
                        attention_mask = torch.cat(
                            [attention_mask[..., :seq_img], pad, attention_mask[..., seq_img:]], dim=-1
                        )
            elif ctx.mode == "inject":
                ref_qkv = ctx.store.get(self.block_idx)
                if ref_qkv is not None:
                    from core.inference.reference_style import inject_kv, make_ref_value

                    ref_q, ref_k, ref_v = ref_qkv
                    cfg = ctx.config
                    if cfg.ref_k_strength != 0.0 or cfg.adain_strength > 0.0:
                        freq_vec = cfg.get_freq_scale_vector(self.dim_head, ctx.progress, img_k.device, img_k.dtype)
                        ref_v_final = make_ref_value(
                            img_v, ref_v, cfg.value_mode, cfg.value_adain_strength, cfg.ref_value_mix
                        )
                        ref_len_before = img_k.shape[1]
                        img_k, img_v, img_q = inject_kv(
                            img_k, img_v, ref_k, ref_v_final, 0, ref_len_before,
                            cfg.ref_k_strength, freq_vec, cfg.adain_strength, q=img_q, ref_q=ref_q,
                        )
                        if attention_mask is not None and img_k.shape[1] != ref_len_before:
                            # Extra ref-K/V columns were appended to the IMAGE region --
                            # pad the joint additive mask with unmasked (0.0) entries for
                            # them, inserted at the same offset (right after the image
                            # region, before text) so the later shape check (which now
                            # compares against the ACTUAL post-cat key length, not the
                            # pre-injection seq_img + seq_txt) lines up.
                            extra = img_k.shape[1] - ref_len_before
                            pad = attention_mask.new_zeros((attention_mask.shape[0], 1, 1, extra))
                            attention_mask = torch.cat(
                                [attention_mask[..., :seq_img], pad, attention_mask[..., seq_img:]], dim=-1
                            )

        q = torch.cat([img_q, txt_q], dim=1).transpose(1, 2)
        k = torch.cat([img_k, txt_k], dim=1).transpose(1, 2)
        v = torch.cat([img_v, txt_v], dim=1).transpose(1, 2)
        if attention_mask is not None:
            # Compares against the ACTUAL key sequence length (k.shape[2] -- k is
            # already transposed to BHSD [bsz, heads, seq, dim_head] above, so the
            # sequence axis is index 2, not 1) rather than the pre-injection
            # seq_img + seq_txt, so that style-transfer's extra ref-K/V columns
            # (appended to the image region above) don't trip this check --
            # byte-identical to the original seq_img + seq_txt check whenever no
            # style injection happened this block (the two are equal in that case).
            expected_mask_shape = (bsz, 1, 1, k.shape[2])
            if attention_mask.shape != expected_mask_shape:
                raise ValueError(f"attention_mask must have shape {expected_mask_shape}, got {tuple(attention_mask.shape)}.")
            attention_mask = attention_mask.to(q.dtype)
        # Backend-agnostic attention through the unified conduit. q/k/v are
        # [B, H, S, D] (BHSD); the conduit transposes to its canonical BSHD at the
        # boundary and back. The selected backend is stamped on the module by the
        # inference plumbing (pipeline_backends/lens.py) or the training hook as
        # ``_attention_backend`` (native/flash/sage); default native keeps the
        # path byte-identical to the previous SDPA behavior. When an additive
        # attention_mask is present the conduit auto-downgrades mask-incapable
        # kernels (flash/sage) to native, matching the old ``attention_mask is
        # None`` FA guard.
        out = dispatch_attention(
            q, k, v,
            attn_mask=attention_mask,
            backend=getattr(self, "_attention_backend", "native"),
            mode=AttentionMode.INFERENCE,
            layout="BHSD",
            sparse_site="joint" if self._style_ctx is None else None, sparse_exact=(seq_img, seq_txt),
        )
        out = out.transpose(1, 2).reshape(bsz, seq_img + seq_txt, -1)
        img_hs = out[:, :seq_img, :]
        # NAG (Normalized Attention Guidance) branch — OFF by default, installed only by
        # LensNAGWrapper. Batch layout is [cond, uncond, nag_neg] (bsz==3): the raw image
        # attention output for the cond group is extrapolated away from the nag-negative
        # group in attention-OUTPUT space, then written into both the cond and nag_neg
        # groups so their residual streams stay identical through the remaining blocks.
        if getattr(self, "_nag_enabled", False) and bsz == 3:
            from core.inference.nag_lens import _nag_reduce_and_writeback_image
            img_hs = _nag_reduce_and_writeback_image(
                img_hs, self._nag_scale, self._nag_tau, self._nag_alpha,
            )
        img_out = self.to_out[1](self.to_out[0](img_hs))
        txt_out = self.to_add_out(out[:, seq_img:, :])
        return img_out, txt_out

class LensTransformerBlock(nn.Module):
    def __init__(self, dim, num_attention_heads, attention_head_dim, eps=1e-6, rms_norm=False, gate_mlp=False):
        super().__init__()
        self.attn = LensJointAttention(query_dim=dim, added_kv_proj_dim=dim, dim_head=attention_head_dim, heads=num_attention_heads, out_dim=dim, eps=eps)
        norm_cls = (lambda d: RMSNorm(d, eps=eps)) if rms_norm else (lambda d: nn.LayerNorm(d, elementwise_affine=False, eps=eps))
        mlp_cls = (lambda: GateMLP(dim, int(dim / 3 * 8))) if gate_mlp else (lambda: FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate"))
        self.img_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        self.img_norm1 = norm_cls(dim)
        self.img_norm2 = norm_cls(dim)
        self.img_mlp = mlp_cls()
        self.txt_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        self.txt_norm1 = norm_cls(dim)
        self.txt_norm2 = norm_cls(dim)
        self.txt_mlp = mlp_cls()
        # Gradient checkpointing mode set by LensTransformer2DModel.enable_gradient_checkpointing.
        # One of: "none" | "standard" | "cpu_offload" | "async_cpu_offload"
        self.gradient_checkpoint_mode: str = "none"

    @property
    def gradient_checkpointing(self) -> bool:
        return self.gradient_checkpoint_mode != "none"

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, value):
        if isinstance(value, str):
            self.gradient_checkpoint_mode = value
        else:
            self.gradient_checkpoint_mode = "standard" if value else "none"

    @staticmethod
    def _modulate(x, mod_params):
        shift, scale, gate = mod_params.chunk(3, dim=-1)
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1)

    def _forward_inner(self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, attention_mask=None):
        img_mod1, img_mod2 = self.img_mod(temb).chunk(2, dim=-1)
        txt_mod1, txt_mod2 = self.txt_mod(temb).chunk(2, dim=-1)
        img_modulated, img_gate1 = self._modulate(self.img_norm1(hidden_states), img_mod1)
        txt_modulated, txt_gate1 = self._modulate(self.txt_norm1(encoder_hidden_states), txt_mod1)
        img_attn, txt_attn = self.attn(hidden_states=img_modulated, encoder_hidden_states=txt_modulated, image_rotary_emb=image_rotary_emb, attention_mask=attention_mask)
        hidden_states = hidden_states + img_gate1 * img_attn
        encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn
        img_modulated2, img_gate2 = self._modulate(self.img_norm2(hidden_states), img_mod2)
        hidden_states = hidden_states + img_gate2 * self.img_mlp(img_modulated2)
        txt_modulated2, txt_gate2 = self._modulate(self.txt_norm2(encoder_hidden_states), txt_mod2)
        encoder_hidden_states = encoder_hidden_states + txt_gate2 * self.txt_mlp(txt_modulated2)
        return encoder_hidden_states, hidden_states

    def forward(self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, attention_mask=None):
        mode = self.gradient_checkpoint_mode if self.training else "none"
        if mode == "none":
            return self._forward_inner(hidden_states, encoder_hidden_states, temb, image_rotary_emb, attention_mask)

        # attention_mask has no gradient and is shared across steps — capture in closure.
        def _custom(hs, ehs, t, rope):
            return self._forward_inner(hs, ehs, t, rope, attention_mask)

        if mode == "standard":
            from torch.utils.checkpoint import checkpoint
            return checkpoint(_custom, hidden_states, encoder_hidden_states, temb, image_rotary_emb,
                              use_reentrant=False)

        if mode in ("cpu_offload", "async_cpu_offload"):
            from torch.utils.checkpoint import checkpoint
            compute_device = next(self.parameters()).device
            non_blocking = (mode == "async_cpu_offload")

            def _wrap(*inputs):
                return _custom(*[t.to(compute_device, non_blocking=non_blocking)
                                 if isinstance(t, torch.Tensor) else t for t in inputs])

            def _to_cpu(t):
                if not isinstance(t, torch.Tensor) or not t.is_cuda:
                    return t
                if non_blocking:
                    cpu_copy = torch.empty(t.shape, dtype=t.dtype, device="cpu",
                                           pin_memory=torch.cuda.is_available())
                    cpu_copy.copy_(t, non_blocking=True)
                    return cpu_copy
                return t.cpu()

            return checkpoint(_wrap,
                              _to_cpu(hidden_states), _to_cpu(encoder_hidden_states),
                              _to_cpu(temb), _to_cpu(image_rotary_emb),
                              use_reentrant=False)

        # Unknown mode — fall back without checkpointing.
        return self._forward_inner(hidden_states, encoder_hidden_states, temb, image_rotary_emb, attention_mask)

class LensTransformer2DModel(ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin, CacheMixin):
    _supports_gradient_checkpointing = True
    _no_split_modules = ["LensTransformerBlock"]
    _skip_layerwise_casting_patterns = ["pos_embed", "norm"]
    _repeated_blocks = ["LensTransformerBlock"]

    # Training-free reference-style transfer: set externally by the Lens denoise
    # loop (core.models.lens.lens_pipeline_ops) to a core.inference.reference_style
    # StyleContext ("capture" or "inject") for a style-active step, or left None
    # (the class default) the rest of the time -- None means every attention
    # module's ``_style_ctx`` stays None too (see ``_stamp_style_context``), so a
    # generation without a style reference never touches this mechanism at all.
    _style_ctx = None

    # REPA tap: when ``_repa_tap_depth`` is set (0-based block index, armed by
    # BaseTrainer._setup_repa), the block loop stashes that block's IMAGE stream
    # [B, N_img, inner_dim] in ``_repa_tap_out``. None = disabled (no-op).
    _repa_tap_depth = None
    _repa_tap_out = None

    # SushiUI negative attention routing: when armed, the positive text is packed with the routed negative.
    _negative_attention = None

    def _stamp_style_context(self) -> None:
        """Propagate ``self._style_ctx`` (and each block's static index) onto every
        ``transformer_blocks[i].attn`` module. Cheap no-op assignment loop when
        ``_style_ctx`` is None (the default), keeping the attention forward path
        byte-identical. Unlike Krea2 (whose single main-block stack needs an
        img_start/img_end range recorded on the context), Lens's dual-stream
        attention already receives the image tokens as their own tensor -- the
        image-token range is implicitly ``[0, seq_img)`` of THAT tensor, so
        nothing needs to be recorded here beyond the context object and block_idx."""
        ctx = self._style_ctx
        if ctx is not None:
            ctx.config.resolve_default_block_range(len(self.transformer_blocks))
        for idx, block in enumerate(self.transformer_blocks):
            block.attn.block_idx = idx
            block.attn._style_ctx = ctx

    @register_to_config
    def __init__(self, patch_size=2, in_channels=128, out_channels=32, num_layers=48,
                 attention_head_dim=64, num_attention_heads=24, inner_dim=1536, enc_hidden_dim=2880,
                 axes_dims_rope=(8, 28, 28), gate_mlp=True, rms_norm=True,
                 multi_layer_encoder_feature=True, selected_layer_index=(5, 11, 17, 23)):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim
        self.multi_layer_encoder_feature = multi_layer_encoder_feature
        self.selected_layer_index = list(selected_layer_index)
        self.pos_embed = LensEmbedRope(theta=10000, axes_dim=list(axes_dims_rope), scale_rope=True)
        self.time_text_embed = LensTimestepProjEmbeddings(embedding_dim=self.inner_dim)
        if self.multi_layer_encoder_feature:
            self.txt_norm = nn.ModuleList([RMSNorm(enc_hidden_dim, eps=1e-5) for _ in self.selected_layer_index])
            self.txt_in = nn.Linear(enc_hidden_dim * len(self.selected_layer_index), self.inner_dim)
        else:
            self.txt_norm = RMSNorm(enc_hidden_dim, eps=1e-5)
            self.txt_in = nn.Linear(enc_hidden_dim, self.inner_dim)
        self.img_in = nn.Linear(in_channels, self.inner_dim)
        self.transformer_blocks = nn.ModuleList([
            LensTransformerBlock(dim=self.inner_dim, num_attention_heads=num_attention_heads,
                                 attention_head_dim=attention_head_dim, rms_norm=rms_norm, gate_mlp=gate_mlp)
            for _ in range(num_layers)
        ])
        self.norm_out = AdaLayerNormContinuous(self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=True)

    def forward(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask,
                timestep, img_shapes, attention_kwargs=None, alignment_noise=None):
        pair = getattr(self,"vae_latent_bridge",None)
        if pair is None:
            return self._forward_native(hidden_states,encoder_hidden_states,encoder_hidden_states_mask,
                timestep,img_shapes,attention_kwargs)
        from core.models.lens.residual_unet import _grid
        from core.models.components.spatial_swap import map_packed_image
        grid = _grid(img_shapes,hidden_states.shape[0],hidden_states.shape[1])
        states = map_packed_image(pair,hidden_states,grid,sigma=timestep,noise=alignment_noise)
        output = self._forward_native(states,encoder_hidden_states,encoder_hidden_states_mask,
            timestep,img_shapes,attention_kwargs)
        return map_packed_image(pair,output,grid,output=True,noise=alignment_noise,
                                x_t=hidden_states,sigma=timestep)

    def _forward_native(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask,
                        timestep, img_shapes, attention_kwargs=None):
        if getattr(self, "_residual_unet_spec", None) is not None:
            from core.models.lens.residual_unet import run_rewired_lens
            return run_rewired_lens(self, hidden_states, encoder_hidden_states, encoder_hidden_states_mask,
                                   timestep, img_shapes, attention_kwargs)
        bsz, img_len, _ = hidden_states.shape
        if self.multi_layer_encoder_feature:
            if not isinstance(encoder_hidden_states, (list, tuple)):
                raise ValueError("multi_layer_encoder_feature=True expects a list of per-layer text tensors.")
            if len(encoder_hidden_states) != len(self.selected_layer_index):
                raise ValueError(f"Expected {len(self.selected_layer_index)} text feature layers, got {len(encoder_hidden_states)}.")
            text_seq_len = encoder_hidden_states[0].shape[1]
            for i, feat in enumerate(encoder_hidden_states):
                if feat.shape[0] != bsz:
                    raise ValueError(f"Text feature layer {i} batch size {feat.shape[0]} does not match hidden_states batch size {bsz}.")
                if feat.shape[1] != text_seq_len:
                    raise ValueError(f"Text feature layer {i} sequence length {feat.shape[1]} does not match layer 0 length {text_seq_len}.")
        else:
            if not isinstance(encoder_hidden_states, torch.Tensor):
                raise ValueError("multi_layer_encoder_feature=False expects a single text feature tensor.")
            if encoder_hidden_states.shape[0] != bsz:
                raise ValueError(f"Text feature batch size {encoder_hidden_states.shape[0]} does not match hidden_states batch size {bsz}.")
            text_seq_len = encoder_hidden_states.shape[1]
        if encoder_hidden_states_mask.shape != (bsz, text_seq_len):
            raise ValueError(f"encoder_hidden_states_mask must have shape {(bsz, text_seq_len)}, got {tuple(encoder_hidden_states_mask.shape)}.")
        attention_mask = self._build_joint_attention_mask(encoder_hidden_states_mask, img_len)
        hidden_states = self.img_in(hidden_states)
        timestep = timestep.to(hidden_states.dtype)
        self._stamp_style_context()
        encoder_hidden_states = self._embed_text(encoder_hidden_states)
        temb = self.time_text_embed(timestep, hidden_states)
        routed = self._negative_attention
        if routed is None:
            image_rotary_emb = self.pos_embed(img_shapes, [text_seq_len], device=hidden_states.device)
        else:
            encoder_hidden_states, image_rotary_emb = routed.pack(
                self, encoder_hidden_states, encoder_hidden_states_mask, img_shapes)
        # Optional block-swap offloader (set by pipeline lens.py for VRAM optimization):
        # streams each block's weights between CPU and GPU around its forward.
        offloader = getattr(self, "_block_offloader", None)

        # REPA tap (training-only): drop any stream a previous forward stashed, so
        # a step whose tap does not fire reads None rather than stale tokens.
        repa_tap_depth = self._repa_tap_depth
        if repa_tap_depth is not None:
            self._repa_tap_out = None

        # First Block Cache (FBCache): OFF by default (_fbcache is None -> byte-identical,
        # including the block-swap wait/submit path below). When a FirstBlockCache is attached
        # by the Lens denoising loop, run only transformer_blocks[0], take its residual on the
        # IMAGE stream (hidden_states) as the indicator, and either reuse the cached full residual
        # (skip transformer_blocks[1:]) or run them and refresh the cache. Lens is dual-stream:
        # each block returns (encoder_hidden_states, hidden_states) and BOTH evolve through the
        # block list, so the cached object is the (text_residual, image_residual) tuple while only
        # the image residual drives the hit/miss decision (per FBCache's image-stream indicator).
        # Shape-stable across steps within a generation (same image size + captions). Mutually
        # exclusive with Spectrum and Block Swap (guarded in the pipeline), so this branch never
        # runs alongside _block_offloader.
        fbcache = getattr(self, "_fbcache", None)
        if fbcache is not None:
            fbcache_step = getattr(self, "_fbcache_step", 0)
            orig_txt = encoder_hidden_states
            orig_img = hidden_states
            encoder_hidden_states, hidden_states = self.transformer_blocks[0](
                hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                temb=temb, image_rotary_emb=image_rotary_emb, attention_mask=attention_mask)
            indicator = hidden_states - orig_img  # image-stream first-block residual
            if fbcache.use_cache(indicator, fbcache_step):
                # Cache hit: reuse the full-block residuals, skip transformer_blocks[1:].
                txt_res, img_res = fbcache.get()
                encoder_hidden_states = orig_txt + txt_res
                hidden_states = orig_img + img_res
            else:
                # Cache miss: run remaining blocks from the first block's outputs, refresh cache.
                for block in self.transformer_blocks[1:]:
                    encoder_hidden_states, hidden_states = block(
                        hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                        temb=temb, image_rotary_emb=image_rotary_emb, attention_mask=attention_mask)
                fbcache.store((encoder_hidden_states - orig_txt, hidden_states - orig_img))
        else:
            for block_idx, block in enumerate(self.transformer_blocks):
                if offloader is not None:
                    offloader.wait_for_block(block_idx)
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                    temb=temb, image_rotary_emb=image_rotary_emb, attention_mask=attention_mask)
                # Assignment rather than a forward hook: the tap is then the
                # tensor the loss sees, with no hook ordering or checkpoint
                # recompute semantics to reason about.
                if block_idx == repa_tap_depth:
                    self._repa_tap_out = hidden_states
                if offloader is not None:
                    offloader.submit_move_blocks_forward(block_idx)
        hidden_states = self.norm_out(hidden_states, temb)
        return self.proj_out(hidden_states)

    def _embed_text(self, encoder_hidden_states):
        if self.multi_layer_encoder_feature:
            normed = [self.txt_norm[i](encoder_hidden_states[i]) for i in range(len(self.selected_layer_index))]
            encoder_hidden_states = torch.cat(normed, dim=-1)
        else:
            encoder_hidden_states = self.txt_norm(encoder_hidden_states)
        return self.txt_in(encoder_hidden_states)

    def enable_gradient_checkpointing(self, cpu_offload: bool = False,
                                      async_offload: bool = False) -> None:
        """Enable activation checkpointing on every transformer block.

        Modes (highest precedence first):
          async_offload=True  -> non-blocking CPU offload ("async_cpu_offload")
          cpu_offload=True    -> blocking CPU offload ("cpu_offload")
          both False          -> standard torch.utils.checkpoint ("standard")
        """
        mode = ("async_cpu_offload" if async_offload
                else "cpu_offload" if cpu_offload
                else "standard")
        for block in self.transformer_blocks:
            block.gradient_checkpoint_mode = mode

    def disable_gradient_checkpointing(self) -> None:
        for block in self.transformer_blocks:
            block.gradient_checkpoint_mode = "none"

    @staticmethod
    def _build_joint_attention_mask(text_mask, img_len):
        if text_mask.dtype != torch.bool:
            text_mask = text_mask.bool()
        bsz = text_mask.shape[0]
        img_ones = torch.ones((bsz, img_len), dtype=torch.bool, device=text_mask.device)
        joint = torch.cat([img_ones, text_mask], dim=1)
        additive = torch.zeros_like(joint, dtype=torch.float32)
        additive.masked_fill_(~joint, float("-inf"))
        return additive[:, None, None, :]
