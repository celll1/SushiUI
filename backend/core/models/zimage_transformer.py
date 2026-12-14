"""Z-Image Transformer."""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

# Z-Image model configuration constants
# Extracted from Z-Image config/model.py to avoid import conflicts with SushiUI's config module
ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32
ROPE_THETA = 256.0
ROPE_AXES_DIMS = [32, 48, 48]
ROPE_AXES_LENS = [1536, 512, 512]
FREQUENCY_EMBEDDING_SIZE = 256
MAX_PERIOD = 10000


class TimestepEmbedder(nn.Module):
    def __init__(self, out_size, mid_size=None, frequency_embedding_size=FREQUENCY_EMBEDDING_SIZE):
        super().__init__()
        if mid_size is None:
            mid_size = out_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, mid_size, bias=True),
            nn.SiLU(),
            nn.Linear(mid_size, out_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=MAX_PERIOD):
        with torch.amp.autocast("cuda", enabled=False):
            half = dim // 2
            freqs = torch.exp(
                -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
            )
            args = t[:, None].float() * freqs[None]
            embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            if dim % 2:
                embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        weight_dtype = self.mlp[0].weight.dtype
        if weight_dtype.is_floating_point:
            t_freq = t_freq.to(weight_dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return output * self.weight


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def apply_rotary_emb(x_in: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.unsqueeze(2)
        x_out = torch.view_as_real(x * freqs_cis).flatten(3)
        return x_out.type_as(x_in)


class ZImageAttention(nn.Module):
    _attention_backend = None
    # NAG (Normalized Attention Guidance) context. None => NAG off (default), and the
    # forward path below is byte-identical to the original. Set to a NAGContext by the
    # Z-Image denoising loop only while NAG is active. See core/inference/nag_zimage.py.
    _nag_ctx = None
    # NegPip (signed-value attention) context. None => NegPip off (default), forward is
    # byte-identical. Set to a NegPipContext by the Z-Image denoising loop only while a prompt
    # with a negative emphasis weight is active. See core/inference/negpip_zimage.py.
    _negpip_ctx = None
    # Training-free reference-style transfer (StyleAligned/VSP-style KV injection) context.
    # None => style transfer off (default), forward is byte-identical. Set (per-instance, NOT
    # class-level like NAG/NegPip above, because it needs a per-block store keyed by
    # ``block_idx``) by ``ZImageTransformer2DModel._stamp_style_context`` only while a style
    # reference is attached. See core/inference/reference_style.py and pipeline_backends/zimage.py
    # (``ZImageMixin._zimage_style_step``).
    _style_ctx = None
    block_idx: Optional[int] = None
    # Per-forward negative attention routing state, stamped on joint layers only.
    # See core/models/zimage_negative_attention.py.
    _negative_attention = None

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, qk_norm: bool = True, eps: float = 1e-5):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads

        self.to_q = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.to_k = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.to_v = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(n_heads * self.head_dim, dim, bias=False)])

        self.norm_q = RMSNorm(self.head_dim, eps=eps) if qk_norm else None
        self.norm_k = RMSNorm(self.head_dim, eps=eps) if qk_norm else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        query = self.to_q(hidden_states)
        key = self.to_k(hidden_states)
        value = self.to_v(hidden_states)

        query = query.unflatten(-1, (self.n_heads, -1))
        key = key.unflatten(-1, (self.n_kv_heads, -1))
        value = value.unflatten(-1, (self.n_kv_heads, -1))

        # NegPip (signed-value attention): OFF by default (_negpip_ctx is None). When active,
        # scale the caption (suffix) portion of the attention VALUE by signed per-token weights
        # so a negatively-weighted token subtracts its concept. Q and K are untouched. This is a
        # single elementwise multiply (no extra forward). Applied before RoPE/qk-norm, which only
        # touch Q/K -- V is unaffected by those, so ordering is irrelevant for V.
        negpip_ctx = type(self)._negpip_ctx
        if negpip_ctx is not None:
            from core.inference.negpip_zimage import apply_negpip_to_value
            value = apply_negpip_to_value(value, negpip_ctx)

        if self.norm_q is not None:
            query = self.norm_q(query)
        if self.norm_k is not None:
            key = self.norm_k(key)

        routed = self._negative_attention
        if routed is not None:
            hidden_states = routed.attend(self, query, key, value, freqs_cis)
            return self.to_out[0](hidden_states.flatten(2, 3).to(value.dtype))

        if freqs_cis is not None:
            query = apply_rotary_emb(query, freqs_cis)
            key = apply_rotary_emb(key, freqs_cis)

        # --- Reference-style KV injection (training-free) ---
        # OFF by default (_style_ctx is None) -- byte-identical forward. Must run strictly
        # AFTER qk-RMSNorm and AFTER RoPE (mirrors Krea2Attention / FLUX.2's
        # StyleConduitFlux2AttnProcessor): RMSNorm would erase pre-norm scaling, and RoPE must
        # already be baked into K before it is stashed/injected (the rotary phase carries the
        # token position; injecting pre-RoPE K would desync the reference's positions from the
        # target's). Image tokens are the PREFIX of the unified [image; caption] sequence in
        # Z-Image (img_start=0), unlike Krea2/FLUX.2 where they are the suffix after text --
        # img_start/img_end are stamped once per forward by
        # ZImageTransformer2DModel._stamp_style_context using x_item_seqlens[0] (same value the
        # NAG/NegPip contexts use for "image_len").
        style_ctx = self._style_ctx
        if style_ctx is not None and self.block_idx is not None and style_ctx.active_for_block(self.block_idx):
            img_start, img_end = style_ctx.img_start, style_ctx.img_end
            if style_ctx.mode == "capture":
                # Stash post-norm/post-RoPE image-token Q/K/V (Query captured too: target-Q's
                # AdaIN alignment is stylized by the REFERENCE Query, not the reference Key).
                style_ctx.store[self.block_idx] = (
                    query[:, img_start:img_end].detach().clone(),
                    key[:, img_start:img_end].detach().clone(),
                    value[:, img_start:img_end].detach().clone(),
                )
            elif style_ctx.mode == "inject" and style_ctx.refs is not None:
                # Multi-reference ("stack" / "common_concept"): centralizes the
                # per-ref active/freq/make_ref_value logic in
                # StyleContext.collect_block_refs so this hook stays thin. The
                # single-ref branch below (``style_ctx.mode == "inject"`` reached
                # only when ``style_ctx.refs is None``) is completely untouched --
                # this branch is only ever reached for 2+ refs (see
                # ``pipeline_backends.zimage.ZImageMixin._zimage_style_step``'s
                # multi-ref capture and the ``style_refs``/``StyleContext(refs=...)``
                # wiring in ``ZImageMixin._zimage_denoising_loop``).
                from core.inference.reference_style import inject_kv_multi

                target_v_img = value[:, img_start:img_end]
                block_refs = style_ctx.collect_block_refs(self.block_idx, target_v_img, key.device, key.dtype)
                if block_refs:
                    ref_len_before = key.shape[1]
                    key, value, query = inject_kv_multi(
                        key, value, query, img_start, img_end, block_refs, style_ctx.combine_mode
                    )
                    # attention_mask arrives here as a 2D [B, S_k] bool mask (see the
                    # single-ref branch's comment below) -- pad by the ACTUAL appended
                    # key-length delta (multiple refs of potentially different lengths
                    # may have been concatenated by inject_kv_multi's "stack" mode).
                    if attention_mask is not None and key.shape[1] != ref_len_before:
                        pad_len = key.shape[1] - ref_len_before
                        pad = attention_mask.new_ones(attention_mask.shape[0], pad_len)
                        attention_mask = torch.cat([attention_mask, pad], dim=-1)
            elif style_ctx.mode == "inject":
                ref_qkv = style_ctx.store.get(self.block_idx)
                if ref_qkv is not None:
                    from core.inference.reference_style import inject_kv, make_ref_value

                    ref_q, ref_k, ref_v = ref_qkv
                    cfg = style_ctx.config
                    if cfg.ref_k_strength != 0.0 or cfg.adain_strength > 0.0:
                        freq_vec = cfg.get_freq_scale_vector(self.head_dim, style_ctx.progress, key.device, key.dtype)
                        target_v_img = value[:, img_start:img_end]
                        ref_v_final = make_ref_value(
                            target_v_img, ref_v, cfg.value_mode, cfg.value_adain_strength, cfg.ref_value_mix
                        )
                        ref_len_before = key.shape[1]
                        key, value, query = inject_kv(
                            key, value, ref_k, ref_v_final, img_start, img_end,
                            cfg.ref_k_strength, freq_vec, cfg.adain_strength, q=query, ref_q=ref_q,
                        )
                        # attention_mask arrives here as a 2D [B, S_k] bool mask (see
                        # ``core.attention.backends._process_mask``, which reshapes it to
                        # [B,1,1,S_k] internally) -- pad the trailing (key) axis to match the
                        # newly-appended reference columns, mirroring Krea2Attention's 4D-mask pad.
                        if attention_mask is not None and key.shape[1] != ref_len_before:
                            ref_len = ref_k.shape[1]
                            pad = attention_mask.new_ones(attention_mask.shape[0], ref_len)
                            attention_mask = torch.cat([attention_mask, pad], dim=-1)

        # FP32 norm weights may promote Q/K under mixed precision; V owns the matmul dtype.
        dtype = value.dtype
        query, key = query.to(dtype), key.to(dtype)

        # Dispatch attention (using local implementation from zimage_utils)
        from core.zimage_utils import dispatch_attention

        hidden_states = dispatch_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False, backend=self._attention_backend
        )

        # NAG (Normalized Attention Guidance): OFF by default (_nag_ctx is None). When
        # active, extrapolate the image (prefix) attention output of the positive/cond
        # group away from the nag-negative group before the output projection.
        nag_ctx = type(self)._nag_ctx
        if nag_ctx is not None:
            from core.inference.nag_zimage import apply_nag_to_attention_output
            hidden_states = apply_nag_to_attention_output(hidden_states, nag_ctx)

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(dtype)

        output = self.to_out[0](hidden_states)
        return output


def set_zimage_attention_backend(backend: Optional[str]) -> str:
    """Select the inference attention backend on ``ZImageAttention``.

    Two concerns are handled here:

    1. **Normalization.** The raw selector (``attention_type`` / global setting)
       is passed through :func:`core.attention.normalize_backend`, so UI/alias
       spellings ("normal"/"none"/"sdpa"/``None``) collapse to the canonical
       ``"native"`` key -- fixing the historical silent ``"normal"``
       fall-through. The non-fungible ``"sla"`` backend is a passthrough in
       ``normalize_backend`` and is therefore preserved verbatim, so SLA models
       keep their required kernel.

    2. **Dual-module hazard.** This transformer can live in ``sys.modules`` under
       more than one key -- ``"core.models.zimage_transformer"`` (normal package
       import) and the bare ``"zimage_transformer"`` (top-level identity used by
       the training dual-module resolution path). Those are DISTINCT module
       objects, each with its own ``ZImageAttention`` class and its own
       ``_attention_backend`` class attribute. Setting it on only one leaves the
       other stale, so a running transformer built from the other identity would
       dispatch with the wrong backend. We set the canonical value on every
       ``ZImageAttention`` class object that currently exists.

    Returns the canonical backend string that was applied.
    """
    import sys

    from core.attention import normalize_backend

    canonical = normalize_backend(backend)

    applied: set = set()
    for mod_name in ("zimage_transformer", "core.models.zimage_transformer", __name__):
        module = sys.modules.get(mod_name)
        if module is None:
            continue
        attn_cls = getattr(module, "ZImageAttention", None)
        if attn_cls is None or id(attn_cls) in applied:
            continue
        attn_cls._attention_backend = canonical
        applied.add(id(attn_cls))

    return canonical


class ZImageTransformerBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        norm_eps: float,
        qk_norm: bool,
        modulation=True,
    ):
        super().__init__()
        self.dim = dim
        self.head_dim = dim // n_heads
        self.layer_id = layer_id
        self.modulation = modulation

        self.attention = ZImageAttention(dim, n_heads, n_kv_heads, qk_norm, norm_eps)
        self.feed_forward = FeedForward(dim=dim, hidden_dim=int(dim / 3 * 8))

        self.attention_norm1 = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm1 = RMSNorm(dim, eps=norm_eps)
        self.attention_norm2 = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm2 = RMSNorm(dim, eps=norm_eps)

        if modulation:
            self.adaLN_modulation = nn.ModuleList([nn.Linear(min(dim, ADALN_EMBED_DIM), 4 * dim, bias=True)])

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        freqs_cis: torch.Tensor,
        adaln_input: Optional[torch.Tensor] = None,
    ):
        # Block Swap compatibility: ensure weights are on GPU (for gradient checkpointing recomputation)
        if hasattr(self, 'adaLN_modulation') and self.adaLN_modulation is not None:
            first_param = next(self.adaLN_modulation[0].parameters(), None)
            if first_param is not None and first_param.device.type == 'cpu' and x.device.type == 'cuda':
                # Weights are on CPU but input is on GPU - move weights to GPU synchronously
                from core.memory_management.block_offloading import weighs_to_device
                weighs_to_device(self, x.device)
                if x.device.type == 'cuda':
                    import torch
                    torch.cuda.synchronize()

        if self.modulation:
            assert adaln_input is not None
            scale_msa, gate_msa, scale_mlp, gate_mlp = (
                self.adaLN_modulation[0](adaln_input).unsqueeze(1).chunk(4, dim=2)
            )
            gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
            scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

            attn_out = self.attention(
                self.attention_norm1(x) * scale_msa,
                attention_mask=attn_mask,
                freqs_cis=freqs_cis,
            )
            x = x + gate_msa * self.attention_norm2(attn_out)
            x = x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))
        else:
            attn_out = self.attention(
                self.attention_norm1(x),
                attention_mask=attn_mask,
                freqs_cis=freqs_cis,
            )
            x = x + self.attention_norm2(attn_out)
            x = x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))

        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(min(hidden_size, ADALN_EMBED_DIM), hidden_size, bias=True),
        )

    def forward(self, x, c):
        scale = 1.0 + self.adaLN_modulation(c)
        x = self.norm_final(x) * scale.unsqueeze(1)
        x = self.linear(x)
        return x


class RopeEmbedder:
    def __init__(
        self,
        theta: float = ROPE_THETA,
        axes_dims: List[int] = ROPE_AXES_DIMS,
        axes_lens: List[int] = ROPE_AXES_LENS,
    ):
        self.theta = theta
        self.axes_dims = axes_dims
        self.axes_lens = axes_lens
        assert len(axes_dims) == len(axes_lens)
        self.freqs_cis = None

    @staticmethod
    def precompute_freqs_cis(dim: List[int], end: List[int], theta: float = ROPE_THETA):
        with torch.device("cpu"):
            freqs_cis = []
            for i, (d, e) in enumerate(zip(dim, end)):
                freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64, device="cpu") / d))
                timestep = torch.arange(e, device=freqs.device, dtype=torch.float64)
                freqs = torch.outer(timestep, freqs).float()
                freqs_cis_i = torch.polar(torch.ones_like(freqs), freqs).to(torch.complex64)
                freqs_cis.append(freqs_cis_i)
            return freqs_cis

    def __call__(self, ids: torch.Tensor):
        assert ids.ndim == 2
        assert ids.shape[-1] == len(self.axes_dims)
        device = ids.device

        if self.freqs_cis is None:
            self.freqs_cis = self.precompute_freqs_cis(self.axes_dims, self.axes_lens, theta=self.theta)
            self.freqs_cis = [freqs_cis.to(device) for freqs_cis in self.freqs_cis]
        else:
            if self.freqs_cis[0].device != device:
                self.freqs_cis = [freqs_cis.to(device) for freqs_cis in self.freqs_cis]

        result = []
        for i in range(len(self.axes_dims)):
            index = ids[:, i]
            result.append(self.freqs_cis[i][index])
        return torch.cat(result, dim=-1)


class ZImageTransformer2DModel(nn.Module):
    def __init__(
        self,
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels=16,
        dim=3840,
        n_layers=30,
        n_refiner_layers=2,
        n_heads=30,
        n_kv_heads=30,
        norm_eps=1e-5,
        qk_norm=True,
        cap_feat_dim=2560,
        rope_theta=ROPE_THETA,
        t_scale=1000.0,
        axes_dims=ROPE_AXES_DIMS,
        axes_lens=ROPE_AXES_LENS,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.all_patch_size = all_patch_size
        self.all_f_patch_size = all_f_patch_size
        self.dim = dim
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_refiner_layers = n_refiner_layers
        self.n_kv_heads = n_kv_heads
        self.norm_eps = norm_eps
        self.qk_norm = qk_norm
        self.cap_feat_dim = cap_feat_dim
        self.rope_theta = rope_theta
        self.t_scale = t_scale

        assert len(all_patch_size) == len(all_f_patch_size)

        all_x_embedder = {}
        all_final_layer = {}
        for patch_size, f_patch_size in zip(all_patch_size, all_f_patch_size):
            x_embedder = nn.Linear(f_patch_size * patch_size * patch_size * in_channels, dim, bias=True)
            all_x_embedder[f"{patch_size}-{f_patch_size}"] = x_embedder
            final_layer = FinalLayer(dim, patch_size * patch_size * f_patch_size * self.out_channels)
            all_final_layer[f"{patch_size}-{f_patch_size}"] = final_layer

        self.all_x_embedder = nn.ModuleDict(all_x_embedder)
        self.all_final_layer = nn.ModuleDict(all_final_layer)

        self.noise_refiner = nn.ModuleList(
            [
                ZImageTransformerBlock(1000 + layer_id, dim, n_heads, n_kv_heads, norm_eps, qk_norm, modulation=True)
                for layer_id in range(n_refiner_layers)
            ]
        )

        self.context_refiner = nn.ModuleList(
            [
                ZImageTransformerBlock(layer_id, dim, n_heads, n_kv_heads, norm_eps, qk_norm, modulation=False)
                for layer_id in range(n_refiner_layers)
            ]
        )

        self.t_embedder = TimestepEmbedder(min(dim, ADALN_EMBED_DIM), mid_size=1024)
        self.cap_embedder = nn.Sequential(
            RMSNorm(cap_feat_dim, eps=norm_eps),
            nn.Linear(cap_feat_dim, dim, bias=True),
        )

        self.x_pad_token = nn.Parameter(torch.empty((1, dim)))
        self.cap_pad_token = nn.Parameter(torch.empty((1, dim)))

        self.layers = nn.ModuleList(
            [
                ZImageTransformerBlock(layer_id, dim, n_heads, n_kv_heads, norm_eps, qk_norm)
                for layer_id in range(n_layers)
            ]
        )

        head_dim = dim // n_heads
        assert head_dim == sum(axes_dims)
        self.axes_dims = axes_dims
        self.axes_lens = axes_lens

        self.rope_embedder = RopeEmbedder(theta=rope_theta, axes_dims=axes_dims, axes_lens=axes_lens)

        # Gradient checkpointing flag
        self.gradient_checkpointing = False

    @property
    def config(self):
        from core.models.zimage_residual_unet import native_config
        return native_config(self)

    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing for memory-efficient training."""
        self.gradient_checkpointing = True

    def unpatchify(self, x: List[torch.Tensor], size: List[Tuple], patch_size, f_patch_size) -> List[torch.Tensor]:
        pH = pW = patch_size
        pF = f_patch_size
        bsz = len(x)
        assert len(size) == bsz
        for i in range(bsz):
            F, H, W = size[i]
            ori_len = (F // pF) * (H // pH) * (W // pW)
            x[i] = (
                x[i][:ori_len]
                .view(F // pF, H // pH, W // pW, pF, pH, pW, self.out_channels)
                .permute(6, 0, 3, 1, 4, 2, 5)
                .reshape(self.out_channels, F, H, W)
            )
        return x

    @staticmethod
    def create_coordinate_grid(size, start=None, device=None):
        if start is None:
            start = (0 for _ in size)
        axes = [torch.arange(x0, x0 + span, dtype=torch.int32, device=device) for x0, span in zip(start, size)]
        grids = torch.meshgrid(axes, indexing="ij")
        return torch.stack(grids, dim=-1)

    def _pad_caption(self, cap_feat: torch.Tensor, device):
        """One caption padded to ``SEQ_MULTI_OF`` -> (features, rotary ids at frames 1..L, pad mask)."""
        cap_ori_len = len(cap_feat)
        cap_padding_len = (-cap_ori_len) % SEQ_MULTI_OF
        cap_padded_pos_ids = self.create_coordinate_grid(
            size=(cap_ori_len + cap_padding_len, 1, 1),
            start=(1, 0, 0),
            device=device,
        ).flatten(0, 2)
        cap_pad_mask = (
            torch.cat(
                [
                    torch.zeros((cap_ori_len,), dtype=torch.bool, device=device),
                    torch.ones((cap_padding_len,), dtype=torch.bool, device=device),
                ],
                dim=0,
            )
            if cap_padding_len > 0
            else torch.zeros((cap_ori_len,), dtype=torch.bool, device=device)
        )
        cap_padded_feat = (
            torch.cat(
                [cap_feat, cap_feat[-1:].repeat(cap_padding_len, 1)],
                dim=0,
            )
            if cap_padding_len > 0
            else cap_feat
        )
        return cap_padded_feat, cap_padded_pos_ids, cap_pad_mask

    def _refine_captions(self, cap_feats, cap_pos_ids, cap_inner_pad_mask, bsz, device):
        """Embed padded captions and run the context refiner -> (features, rotary, item lengths)."""
        cap_item_seqlens = [len(_) for _ in cap_feats]
        assert all(_ % SEQ_MULTI_OF == 0 for _ in cap_item_seqlens)
        cap_max_item_seqlen = max(cap_item_seqlens)

        cap_feats = torch.cat(cap_feats, dim=0)
        cap_feats = self.cap_embedder(cap_feats)
        cap_feats[torch.cat(cap_inner_pad_mask)] = self.cap_pad_token.type_as(cap_feats)
        cap_feats = list(cap_feats.split(cap_item_seqlens, dim=0))
        cap_freqs_cis = list(
            self.rope_embedder(torch.cat(cap_pos_ids, dim=0)).split([len(_) for _ in cap_pos_ids], dim=0)
        )

        cap_feats = pad_sequence(cap_feats, batch_first=True, padding_value=0.0)
        cap_freqs_cis = pad_sequence(cap_freqs_cis, batch_first=True, padding_value=0.0)
        cap_freqs_cis = cap_freqs_cis[:, : cap_feats.shape[1]]  # same for dynamo compatibility

        cap_attn_mask = torch.zeros((bsz, cap_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(cap_item_seqlens):
            cap_attn_mask[i, :seq_len] = 1

        for layer in self.context_refiner:
            cap_feats = layer(cap_feats, cap_attn_mask, cap_freqs_cis)
        return cap_feats, cap_freqs_cis, cap_item_seqlens

    def patchify_and_embed(
        self,
        all_image: List[torch.Tensor],
        all_cap_feats: List[torch.Tensor],
        patch_size: int,
        f_patch_size: int,
    ):
        pH = pW = patch_size
        pF = f_patch_size
        device = all_image[0].device

        all_image_out = []
        all_image_size = []
        all_image_pos_ids = []
        all_image_pad_mask = []
        all_cap_pos_ids = []
        all_cap_pad_mask = []
        all_cap_feats_out = []

        for _, (image, cap_feat) in enumerate(zip(all_image, all_cap_feats)):
            cap_padded_feat, cap_padded_pos_ids, cap_pad_mask = self._pad_caption(cap_feat, device)
            cap_ori_len = len(cap_feat)
            cap_padding_len = len(cap_padded_feat) - cap_ori_len
            all_cap_pos_ids.append(cap_padded_pos_ids)
            all_cap_pad_mask.append(cap_pad_mask)
            all_cap_feats_out.append(cap_padded_feat)

            C, F, H, W = image.size()
            all_image_size.append((F, H, W))
            F_tokens, H_tokens, W_tokens = F // pF, H // pH, W // pW

            image = image.view(C, F_tokens, pF, H_tokens, pH, W_tokens, pW)
            image = image.permute(1, 3, 5, 2, 4, 6, 0).reshape(F_tokens * H_tokens * W_tokens, pF * pH * pW * C)

            image_ori_len = len(image)
            image_padding_len = (-image_ori_len) % SEQ_MULTI_OF

            image_ori_pos_ids = self.create_coordinate_grid(
                size=(F_tokens, H_tokens, W_tokens),
                start=(cap_ori_len + cap_padding_len + 1, 0, 0),
                device=device,
            ).flatten(0, 2)
            image_padded_pos_ids = torch.cat(
                [
                    image_ori_pos_ids,
                    self.create_coordinate_grid(size=(1, 1, 1), start=(0, 0, 0), device=device)
                    .flatten(0, 2)
                    .repeat(image_padding_len, 1),
                ],
                dim=0,
            )
            all_image_pos_ids.append(image_padded_pos_ids if image_padding_len > 0 else image_ori_pos_ids)
            # pad mask
            image_pad_mask = torch.cat(
                [
                    torch.zeros((image_ori_len,), dtype=torch.bool, device=device),
                    torch.ones((image_padding_len,), dtype=torch.bool, device=device),
                ],
                dim=0,
            )
            all_image_pad_mask.append(
                image_pad_mask
                if image_padding_len > 0
                else torch.zeros((image_ori_len,), dtype=torch.bool, device=device)
            )
            # padded feature
            image_padded_feat = torch.cat(
                [image, image[-1:].repeat(image_padding_len, 1)],
                dim=0,
            )
            all_image_out.append(image_padded_feat if image_padding_len > 0 else image)

        return (
            all_image_out,
            all_cap_feats_out,
            all_image_size,
            all_image_pos_ids,
            all_cap_pos_ids,
            all_image_pad_mask,
            all_cap_pad_mask,
        )

    def forward(
        self,
        x: List[torch.Tensor],
        t,
        cap_feats: List[torch.Tensor],
        patch_size=2,
        f_patch_size=1,
        alignment_sigma=None,
        alignment_noise=None,
    ):
        assert patch_size in self.all_patch_size
        assert f_patch_size in self.all_f_patch_size

        pair = getattr(self, "vae_latent_bridge", None)
        if pair is not None:
            sigma = 1 - t if alignment_sigma is None else alignment_sigma
            if alignment_noise is not None and len(alignment_noise) != len(x):
                raise ValueError("Z-Image alignment noise batch differs")
            alignment_x_t = x
            x = [pair.flow_state(image.unsqueeze(0), sigma[i:i+1],
                 noise=None if alignment_noise is None else alignment_noise[i].unsqueeze(0)).squeeze(0)
                 for i, image in enumerate(x)]

        rewiring = getattr(self, "_residual_unet_spec", None)
        if rewiring is not None:
            from core.models.zimage_residual_unet import validate_forward
            validate_forward(self, rewiring, x, patch_size, f_patch_size)
        routed = getattr(self, "_zimage_negative_attention", None)
        if routed is not None:
            routed.validate(self)

        bsz = len(x)
        device = x[0].device
        t = t * self.t_scale
        t = self.t_embedder(t)

        (
            x,
            cap_feats,
            x_size,
            x_pos_ids,
            cap_pos_ids,
            x_inner_pad_mask,
            cap_inner_pad_mask,
        ) = self.patchify_and_embed(x, cap_feats, patch_size, f_patch_size)

        x_item_seqlens = [len(_) for _ in x]
        assert all(_ % SEQ_MULTI_OF == 0 for _ in x_item_seqlens)
        x_max_item_seqlen = max(x_item_seqlens)

        x = torch.cat(x, dim=0)
        x = self.all_x_embedder[f"{patch_size}-{f_patch_size}"](x)

        adaln_input = t.type_as(x)
        x[torch.cat(x_inner_pad_mask)] = self.x_pad_token.type_as(x)
        x = list(x.split(x_item_seqlens, dim=0))
        x_freqs_cis = list(self.rope_embedder(torch.cat(x_pos_ids, dim=0)).split([len(_) for _ in x_pos_ids], dim=0))

        x = pad_sequence(x, batch_first=True, padding_value=0.0)
        x_freqs_cis = pad_sequence(x_freqs_cis, batch_first=True, padding_value=0.0)
        # Clarify the length matches to satisfy Dynamo due to "Symbolic Shape Inference" to avoid compilation errors
        x_freqs_cis = x_freqs_cis[:, : x.shape[1]]

        x_attn_mask = torch.zeros((bsz, x_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(x_item_seqlens):
            x_attn_mask[i, :seq_len] = 1

        for layer in self.noise_refiner:
            x = layer(x, x_attn_mask, x_freqs_cis, adaln_input)

        cap_feats, cap_freqs_cis, cap_item_seqlens = self._refine_captions(
            cap_feats, cap_pos_ids, cap_inner_pad_mask, bsz, device)

        if routed is None:
            unified = []
            unified_freqs_cis = []
            for i in range(bsz):
                x_len = x_item_seqlens[i]
                cap_len = cap_item_seqlens[i]
                unified.append(torch.cat([x[i][:x_len], cap_feats[i][:cap_len]]))
                unified_freqs_cis.append(torch.cat([x_freqs_cis[i][:x_len], cap_freqs_cis[i][:cap_len]]))
            unified_item_seqlens = [a + b for a, b in zip(cap_item_seqlens, x_item_seqlens)]
        else:
            # [image ; positive ; negative ; empty] per row; also stamps the joint layers.
            unified, unified_freqs_cis, unified_item_seqlens = routed.pack(
                self, x, x_freqs_cis, x_item_seqlens, x_inner_pad_mask,
                cap_feats, cap_freqs_cis, cap_item_seqlens, device)
        assert unified_item_seqlens == [len(_) for _ in unified]
        unified_max_item_seqlen = max(unified_item_seqlens)

        unified = pad_sequence(unified, batch_first=True, padding_value=0.0)
        unified_freqs_cis = pad_sequence(unified_freqs_cis, batch_first=True, padding_value=0.0)
        unified_attn_mask = torch.zeros((bsz, unified_max_item_seqlen), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(unified_item_seqlens):
            unified_attn_mask[i, :seq_len] = 1

        # NAG (Normalized Attention Guidance): install the per-forward context on the
        # ZImageAttention class ONLY for the main joint layers (where image + caption tokens
        # attend together). The refiners above are pure-image / pure-caption and must not be
        # touched. image_len is x_item_seqlens[0]: the image tokens are the PREFIX of each
        # unified row and are identical across all groups (same latents), so a single value
        # applies. _nag_request is set by the Z-Image denoising loop only while NAG is active.
        nag_request = getattr(self, "_nag_request", None)
        nag_installed = False
        if nag_request is not None:
            try:
                from core.inference.nag_zimage import NAGContext
                ZImageAttention._nag_ctx = NAGContext(
                    group_size=nag_request["group_size"],
                    has_cfg=nag_request["has_cfg"],
                    image_len=x_item_seqlens[0],
                    scale=nag_request["scale"],
                    tau=nag_request["tau"],
                    alpha=nag_request["alpha"],
                )
                nag_installed = True
            except Exception as _nag_e:
                print(f"[Z-Image NAG] Failed to install NAG context: {_nag_e}")
                ZImageAttention._nag_ctx = None

        # NegPip (signed-value attention): install the per-forward context on ZImageAttention
        # only for the joint layers. weight_rows is aligned to the caption batch order (same as
        # cap_feats / the prompt_embeds list the denoising loop built). image_len is the image
        # (prefix) length shared by every row. OFF by default (_negpip_request is None).
        negpip_request = getattr(self, "_negpip_request", None)
        if routed is not None:
            negpip_request = routed.negpip_request(negpip_request, cap_item_seqlens)
        negpip_installed = False
        if negpip_request is not None:
            try:
                from core.inference.negpip_zimage import NegPipContext
                ZImageAttention._negpip_ctx = NegPipContext(
                    weight_rows=negpip_request["weight_rows"],
                    image_len=x_item_seqlens[0],
                )
                negpip_installed = True
            except Exception as _np_e:
                print(f"[Z-Image NegPip] Failed to install NegPip context: {_np_e}")
                ZImageAttention._negpip_ctx = None

        # Reference-style KV injection (training-free): install the per-forward
        # StyleContext (set externally by the Z-Image denoising loop's ``_zimage_style_step``,
        # ``None`` by default -> byte-identical) onto every main joint-layer attention module and
        # its static ``block_idx``, and record this forward's image-token range. Image tokens are
        # the PREFIX of the unified [image; caption] row (x_item_seqlens[0] long, identical across
        # all groups since they all share the same image size), same as NAG/NegPip's "image_len"
        # above. Only ``self.layers`` (joint image+caption attention) are touched -- the
        # noise_refiner/context_refiner run BEFORE the unified sequence exists and are pure-image /
        # pure-caption respectively, so a joint self-attention KV swap does not apply to them (same
        # exclusion Krea2Attention applies to its text-fusion blocks). Mutually exclusive with
        # FBCache at the generation level (enforced by the pipeline, not here) since a cache hit
        # would skip layers[1:] and desync the per-block style store.
        style_ctx = getattr(self, "_style_ctx", None)
        if style_ctx is not None:
            style_ctx.img_start = 0
            style_ctx.img_end = x_item_seqlens[0]
            style_ctx.config.resolve_default_block_range(len(self.layers))
            for idx, layer in enumerate(self.layers):
                layer.attention.block_idx = idx
                layer.attention._style_ctx = style_ctx

        # First Block Cache (FBCache): OFF by default (_fbcache is None -> byte-identical).
        # When a FirstBlockCache is attached by the Z-Image denoising loop, run only the first
        # joint layer, take its residual as the indicator, and either reuse the cached full
        # residual (skip layers[1:]) or run them and refresh the cache. The indicator and cache
        # both use the FULL unified [image; caption] hidden state (both streams evolve), which is
        # correct and shape-stable across steps within a generation (same image size + captions).
        # Mutually exclusive with Spectrum and Block Swap (guarded in the pipeline), so this branch
        # never runs alongside _block_offloader.
        fbcache = getattr(self, "_fbcache", None)
        if rewiring is not None:
            from core.models.zimage_residual_unet import run_rewired_zimage
            unified = run_rewired_zimage(self, unified, adaln_input, unified_freqs_cis,
                unified_attn_mask, x_size, x_pos_ids, patch_size, rewiring)
        elif fbcache is not None:
            fbcache_step = getattr(self, "_fbcache_step", 0)
            original = unified
            first_out = self.layers[0](unified, unified_attn_mask, unified_freqs_cis, adaln_input)
            indicator = first_out - original
            if fbcache.use_cache(indicator, fbcache_step):
                # Cache hit: reuse the full-transformer residual, skip layers[1:].
                unified = original + fbcache.get()
            else:
                # Cache miss: run remaining layers from first_out, refresh the cached residual.
                unified = first_out
                for layer in self.layers[1:]:
                    unified = layer(unified, unified_attn_mask, unified_freqs_cis, adaln_input)
                fbcache.store(unified - original)
        else:
            for layer_idx, layer in enumerate(self.layers):
                # Block Swap integration: wait for block transfer before execution
                if hasattr(self, '_block_offloader') and self._block_offloader is not None:
                    self._block_offloader.wait_for_block(layer_idx)

                if self.gradient_checkpointing and self.training:
                    # Use gradient checkpointing: recompute activations during backward pass
                    unified = torch.utils.checkpoint.checkpoint(
                        layer,
                        unified,
                        unified_attn_mask,
                        unified_freqs_cis,
                        adaln_input,
                        use_reentrant=False
                    )
                else:
                    unified = layer(unified, unified_attn_mask, unified_freqs_cis, adaln_input)

                # Block Swap integration: submit next block transfer after execution
                if hasattr(self, '_block_offloader') and self._block_offloader is not None:
                    self._block_offloader.submit_move_blocks_forward(layer_idx)

        # Clear the NAG context so it never leaks into a subsequent non-NAG forward.
        if nag_installed:
            ZImageAttention._nag_ctx = None
        # Clear the NegPip context so it never leaks into a subsequent non-NegPip forward.
        if negpip_installed:
            ZImageAttention._negpip_ctx = None
        # Clear the style context (and its per-block stamping) so it never leaks into a
        # subsequent non-style forward -- mirrors ``Krea2Transformer2DModel._stamp_style_context``
        # being re-called with ``ctx=None`` for a disarmed generation.
        if style_ctx is not None:
            for layer in self.layers:
                layer.attention._style_ctx = None
                layer.attention.block_idx = None
        if routed is not None:
            routed.release(self)

        unified = self.all_final_layer[f"{patch_size}-{f_patch_size}"](unified, adaln_input)
        unified = list(unified.unbind(dim=0))
        x = self.unpatchify(unified, x_size, patch_size, f_patch_size)

        if pair is not None:
            x = [pair.flow_velocity(image.unsqueeze(0), convention="x0_minus_eps",
                 noise=None if alignment_noise is None else alignment_noise[i].unsqueeze(0),
                 x_t=alignment_x_t[i].unsqueeze(0),sigma=sigma[i:i+1]).squeeze(0)
                 for i, image in enumerate(x)]
        return x, {}
