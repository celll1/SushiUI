"""Tile-complete Anima partition coupling via a fixed-size SNR-matched global pass."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from api.param_defaults import TRAINING_DEFAULTS
from core.training.partition import PartitionBox

NAME = "anima_global_kv"
METADATA_KEY = "sushi.anima.partition_global_kv"
ALGORITHM = "global_kv_v1"
DEFAULT_ANCHOR_BLOCKS = (3, 6, 11, 16, 21, 24)
DEFAULT_KV_BLOCKS = (6, 8, 10, 12, 14, 16, 18, 20, 21)


def resolve_global_grid(full_h: int, full_w: int, max_tokens: int) -> Tuple[int, int]:
    """Choose an aspect-preserving even patch grid (H_g, W_g) with H_g * W_g <= max_tokens."""
    if full_h < 4 or full_w < 4 or full_h % 2 or full_w % 2:
        raise ValueError(f"Anima Global-KV requires an even patch canvas >= 4x4, got {full_h}x{full_w}")
    if max_tokens < 16:
        raise ValueError("Anima Global-KV max_tokens must be at least 16")
    if full_h * full_w <= max_tokens:
        return full_h, full_w
    scale = math.sqrt(max_tokens / float(full_h * full_w))
    g_h = max(4, min(full_h, int(round(full_h * scale / 2.0)) * 2))
    g_w = max(4, min(full_w, int(round(full_w * scale / 2.0)) * 2))
    while g_h * g_w > max_tokens and max(g_h, g_w) > 4:
        if g_h >= g_w and g_h > 4:
            g_h -= 2
        elif g_w > 4:
            g_w -= 2
        else:
            break
    return g_h, g_w


def _axis_area_noise_factor(src_len: int, dst_len: int) -> float:
    """Exact RMS noise attenuation of 1D area downsampling from src_len to dst_len."""
    if dst_len >= src_len:
        return 1.0
    if src_len % dst_len == 0:
        return 1.0 / math.sqrt(src_len / dst_len)
    # Match PyTorch adaptive_avg_pool1d / interpolate(mode='area') bin bounds.
    var_sum = 0.0
    for i in range(dst_len):
        start = (i * src_len) // dst_len
        end = ((i + 1) * src_len + dst_len - 1) // dst_len
        count = max(1, end - start)
        var_sum += 1.0 / count
    return math.sqrt(var_sum / dst_len)


def snr_matched_downsample(
    x_t: torch.Tensor,
    sigma: torch.Tensor,
    g_h_patch: int,
    g_w_patch: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Area-downsample noisy latents while preserving unit-variance Flow-Matching SNR."""
    if x_t.ndim != 5 or x_t.shape[2] != 1:
        raise ValueError("Anima Global-KV requires [B, C, 1, H, W] image latents")
    h_lat, w_lat = x_t.shape[-2], x_t.shape[-1]
    target_h, target_w = g_h_patch * 2, g_w_patch * 2
    if (h_lat, w_lat) == (target_h, target_w):
        return x_t, sigma
    pooled = F.interpolate(x_t[:, :, 0].float(), size=(target_h, target_w), mode="area").unsqueeze(2)
    rho = _axis_area_noise_factor(h_lat, target_h) * _axis_area_noise_factor(w_lat, target_w)
    s_flat = sigma.float().reshape(-1)
    s_view = s_flat.reshape(-1, 1, 1, 1, 1)
    denom = ((1.0 - s_view) + s_view * rho).clamp_min(1e-6)
    x_global = (pooled / denom).to(x_t.dtype)
    sigma_global = ((s_flat * rho) / denom.reshape(-1)).to(sigma.dtype)
    if sigma.ndim == 2:
        sigma_global = sigma_global.unsqueeze(1)
    return x_global, sigma_global


def pooled_full_canvas_rope(
    embedder,
    full_h: int,
    full_w: int,
    g_h: int,
    g_w: int,
    device: torch.device,
) -> torch.Tensor:
    """Continuous pooled center RoPE in full-canvas patch coordinates [0..full_h-1, 0..full_w-1]."""
    h_theta = 10000.0 * embedder.h_ntk_factor
    w_theta = 10000.0 * embedder.w_ntk_factor
    t_theta = 10000.0 * embedder.t_ntk_factor
    h_freqs = 1.0 / (h_theta ** embedder.dim_spatial_range.to(device))
    w_freqs = 1.0 / (w_theta ** embedder.dim_spatial_range.to(device))
    t_freqs = 1.0 / (t_theta ** embedder.dim_temporal_range.to(device))

    pos_h = (torch.arange(g_h, device=device, dtype=torch.float32) + 0.5) * (full_h / float(g_h)) - 0.5
    pos_w = (torch.arange(g_w, device=device, dtype=torch.float32) + 0.5) * (full_w / float(g_w)) - 0.5
    pos_t = torch.zeros(1, device=device, dtype=torch.float32)

    half_h = torch.outer(pos_h, h_freqs)
    half_w = torch.outer(pos_w, w_freqs)
    half_t = torch.outer(pos_t, t_freqs)

    em = torch.cat(
        [
            half_t[:, None, None, :].expand(1, g_h, g_w, -1),
            half_h[None, :, None, :].expand(1, g_h, g_w, -1),
            half_w[None, None, :, :].expand(1, g_h, g_w, -1),
        ] * 2,
        dim=-1,
    )
    return em.reshape(g_h * g_w, 1, 1, -1).float()


def align_global_slice(
    g_bchw: torch.Tensor,
    box: PartitionBox,
    full_h: int,
    full_w: int,
    out_h: int,
    out_w: int,
) -> torch.Tensor:
    """Sub-pixel bilinear crop of full-canvas global feature map to a tile box."""
    device = g_bchw.device
    ys = ((torch.arange(out_h, device=device, dtype=torch.float32) + 0.5) / out_h) * box.height + box.top
    xs = ((torch.arange(out_w, device=device, dtype=torch.float32) + 0.5) / out_w) * box.width + box.left
    ny = (ys / float(full_h)) * 2.0 - 1.0
    nx = (xs / float(full_w)) * 2.0 - 1.0
    gy, gx = torch.meshgrid(ny, nx, indexing="ij")
    grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(g_bchw.shape[0], -1, -1, -1)
    return F.grid_sample(g_bchw.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)


class SpatialGlobalAnchor(nn.Module):
    """Timestep-gated dual-stream low-frequency spatial anchor from global pass into a tile.

    Zero-initialized at step 0 (exact identity) with immediate non-zero step-1
    gradients on both static and AdaLN timestep-conditioned gates, plus a
    dual-stream FiLM bottleneck that bridges ``sigma_global <-> sigma`` mismatch.
    """

    def __init__(self, hidden_dim: int, rank: int, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rank = rank
        time_dim = min(32, rank)
        self.norm_g = nn.Parameter(torch.ones(hidden_dim, dtype=dtype))
        self.norm_l = nn.Parameter(torch.ones(hidden_dim, dtype=dtype))
        self.down_g = nn.Conv2d(hidden_dim, rank, 1, bias=False, dtype=dtype)
        self.down_l = nn.Conv2d(hidden_dim, rank, 1, bias=False, dtype=dtype)
        self.spatial = nn.Conv2d(rank, rank, 3, padding=1, bias=False, dtype=dtype)
        self.up = nn.Conv2d(rank, hidden_dim, 1, bias=False, dtype=dtype)
        self.time_in = nn.Linear(hidden_dim, time_dim, bias=False, dtype=dtype)
        self.time_film = nn.Linear(time_dim, 2 * rank, bias=False, dtype=dtype)
        self.time_direct = nn.Linear(time_dim, hidden_dim, bias=False, dtype=dtype)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.time_film.weight)
        nn.init.zeros_(self.time_direct.weight)
        self.direct_gate = nn.Parameter(torch.zeros(hidden_dim, dtype=dtype))

    def forward(
        self,
        x_tile: torch.Tensor,
        g_bchw: torch.Tensor,
        box: PartitionBox,
        full_h: int,
        full_w: int,
        emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, h_t, w_t, d = x_tile.shape
        if t != 1 or d != self.hidden_dim:
            raise ValueError("SpatialGlobalAnchor requires singleton-frame [B, 1, H, W, D] features")
        tile_bchw = x_tile[:, 0].permute(0, 3, 1, 2).float()
        g_aligned = align_global_slice(g_bchw, box, full_h, full_w, h_t, w_t)
        gh_t = max(1, min(h_t, int(round(g_bchw.shape[-2] * (box.height / float(full_h))))))
        gw_t = max(1, min(w_t, int(round(g_bchw.shape[-1] * (box.width / float(full_w))))))
        low_tile = F.interpolate(
            F.interpolate(tile_bchw, size=(gh_t, gw_t), mode="area"),
            size=(h_t, w_t), mode="bilinear", align_corners=False,
        )
        delta = g_aligned - low_tile

        compute_dtype = (
            torch.get_autocast_dtype(x_tile.device.type)
            if torch.is_autocast_enabled(x_tile.device.type)
            else self.down_g.weight.dtype
        )
        t_hidden = None
        if emb is not None:
            e_in = emb[:, 0].to(compute_dtype if torch.is_autocast_enabled(x_tile.device.type) else self.time_in.weight.dtype)
            t_hidden = F.silu(self.time_in(F.silu(e_in)))
            gate_logits = self.direct_gate.float()[None, :] + self.time_direct(t_hidden).float()
        else:
            gate_logits = self.direct_gate.float()[None, :].expand(b, -1)
        direct = torch.tanh(gate_logits)[:, :, None, None] * delta

        g_c = g_aligned.to(compute_dtype)
        l_c = low_tile.to(compute_dtype)
        normed_g = F.rms_norm(
            g_c.movedim(1, -1), (self.hidden_dim,), self.norm_g.to(compute_dtype), 1e-6
        ).movedim(-1, 1)
        normed_l = F.rms_norm(
            l_c.movedim(1, -1), (self.hidden_dim,), self.norm_l.to(compute_dtype), 1e-6
        ).movedim(-1, 1)
        if not torch.is_autocast_enabled(x_tile.device.type):
            normed_g = normed_g.to(self.down_g.weight.dtype)
            normed_l = normed_l.to(self.down_l.weight.dtype)
        h = self.down_g(normed_g) + self.down_l(normed_l)
        if t_hidden is not None:
            scale, shift = self.time_film(t_hidden).chunk(2, dim=-1)
            h = h * (1.0 + scale.to(h.dtype)[:, :, None, None]) + shift.to(h.dtype)[:, :, None, None]
        refined = self.up(F.silu(self.spatial(h)))
        out = tile_bchw + direct + refined.float()
        return out.permute(0, 2, 3, 1).unsqueeze(1).to(x_tile.dtype)


class DecoupledGlobalKV(nn.Module):
    """Per-head timestep-gated FlashAttention branch over global-pass KV with full-canvas RoPE."""

    def __init__(self, hidden_dim: int, num_heads: int, rank: int, dtype: torch.dtype = torch.float32):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.rank = rank
        self.norm_weight = nn.Parameter(torch.ones(hidden_dim, dtype=dtype))
        self.k_down = nn.Linear(hidden_dim, rank, bias=False, dtype=dtype)
        self.k_up = nn.Linear(rank, hidden_dim, bias=False, dtype=dtype)
        self.v_down = nn.Linear(hidden_dim, rank, bias=False, dtype=dtype)
        self.v_up = nn.Linear(rank, hidden_dim, bias=False, dtype=dtype)
        self.time_gate = nn.Linear(hidden_dim, num_heads, bias=False, dtype=dtype)
        nn.init.zeros_(self.k_up.weight)
        nn.init.zeros_(self.v_up.weight)
        nn.init.zeros_(self.time_gate.weight)
        self.head_gate = nn.Parameter(torch.zeros(num_heads, dtype=dtype))

    def forward(
        self,
        q_tile: torch.Tensor,
        g_hidden: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        g_rope: torch.Tensor,
        attn_params,
        qkv_format: str,
        emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from .anima_models import apply_rotary_pos_emb
        from . import anima_attention as attention

        b, l_g, _ = g_hidden.shape
        compute_dtype = (
            torch.get_autocast_dtype(q_tile.device.type)
            if torch.is_autocast_enabled(q_tile.device.type)
            else self.k_down.weight.dtype
        )
        g_c = g_hidden.to(compute_dtype)
        normed = F.rms_norm(g_c, (self.hidden_dim,), self.norm_weight.to(compute_dtype), 1e-6)
        if not torch.is_autocast_enabled(q_tile.device.type):
            normed = normed.to(self.k_down.weight.dtype)
        dk = self.k_up(self.k_down(normed)).view(b, l_g, self.num_heads, self.head_dim)
        dv = self.v_up(self.v_down(normed)).view(b, l_g, self.num_heads, self.head_dim)

        k_g = apply_rotary_pos_emb(
            (k_raw.to(dk.dtype) + dk), g_rope.to(q_tile.device), tensor_format=qkv_format
        )
        v_g = v_raw.to(dv.dtype) + dv
        q_use = q_tile
        if q_use.dtype != v_g.dtype:
            q_use = q_use.to(v_g.dtype)
        if k_g.dtype != v_g.dtype:
            k_g = k_g.to(v_g.dtype)
        g_out = attention.attention([q_use, k_g, v_g], attn_params=attn_params, sparse_spatial=False)
        if emb is not None:
            e_in = emb[:, 0].to(compute_dtype if torch.is_autocast_enabled(q_tile.device.type) else self.time_gate.weight.dtype)
            gate_logits = self.head_gate.float()[None, :] + self.time_gate(F.silu(e_in)).float()
        else:
            gate_logits = self.head_gate.float()[None, :].expand(b, -1)
        gate = torch.tanh(gate_logits).to(g_out.dtype)[:, None, :, None]
        return (g_out.view(b, q_tile.shape[1], self.num_heads, self.head_dim) * gate).flatten(2)


class AnimaGlobalKVCoupling(nn.Module):
    """Dual-pathway coupling (SpatialGlobalAnchor + DecoupledGlobalKV) for tile-complete Anima."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        *,
        rank: int = 64,
        max_tokens: int = 2304,
        anchor_blocks: Sequence[int] = DEFAULT_ANCHOR_BLOCKS,
        kv_blocks: Sequence[int] = DEFAULT_KV_BLOCKS,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (hidden_dim, num_heads, rank, max_tokens)):
            raise ValueError("Anima Global-KV dimensions must be positive integers")
        if not 16 <= rank <= 512:
            raise ValueError("Anima Global-KV rank must be between 16 and 512")
        if not 256 <= max_tokens <= 4096:
            raise ValueError("Anima Global-KV max_tokens must be between 256 and 4096")
        anchor_tuple = tuple(sorted({int(i) for i in anchor_blocks}))
        kv_tuple = tuple(sorted({int(i) for i in kv_blocks}))
        if not anchor_tuple and not kv_tuple:
            raise ValueError("Anima Global-KV requires at least one anchor or KV block")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.rank = rank
        self.max_tokens = max_tokens
        self.anchor_blocks = anchor_tuple
        self.kv_blocks = kv_tuple
        self.anchors = nn.ModuleDict({
            str(idx): SpatialGlobalAnchor(hidden_dim, rank, dtype=dtype) for idx in anchor_tuple
        })
        self.kvs = nn.ModuleDict({
            str(idx): DecoupledGlobalKV(hidden_dim, num_heads, rank, dtype=dtype) for idx in kv_tuple
        })

    def metadata(self) -> dict:
        return {
            "schema_version": 1,
            "algorithm": ALGORITHM,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "rank": self.rank,
            "max_tokens": self.max_tokens,
            "anchor_blocks": list(self.anchor_blocks),
            "kv_blocks": list(self.kv_blocks),
        }


@dataclass
class GlobalKVCapture:
    """Per-forward capture sink used only during the no_grad global pass."""

    anchor_blocks: frozenset[int]
    kv_blocks: frozenset[int]
    anchors: Dict[int, torch.Tensor]
    kvs: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]]


@dataclass(frozen=True)
class GlobalKVState:
    """Immutable global-pass features shared across all tiles of one batch/step."""

    full_h: int
    full_w: int
    g_h: int
    g_w: int
    anchors: Dict[int, torch.Tensor]
    kvs: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]

    def select_rows(self, rows: torch.Tensor) -> "GlobalKVState":
        idx = rows
        anchors = {k: v[idx] for k, v in self.anchors.items()}
        kvs = {k: (gh[idx], kr[idx], vr[idx], rope) for k, (gh, kr, vr, rope) in self.kvs.items()}
        return GlobalKVState(self.full_h, self.full_w, self.g_h, self.g_w, anchors, kvs)


@torch.no_grad()
def capture_global_pass(
    model,
    full_latents: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    *,
    padding_mask: Optional[torch.Tensor] = None,
    target_input_ids: Optional[torch.Tensor] = None,
    target_attention_mask: Optional[torch.Tensor] = None,
    source_attention_mask: Optional[torch.Tensor] = None,
    fps=None,
    alignment_noise: Optional[torch.Tensor] = None,
) -> GlobalKVState:
    """Run one no_grad global pass at fixed max_tokens and capture Anchor + KV tensors."""
    raw = getattr(model, "module", model)
    coupling: Optional[AnimaGlobalKVCoupling] = getattr(raw, NAME, None)
    if coupling is None:
        raise ValueError("capture_global_pass requires an installed anima_global_kv module")
    if full_latents.ndim != 5 or full_latents.shape[2] != 1:
        raise ValueError("Anima Global-KV requires [B, C, 1, H, W] full latents")
    full_h, full_w = full_latents.shape[-2] // 2, full_latents.shape[-1] // 2
    g_h, g_w = resolve_global_grid(full_h, full_w, coupling.max_tokens)
    x_g, t_g = snr_matched_downsample(full_latents, timesteps, g_h, g_w)
    pad_g = None
    if padding_mask is not None:
        pad_g = x_g.new_zeros((x_g.shape[0], 1, g_h * 2, g_w * 2))
    noise_g = None
    if alignment_noise is not None:
        noise_g = F.interpolate(
            alignment_noise[:, :, 0].float(), size=(g_h * 2, g_w * 2), mode="area"
        ).unsqueeze(2).to(alignment_noise.dtype)

    capture = GlobalKVCapture(
        anchor_blocks=frozenset(coupling.anchor_blocks),
        kv_blocks=frozenset(coupling.kv_blocks),
        anchors={},
        kvs={},
    )
    saved_style = getattr(raw, "_style_ctx", None)
    raw._style_ctx = None
    was_training = raw.training
    if was_training:
        raw.eval()
    try:
        raw(
            x=x_g,
            timesteps=t_g,
            context=context,
            fps=fps,
            padding_mask=pad_g,
            target_input_ids=target_input_ids,
            target_attention_mask=target_attention_mask,
            source_attention_mask=source_attention_mask,
            alignment_noise=noise_g,
            global_kv_capture=capture,
        )
    finally:
        if was_training:
            raw.train()
        raw._style_ctx = saved_style

    rope_cache: Dict[Tuple[int, int], torch.Tensor] = {}
    kvs_ready: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for idx, (g_hidden, k_raw, v_raw, bh, bw) in capture.kvs.items():
        key = (bh, bw)
        if key not in rope_cache:
            rope_cache[key] = pooled_full_canvas_rope(
                raw.pos_embedder, full_h, full_w, bh, bw, full_latents.device
            )
        kvs_ready[idx] = (g_hidden, k_raw, v_raw, rope_cache[key])
    return GlobalKVState(full_h, full_w, g_h, g_w, capture.anchors, kvs_ready)


def validate_declaration(value) -> dict:
    if isinstance(value, str):
        value = json.loads(value)
    required = {
        "schema_version", "algorithm", "hidden_dim", "num_heads",
        "rank", "max_tokens", "anchor_blocks", "kv_blocks",
    }
    if (
        not isinstance(value, dict)
        or set(value) != required
        or type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or value["algorithm"] != ALGORITHM
        or any(type(value[k]) is not int or value[k] < 1 for k in ("hidden_dim", "num_heads", "rank", "max_tokens"))
        or not 16 <= value["rank"] <= 512
        or not 256 <= value["max_tokens"] <= 4096
        or not isinstance(value["anchor_blocks"], list)
        or not isinstance(value["kv_blocks"], list)
        or any(type(i) is not int or i < 0 for i in (*value["anchor_blocks"], *value["kv_blocks"]))
    ):
        raise ValueError("Invalid Anima Global-KV architecture declaration")
    return dict(value)


def install(model, declaration, *, dtype: Optional[torch.dtype] = None) -> Optional[AnimaGlobalKVCoupling]:
    if declaration is None:
        return None
    decl = validate_declaration(declaration)
    if model.model_channels != decl["hidden_dim"] or model.num_heads != decl["num_heads"]:
        raise ValueError("Anima Global-KV declaration conflicts with transformer width or heads")
    if model.patch_spatial != 2 or model.patch_temporal != 1:
        raise ValueError("Anima Global-KV requires native image patch geometry")
    num_blocks = len(model.blocks)
    if any(i >= num_blocks for i in (*decl["anchor_blocks"], *decl["kv_blocks"])):
        raise ValueError("Anima Global-KV block index exceeds transformer depth")
    if any(getattr(model, k, None) is not None for k in ("vae_latent_bridge", "token_lift_io", "latent_detail_refiner")):
        raise ValueError("Anima Global-KV currently requires native codec IO without a local refiner")
    ref_param = next(model.parameters())
    module = AnimaGlobalKVCoupling(
        decl["hidden_dim"],
        decl["num_heads"],
        rank=decl["rank"],
        max_tokens=decl["max_tokens"],
        anchor_blocks=decl["anchor_blocks"],
        kv_blocks=decl["kv_blocks"],
        dtype=dtype or ref_param.dtype,
    ).to(device=ref_param.device)
    model.add_module(NAME, module)
    return module


def metadata(model) -> dict:
    module = getattr(model, NAME, None)
    if module is None:
        return {}
    return {METADATA_KEY: json.dumps(module.metadata(), sort_keys=True, separators=(",", ":"))}


def validate_loaded(model, missing, unexpected) -> None:
    prefix = NAME + "."
    if any(key.startswith(prefix) for key in (*missing, *unexpected)):
        raise ValueError("Anima Global-KV declared weights are missing or unexpected")
    module = getattr(model, NAME, None)
    if module is not None and any(not p.is_meta and not torch.isfinite(p).all() for p in module.parameters()):
        raise ValueError("Anima Global-KV weights must be finite")


def validate_request(config: dict, *, method: Optional[str] = None) -> None:
    mode = config.get("anima_partition_execution", TRAINING_DEFAULTS["anima_partition_execution"])
    rank = config.get("anima_global_kv_rank", TRAINING_DEFAULTS["anima_global_kv_rank"])
    max_tokens = config.get("anima_global_kv_max_tokens", TRAINING_DEFAULTS["anima_global_kv_max_tokens"])
    lr_factor = config.get("anima_global_kv_lr_factor", TRAINING_DEFAULTS["anima_global_kv_lr_factor"])
    decay_steps = config.get("anima_global_kv_lr_decay_steps", TRAINING_DEFAULTS["anima_global_kv_lr_decay_steps"])
    if type(rank) is not int or not 16 <= rank <= 512:
        raise ValueError("anima_global_kv_rank must be an integer between 16 and 512")
    if type(max_tokens) is not int or not 256 <= max_tokens <= 4096:
        raise ValueError("anima_global_kv_max_tokens must be an integer between 256 and 4096")
    if isinstance(lr_factor, bool) or not isinstance(lr_factor, (int, float)) or not math.isfinite(lr_factor) or not 0 < lr_factor <= 10000:
        raise ValueError("anima_global_kv_lr_factor must be a finite number in (0, 10000]")
    if type(decay_steps) is not int or not 0 <= decay_steps <= 1000000:
        raise ValueError("anima_global_kv_lr_decay_steps must be an integer between 0 and 1000000")
    hold = config.get("anima_global_kv_hold_steps", TRAINING_DEFAULTS["anima_global_kv_hold_steps"])
    if type(hold) is not int or not 0 <= hold <= 1000000:
        raise ValueError("anima_global_kv_hold_steps must be an integer between 0 and 1000000")
    if mode != "global_kv":
        if hold:
            raise ValueError("anima_global_kv_hold_steps requires global_kv partition execution")
        return
    if hold and config.get("train_text_encoder", TRAINING_DEFAULTS["train_text_encoder"]):
        raise ValueError("The Anima Global-KV backbone hold requires a frozen text encoder")
    if hold and config.get("num_optimizer_groups", TRAINING_DEFAULTS["num_optimizer_groups"]):
        raise ValueError("The Anima Global-KV backbone hold requires ordinary optimizer updates (num_optimizer_groups 0)")
    from .partition_training import config_value
    if (
        (method is not None and method != "full_finetune")
        or not config_value(config, "training_enabled")
        or not config.get("train_unet", TRAINING_DEFAULTS["train_unet"])
    ):
        raise ValueError("Anima Global-KV requires Full partition training and train_unet")
    if config.get("anima_partition_position_enabled", TRAINING_DEFAULTS["anima_partition_position_enabled"]):
        raise ValueError("Anima Global-KV uses full-canvas RoPE; disable legacy learned position branch")


def configure_training(model, config: dict) -> Optional[AnimaGlobalKVCoupling]:
    mode = config.get("anima_partition_execution", TRAINING_DEFAULTS["anima_partition_execution"])
    existing = getattr(model, NAME, None)
    if mode != "global_kv":
        if mode == "stagewise" and existing is not None:
            # Stagewise checkpoints carry no coupling; the last Global-KV checkpoint keeps it.
            delattr(model, NAME)
            return None
        return existing
    rank = int(config.get("anima_global_kv_rank", TRAINING_DEFAULTS["anima_global_kv_rank"]))
    max_tokens = int(config.get("anima_global_kv_max_tokens", TRAINING_DEFAULTS["anima_global_kv_max_tokens"]))
    # Transitioning from a stagewise checkpoint clears the stagewise tag while preserving weights/moments.
    if getattr(model, "_anima_stagewise", None) is not None:
        delattr(model, "_anima_stagewise")
    if existing is not None:
        if (existing.rank, existing.max_tokens) != (rank, max_tokens):
            raise ValueError("Changing a restored Anima Global-KV rank or max_tokens requires a fresh base")
        return existing
    num_blocks = len(model.blocks)
    declaration = {
        "schema_version": 1,
        "algorithm": ALGORITHM,
        "hidden_dim": model.model_channels,
        "num_heads": model.num_heads,
        "rank": rank,
        "max_tokens": max_tokens,
        "anchor_blocks": [i for i in DEFAULT_ANCHOR_BLOCKS if i < num_blocks],
        "kv_blocks": [i for i in DEFAULT_KV_BLOCKS if i < num_blocks],
    }
    return install(model, declaration)


GATE_SIGMAS = tuple((index + 0.5) / 10 for index in range(10))


def hold_steps(config: dict) -> int:
    return int(config.get("anima_global_kv_hold_steps", TRAINING_DEFAULTS["anima_global_kv_hold_steps"]))


def _coupling_groups(optimizer, coupling):
    owned = {id(p) for p in coupling.parameters()}
    groups = [g for g in optimizer.param_groups if g["params"] and all(id(p) in owned for p in g["params"])]
    if sum(len(g["params"]) for g in groups) != len(owned):
        raise ValueError("Anima Global-KV coupling parameters must form their own optimizer groups")
    return groups


def hold_state(trainer) -> Optional[dict]:
    origin = getattr(trainer, "_anima_global_kv_hold_origin", None)
    return None if origin is None else {"origin": origin}


def restore_hold(trainer, state: Optional[dict]) -> None:
    origin = None if state is None else state.get("origin")
    if origin is not None and (type(origin) is not int or origin < 0):
        raise ValueError("Invalid Anima Global-KV hold state")
    trainer._anima_global_kv_hold_origin = origin


def arm_hold(trainer) -> Optional[int]:
    """Restart the coupling LR convergence at the coupling optimizer age where the hold began.

    Returns the partitioned updates applied since then, or None without an active hold.
    """
    from core.training.lr_schedules import group_optimizer_age
    transformer = getattr(trainer, "transformer", None)
    coupling = getattr(getattr(transformer, "module", transformer), NAME, None)
    optimizer = getattr(trainer, "optimizer", None)
    if coupling is None or optimizer is None:
        return None
    if not hold_steps(trainer.config):
        # A positional optimizer restore brings back a saved hold's group keys.
        for group in optimizer.param_groups:
            group.pop("lr_converge_origin", None)
            group.pop("lr_converge_rearm_steps", None)
        return None
    groups = _coupling_groups(optimizer, coupling)
    age = max(group_optimizer_age(optimizer, group) for group in groups)
    origin = getattr(trainer, "_anima_global_kv_hold_origin", None)
    if origin is None or origin > age:
        # A reset optimizer cannot be older than the hold it belonged to.
        origin = trainer._anima_global_kv_hold_origin = age
    rearm = int(getattr(trainer, "optimizer_warmup_steps", 0) or 0)
    for group in groups:
        group["lr_converge_origin"], group["lr_converge_rearm_steps"] = origin, rearm
    return age - origin


def hold_active(trainer) -> bool:
    elapsed = arm_hold(trainer)
    return elapsed is not None and elapsed < hold_steps(trainer.config)


@contextmanager
def backbone_hold(model, active: bool):
    """Leave only the coupling trainable for one partitioned forward/backward."""
    if not active:
        yield
        return
    owned = {id(p) for p in getattr(model, NAME).parameters()}
    frozen = [p for p in model.parameters() if p.requires_grad and id(p) not in owned]
    for parameter in frozen:
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter in frozen:
            parameter.requires_grad_(True)


@torch.no_grad()
def gate_openness(model) -> Tuple[float, float]:
    """Mean |tanh(gate)| of the anchor and KV pathways over a fixed sigma grid."""
    coupling = getattr(model, NAME)
    weight = next(model.t_embedder.parameters())
    sigma = torch.tensor(GATE_SIGMAS, device=weight.device, dtype=weight.dtype)[:, None]
    emb = F.silu(model.t_embedding_norm(model.t_embedder(sigma)[0])[:, 0].float())
    anchor = [torch.tanh(m.direct_gate.float() + m.time_direct(F.silu(m.time_in(emb.to(m.time_in.weight.dtype)))).float())
              for m in coupling.anchors.values()]
    kv = [torch.tanh(m.head_gate.float() + m.time_gate(emb.to(m.time_gate.weight.dtype)).float())
          for m in coupling.kvs.values()]
    values = [torch.stack([gate.abs().mean() for gate in gates]).mean() if gates else emb.new_zeros(())
              for gates in (anchor, kv)]
    return tuple(torch.stack(values).tolist())
