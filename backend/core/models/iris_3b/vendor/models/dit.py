# Adapted for SushiUI: optional training policies; provenance in UPSTREAM.md.
"""Dual-level pixel-space diffusion transformer, the Iris model.

Level 1 (patch stage): text-conditioned transformer over p x p patch tokens.
Level 2 (pixel stage): shallow per-pixel refinement conditioned on the patch
stage's output tokens (timestep-fused). No VAE anywhere - input and output
are RGB velocities in pixel space.
"""

import inspect
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from core.models.iris_3b.vendor.config import ModelConfig
from core.models.iris_3b.vendor.models import ac
from core.models.iris_3b.vendor.models.blocks.pit import PiTBlock
from core.models.iris_3b.vendor.nn.embeddings import (
    LayerwiseTextEmbedder,
    PatchEmbedder,
    PixelEmbedder,
    TextEmbedder,
    TimestepEmbedder,
    TransformerTextEmbedder,
)
from core.models.iris_3b.vendor.nn.modulation import ModulationBuilder
from core.models.iris_3b.vendor.nn.norms import RMSNorm
from core.models.iris_3b.vendor.nn.rope import rope_1d, rope_2d
from core.models.iris_3b.vendor.registry import BLOCKS


def _caller_site() -> str:
    """Where the current forward() was called from: first frame outside torch
    and this module. Error path only - inspect.stack() is expensive."""
    for frame in inspect.stack()[2:]:
        if f"{os.sep}torch{os.sep}" in frame.filename or frame.filename == __file__:
            continue
        return f"{frame.filename}:{frame.lineno} in {frame.function}()"
    return "<unknown call site>"


@dataclass
class IrisOutput:
    x: torch.Tensor  # predicted velocity, [B, C, H, W]
    # patch tokens captured after the requested 1-based block indices
    features: dict[int, torch.Tensor]


class FinalLayer(nn.Module):
    """Unmodulated head: RMSNorm + zero-initialized Linear."""

    def __init__(self, hidden_size: int, out_dim: int, norm_eps: float = 1e-6):
        super().__init__()
        self.norm = RMSNorm(hidden_size, eps=norm_eps)
        self.linear = nn.Linear(hidden_size, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm(x))


class IrisDiT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        cfg.validate()
        # activation-checkpointing policy, set by the trainer from
        # train.activation_checkpointing / train.ac_selective_every
        self.activation_checkpointing = "none"
        self.ac_selective_every = 2
        p = cfg.patch_size
        dim = cfg.hidden_size

        self.s_embedder = PatchEmbedder(p * p * cfg.in_channels, dim)
        self.t_embedder = TimestepEmbedder(dim, max_period=cfg.timestep_max_period)
        if cfg.text_adapter == "linear":
            self.y_embedder = TextEmbedder(cfg.text_dim, dim, norm_eps=cfg.norm_eps)
        elif cfg.text_adapter == "blocks2":
            self.y_embedder = TransformerTextEmbedder(
                cfg.text_dim,
                dim,
                num_blocks=2,
                num_heads=cfg.num_heads,
                mlp_ratio=cfg.mlp_ratio,
                qkv_bias=cfg.qkv_bias,
                qk_norm=cfg.qk_norm,
                norm_eps=cfg.norm_eps,
                attn_backend=cfg.attn_backend,
            )
        elif cfg.text_adapter == "lap_blocks2":
            self.y_embedder = LayerwiseTextEmbedder(
                cfg.text_dim,
                dim,
                num_layers=cfg.text_lap_num_layers,
                layer_num_heads=cfg.text_lap_num_heads,
                layer_mlp_ratio=cfg.text_lap_mlp_ratio,
                refiner_num_heads=cfg.num_heads,
                refiner_mlp_ratio=cfg.mlp_ratio,
                qkv_bias=cfg.qkv_bias,
                qk_norm=cfg.qk_norm,
                norm_eps=cfg.norm_eps,
                attn_backend=cfg.attn_backend,
            )
        else:
            raise ValueError(
                f"unknown model.text_adapter '{cfg.text_adapter}' (linear | blocks2 | lap_blocks2)"
            )
        # the masked adapter must never run without a mask; see forward()
        self._adapter_needs_mask = cfg.text_adapter != "linear"
        self.y_pos_embedding = (
            nn.Parameter(torch.randn(1, cfg.text_len, dim)) if cfg.text_abs_pos_embed else None
        )

        # Shared modulation cores (``model.modulation`` = shared_*), one per
        # stream, owned here and referenced by every patch block; empty under
        # per_block. A hybrid trunk points its single-stream half at the dual
        # half's image core rather than allocating a third core.
        self.modulation_cores = nn.ModuleDict()
        build_modulation = ModulationBuilder(
            dim,
            mode=cfg.modulation,
            rank=cfg.modulation_rank,
            cores=self.modulation_cores,
            stream_aliases={"shared": "img"} if cfg.dual_depth else None,
        )

        # a hybrid trunk is dual-stream for the first dual_depth blocks, then
        # cfg.block: dual costs 2x the parameters of single at the same FLOPs
        dual_cls, tail_cls = BLOCKS.get("mmdit"), BLOCKS.get(cfg.block)
        # both block families carry the same attention variants, so GQA, the
        # sigmoid content gate and sandwich norm can be measured independently
        # of the stream topology
        block_options = {
            "num_kv_heads": cfg.num_kv_heads,
            "gated_attention": cfg.gated_attention,
            "sandwich_norm": cfg.sandwich_norm,
        }
        final_text_out = cfg.final_block_text == "keep"
        self.blocks = nn.ModuleList(
            [
                (dual_cls if i < cfg.dual_depth else tail_cls)(
                    dim,
                    cfg.num_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    qkv_bias=cfg.qkv_bias,
                    qk_norm=cfg.qk_norm,
                    norm_eps=cfg.norm_eps,
                    attn_backend=cfg.attn_backend,
                    modulation=build_modulation,
                    text_out=final_text_out or i < cfg.depth - 1,
                    **block_options,
                )
                for i in range(cfg.depth)
            ]
        )

        if not cfg.pixel.enabled:
            # patch-only: DiT-style unpatchify head
            self.pixel_embedder = None
            self.pixel_blocks = None
            self.final_layer = FinalLayer(dim, p * p * cfg.in_channels, norm_eps=cfg.norm_eps)
        else:
            self.pixel_embedder = PixelEmbedder(
                cfg.in_channels, cfg.pixel.hidden_size, p, abs_pos_embed=cfg.pixel.abs_pos_embed
            )
            self.pixel_blocks = nn.ModuleList(
                [
                    PiTBlock(
                        cfg.pixel.hidden_size,
                        cond_dim=dim,
                        pixels_per_patch=p * p,
                        attn_hidden_size=cfg.pixel.attn_hidden_size,
                        num_heads=cfg.pixel.num_heads,
                        mlp_ratio=cfg.pixel.mlp_ratio,
                        modulation=cfg.pixel.modulation,
                        qk_norm=cfg.qk_norm,
                        norm_eps=cfg.norm_eps,
                        attn_backend=cfg.attn_backend,
                    )
                    for _ in range(cfg.pixel.depth)
                ]
            )
            self.final_layer = FinalLayer(cfg.pixel.hidden_size, cfg.in_channels, norm_eps=cfg.norm_eps)

        # keyed by (shape key, device str): tables live where they are used,
        # so the hot loop never re-issues H2D transfers
        self._rope_img: dict[tuple, torch.Tensor] = {}
        self._rope_txt: dict[tuple, torch.Tensor] = {}
        self._rope_pix: dict[tuple, torch.Tensor] = {}
        self.initialize_weights()

    # -- weight init ----------------------------------------------------------
    def initialize_weights(self) -> None:
        nn.init.xavier_uniform_(self.s_embedder.proj.weight)
        nn.init.zeros_(self.s_embedder.proj.bias)
        for linear in (self.t_embedder.mlp[0], self.t_embedder.mlp[2]):
            nn.init.normal_(linear.weight, std=0.02)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)
        # adaLN projections keep PyTorch default init unless adaln_zero_init is
        # set. Every modulation output projection is named ``adaln*`` so this
        # scan catches it: the per-block Linear, the shared cores, and under
        # shared_lowrank each block's bias-free residual U. A residual's V
        # (``down``) is intentionally left alone -- zeroing both factors would
        # pin the residual's gradient at zero forever.
        if self.cfg.adaln_zero_init:
            for module in self.modules():
                for name, child in module.named_children():
                    if name.startswith("adaln") and isinstance(child, nn.Linear):
                        nn.init.zeros_(child.weight)
                        if child.bias is not None:
                            nn.init.zeros_(child.bias)

    # -- rope caches -----------------------------------------------------------
    def _fetch_rope_img(self, grid: tuple[int, int], device: torch.device) -> torch.Tensor:
        key = (grid, str(device))
        if key not in self._rope_img:
            head_dim = self.cfg.hidden_size // self.cfg.num_heads
            self._rope_img[key] = rope_2d(
                head_dim,
                grid[0],
                grid[1],
                theta=self.cfg.rope_theta,
                scale=self.cfg.rope_scale,
                aspect=self.cfg.rope_aspect,
                frame_pairs=self.cfg.rope_frame_pairs,
                frame_theta=self.cfg.rope_frame_theta,
            ).to(device)
        return self._rope_img[key]

    def _fetch_rope_txt(self, length: int, device: torch.device) -> torch.Tensor | None:
        if not self.cfg.text_rope:
            return None
        key = (length, str(device))
        if key not in self._rope_txt:
            head_dim = self.cfg.hidden_size // self.cfg.num_heads
            self._rope_txt[key] = rope_1d(head_dim, length, theta=self.cfg.text_rope_theta).to(device)
        return self._rope_txt[key]

    def _fetch_rope_pix(self, grid: tuple[int, int], device: torch.device) -> torch.Tensor:
        key = (grid, str(device))
        if key not in self._rope_pix:
            head_dim = self.cfg.pixel.attn_hidden_size // self.cfg.pixel.num_heads
            # no frame axis here: in-context reference images would carry patch
            # tokens only and never enter the per-pixel pathway
            self._rope_pix[key] = rope_2d(
                head_dim,
                grid[0],
                grid[1],
                theta=self.cfg.rope_theta,
                scale=self.cfg.rope_scale,
                aspect=self.cfg.rope_aspect,
            ).to(device)
        return self._rope_pix[key]

    # -- forward ---------------------------------------------------------------
    def _embed_text(self, y: torch.Tensor, y_mask: torch.Tensor | None) -> torch.Tensor:
        cfg = self.cfg
        y = y[:, : cfg.text_len]
        if self._adapter_needs_mask:
            if y_mask is None:
                raise ValueError(
                    f"model.text_adapter='{cfg.text_adapter}' masks pad text positions and therefore "
                    f"requires y_mask (the encoder's [B, T] attention mask); it was not passed at "
                    f"{_caller_site()}. Silently running maskless would train and sample under "
                    "different attention than every other call site."
                )
            y = self.y_embedder(y, y_mask[:, : cfg.text_len])
        else:
            y = self.y_embedder(y)  # linear adapter is mask-agnostic by design
        if self.y_pos_embedding is not None:
            y = y + self.y_pos_embedding[:, : y.shape[1]].to(y.dtype)
        return y

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        capture: tuple[int, ...] = (),
        y_mask: torch.Tensor | None = None,
        block_skip_config: dict | None = None,
        tread_config: dict | None = None,
        tread_indices: torch.Tensor | None = None,
        blockskip_config: dict | None = None,
        partition_input=None,
        control_context=None,
        block_capture=None,
        block_skip_state: tuple | None = None,
    ) -> IrisOutput:
        """Predict flow velocity.

        Args:
            x: noisy image, [B, C, H, W], H and W divisible by patch_size.
            t: model time in [0, 1000] (shifted flow level x 1000), [B].
            y: text encoder states, [B, T, text_dim], or selected layer states
                [B, T, L, text_dim] for ``text_adapter="lap_blocks2"``.
            capture: 1-based block indices whose output patch tokens to return.
            y_mask: encoder attention mask, [B, T] (1 = real token). Ignored by
                ``text_adapter="linear"``; REQUIRED by the masked transformer
                adapters, which raise rather than run maskless. The trunk's
                joint attention never consumes it.
        """
        cfg = self.cfg
        p = cfg.patch_size
        batch, _, height, width = x.shape
        if height % p or width % p:
            # unfold and fold both floor, so they agree and the DiT-unpatchify
            # head would silently emit a zero band on the remainder rows
            raise ValueError(f"input {height}x{width} is not divisible by patch_size {p}")
        grid = (height // p, width // p)
        from core.models.iris_3b.partition import region_rope,validate_input
        if partition_input is not None:validate_input(partition_input,grid)
        from core.models.iris_3b.control_network import prepare_context,controlled_block,control_entries
        control_context=prepare_context(self,x,control_context,partition_input,time=t,text=y,mask=y_mask,validate_only=bool(tread_config or block_skip_config or blockskip_config))
        n_patches = grid[0] * grid[1]

        patches = F.unfold(x, kernel_size=p, stride=p).transpose(1, 2)  # [B, L, p*p*C]
        s = self.s_embedder(patches)
        from core.models.iris_3b.partition_global import inject
        s = inject(self, x, s, partition_input)
        t_emb = self.t_embedder(t)  # [B, 1, D]
        cond = F.silu(t_emb)

        input_text = y
        y = self._embed_text(y, y_mask)

        rope_img = region_rope(self,grid,x.device,"main",partition_input)
        rope_txt = self._fetch_rope_txt(y.shape[1], x.device)
        # SushiUI negative attention routing appends its negative and empty texts.
        routed = getattr(self, "_iris_negative_attention", None)
        if routed is not None:
            y, rope_txt = routed.pack(self, y, rope_txt)

        from core.models.iris_3b.checkpointing import training_replay_enabled
        policy = self.activation_checkpointing if training_replay_enabled(self) else "none"
        every = self.ac_selective_every

        route_start, route_end, kept_indices = 0, 0, None
        control_training = control_context is not None and torch.is_grad_enabled() and any(c.network.training for c in control_entries(control_context))
        if (self.training or tread_indices is not None or control_training) and tread_config:
            ratio = float(tread_config["drop_ratio"])
            route_start, route_end = int(tread_config["start_block"]), min(len(self.blocks),int(tread_config["end_block"]))
            if not math.isfinite(ratio) or not 0 <= ratio < 1 or not 0 <= route_start < route_end:
                raise ValueError("Iris resolved TREAD requires ratio [0,1) and a valid trunk span")
            if s.shape[1] > 1 and round(s.shape[1]*ratio) > 0:
                from core.training.token_routing import select_kept_indices, gather_tokens, scatter_tokens
                if tread_indices is None:kept_indices=select_kept_indices(s.shape[1],ratio,s.device)
                else:
                    if (not isinstance(tread_indices,torch.Tensor) or tread_indices.dtype!=torch.long
                            or tread_indices.device!=s.device or tread_indices.ndim!=1
                            or tread_indices.numel()!=max(1,s.shape[1]-round(s.shape[1]*ratio))
                            or (tread_indices<0).any() or (tread_indices>=s.shape[1]).any()
                            or (tread_indices[1:]<=tread_indices[:-1]).any()):
                        raise ValueError("Iris shared TREAD indices must be sorted, unique and match the route")
                    kept_indices=tread_indices
        full_s, full_rope = None, rope_img
        skip_mask, eligible, inv_keep = None, set(), 1.0
        if (self.training or block_skip_state is not None or control_training) and block_skip_config:
            from core.training.block_dropout import compute_skip_mask
            rate = float(block_skip_config["skip_rate"])
            if not math.isfinite(rate) or not 0 <= rate < 1:
                raise ValueError("Iris resolved stochastic depth rate must be in [0,1)")
            excluded=set(range(route_start,route_end)) if kept_indices is not None else set()
            if block_skip_state is None:
                skip_mask, eligible_indices = compute_skip_mask(len(self.blocks), rate,
                    block_skip_config["protect_start"], block_skip_config["protect_end"], s.device,exclude=excluded)
            else:
                from core.training.block_dropout import eligible_blocks
                expected=[i for i in eligible_blocks(len(self.blocks),block_skip_config["protect_start"],
                    block_skip_config["protect_end"]) if i not in excluded]
                if (not isinstance(block_skip_state,tuple) or len(block_skip_state)!=2
                        or not isinstance(block_skip_state[0],(tuple,list)) or len(block_skip_state[0])!=len(self.blocks)
                        or any(type(v) is not bool for v in block_skip_state[0])
                        or not isinstance(block_skip_state[1],(tuple,list)) or any(type(i) is not int for i in block_skip_state[1])
                        or list(block_skip_state[1])!=expected
                        or any(v and (i not in expected or rate==0) for i,v in enumerate(block_skip_state[0]))):
                    raise ValueError("Iris shared stochastic-depth state disagrees with its protected/routed blocks")
                skip_mask,eligible_indices=block_skip_state
            eligible, inv_keep = set(eligible_indices), 1.0 / (1.0-rate)
        if control_context is not None and (tread_config or block_skip_config or blockskip_config):
            active=self.training or control_training or block_skip_state is not None or tread_indices is not None
            control_context=prepare_context(self,x,control_context,partition_input,time=t,text=input_text,mask=y_mask,
                tread_config=tread_config if active else None,tread_indices=kept_indices,
                block_skip_config=block_skip_config if active else None,
                block_skip_state=(tuple(skip_mask),tuple(sorted(eligible))) if skip_mask is not None else None,
                blockskip_config=blockskip_config if active else None)
        from core.models.iris_3b.checkpointing import main_policy, run_region
        features: dict[int, torch.Tensor] = {}
        if (self.training or control_training) and blockskip_config is not None:
            if block_skip_config or tread_config:
                raise ValueError("Iris folded BlockSkip cannot combine with stochastic depth or TREAD")
            from core.models.iris_3b.blockskip import folded_trunk
            s,y,features=folded_trunk(self,s,y,cond,rope_img,rope_txt,
                blockskip_config,capture,policy,every,control_context=control_context,grid=grid,block_capture=block_capture)
        else:
            for i, block in enumerate(self.blocks):
                if kept_indices is not None and i == route_start:
                    full_s = s
                    s = gather_tokens(s,kept_indices)
                    rope_img = full_rope.index_select(0,kept_indices)
                if skip_mask is None or not skip_mask[i]:
                    previous_s, previous_y = s, y
                    s, y = run_region(self, controlled_block(block,control_context,stream="blocks",index=i,grid=grid,
                        token_indices=kept_indices if route_start<=i<route_end else None), (s, y, cond, rope_img, rope_txt), main_policy(self,policy,i), i, every)
                    if i in eligible:
                        s = previous_s + (s-previous_s)*inv_keep
                        y = previous_y + (y-previous_y)*inv_keep
                if block_capture is not None:block_capture(f"blocks.{i}",s)
                if i + 1 in capture:
                    features[i + 1] = s
                if kept_indices is not None and i == route_end-1:
                    s = scatter_tokens(full_s,s,kept_indices)
                    rope_img = full_rope
        s = F.silu(t_emb + s)  # timestep re-fused into every patch token

        if self.pixel_blocks is None:
            out = self.final_layer(s)  # [B, L, p*p*C]
            folded = out.transpose(1, 2)
        else:
            s_cond = s.reshape(batch * n_patches, -1)
            pixels = self.pixel_embedder(x)  # [B*L, p*p, d_pix]
            rope_pix = region_rope(self,grid,x.device,"pixel",partition_input)
            for i, block in enumerate(self.pixel_blocks):
                pixels = run_region(self, controlled_block(block,control_context,stream="pixel_blocks",index=i,grid=grid), (pixels, s_cond, rope_pix, grid), policy, i, every)
                if block_capture is not None:block_capture(f"pixel_blocks.{i}",pixels)
            out = self.final_layer(pixels)  # [B*L, p*p, C]
            folded = out.reshape(batch, n_patches, p * p, -1).permute(0, 3, 2, 1)
            folded = folded.reshape(batch, -1, n_patches)

        x_out = F.fold(folded, output_size=(height, width), kernel_size=p, stride=p)
        return IrisOutput(x=x_out, features=features)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
