# Adapted from ACE-Music/ACE-Music-V1-Flash commit 6a0c54cd3d9c, Apache-2.0:
# acemusic/backend/pytorch/lm_transformers.py, acemusic/backend/pytorch/loop_boundary.py,
# acemusic/lm/loop_config.py.
# Modifications: built on the SushiUI Qwen3.5 layers with per-visit caches; depth is a load argument;
# single-token decode replayed from a CUDA graph (GraphStep); per-visit gradient checkpointing.
"""ACE Music V1 Flash looped language model: 8 prelude, 8 core x depth, 8 coda layers."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .qwen35 import DecoderLayer, FULL, GDNState, KVCache, RMSNorm, Rotary, TowerConfig

PREFIX = tuple(range(0, 8))
CORE = tuple(range(8, 16))
SUFFIX = tuple(range(16, 24))
CONTEXT = 24576
DEPTHS = (1, 2, 3)


def logical_layout(depth: int) -> tuple[int, ...]:
    if depth not in DEPTHS:
        raise ValueError("ACE Music loop depth must be 1, 2 or 3")
    return (*PREFIX, *(CORE * depth), *SUFFIX)


def inject(state, decay, write, epsilon):
    """Decay the carried state, remove its component along the first write, add the write."""
    retained = state * decay
    if epsilon is not None:
        value, anchor = retained.float(), write.float()
        coefficient = (value * anchor).sum(dim=-1, keepdim=True) / (
            anchor.square().sum(dim=-1, keepdim=True) + epsilon)
        retained = (value - coefficient * anchor).to(retained.dtype)
    return retained + write


def ortho_epsilon(directory) -> float | None:
    path = Path(directory) / "config.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if config.get("injection") != "orthoinj":
        return None
    epsilon = float(config["ortho_eps"])
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f"Expected a positive finite ortho_eps in {path}")
    return epsilon


class LoopInjection(nn.Module):
    # Buffer -> release tensor copied unchanged; derived buffer -> release tensor of its shape and dtype.
    STORED = {"projection": "projection.weight"}
    DERIVED = {"scale": "dt_bias", "decay": "log_a"}

    def __init__(self, width: int, context: int = CONTEXT, ortho_eps: float | None = None):
        super().__init__()
        self.ortho_eps = ortho_eps
        self.register_buffer("projection", torch.zeros(width, width))
        self.register_buffer("scale", torch.zeros(width))
        self.register_buffer("decay", torch.zeros(width))
        self.register_buffer("initial_state", torch.zeros(context, width))

    @classmethod
    def from_weights(cls, saved: dict, *, width: int, dtype, context: int = CONTEXT,
                     ortho_eps: float | None = None):
        if set(saved) != {"projection.weight", "log_a", "dt_bias"}:
            raise ValueError(f"Unexpected ACE Music loop parameters: {sorted(saved)}")
        projection, log_a, dt_bias = (saved[name] for name in ("projection.weight", "log_a", "dt_bias"))
        if projection.shape != (width, width) or log_a.shape != (width,) or dt_bias.shape != (width,):
            raise ValueError("ACE Music loop dimensions differ from the language model")
        if not all(torch.isfinite(value).all() for value in saved.values()):
            raise ValueError("ACE Music loop weights are not finite")
        loop = cls(width, context, ortho_eps)
        step = torch.nn.functional.softplus(dt_bias.float())
        loop.projection = saved[cls.STORED["projection"]].to(dtype).contiguous()
        loop.scale = step.to(dtype)
        loop.decay = torch.exp(-step * log_a.float().exp()).to(dtype)
        # The release ships no state table; the reference builds it from this CPU seed.
        generator = torch.Generator(device="cpu").manual_seed(42)
        loop.initial_state = (torch.randn(context, width, generator=generator) / math.sqrt(width)).to(dtype)
        return loop


class LMCache:
    """One cache slot per logical layer visit."""

    def __init__(self, layer_types, capacity: int):
        self.slots = [KVCache(capacity) if kind == FULL else GDNState() for kind in layer_types]
        self.length = 0


class LoopedLM(nn.Module):
    gradient_checkpointing = False

    def __init__(self, config: TowerConfig, depth: int = 2):
        super().__init__()
        if len(config.layer_types) != len(PREFIX) + len(CORE) + len(SUFFIX):
            raise ValueError("The ACE Music loop needs the 24-layer Qwen3.5-2B text tower")
        self.config = config
        self.depth = depth
        self.layout = logical_layout(depth)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(config, kind) for kind in config.layer_types)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary = Rotary(config)
        self.loop = LoopInjection(config.hidden_size)

    def set_depth(self, depth: int):
        self.layout = logical_layout(depth)
        self.depth = depth

    def new_cache(self, capacity: int) -> LMCache:
        if capacity > self.loop.initial_state.shape[0]:
            raise ValueError(f"ACE Music context is capped at {self.loop.initial_state.shape[0]} tokens")
        return LMCache([self.config.layer_types[physical] for physical in self.layout], capacity)

    def forward(self, input_ids, cache: LMCache | None = None, position=None):
        """Final-normed hidden states of ``input_ids`` continuing ``cache``.

        ``position`` (a one-element tensor) selects the static single-token decode: cache rows are
        written in place at that position and ``cache.length`` is left to the caller.
        """
        start = 0 if cache is None else cache.length
        length = input_ids.shape[1]
        if position is None and start + length > self.loop.initial_state.shape[0]:
            raise ValueError("ACE Music context exceeded")
        hidden = self.embed_tokens(input_ids)
        positions = position if position is not None else torch.arange(start, start + length, device=hidden.device)
        cos, sin = self.rotary(positions, hidden.dtype)
        loop, write = self.loop, None
        for visit, physical in enumerate(self.layout):
            if physical == CORE[0]:
                if write is None:
                    write = (hidden @ loop.projection.T) * loop.scale
                    state = loop.initial_state.index_select(0, positions).to(hidden.dtype)
                else:
                    state = hidden
                hidden = inject(state, loop.decay, write, loop.ortho_eps)
            slot = None if cache is None else cache.slots[visit]
            if self.gradient_checkpointing and cache is None and torch.is_grad_enabled():
                hidden = checkpoint(self.layers[physical], hidden, cos, sin, causal=True, use_reentrant=False)
            else:
                hidden = self.layers[physical](hidden, cos, sin, causal=True, cache=slot, position=position)
        if cache is not None and position is None:
            cache.length = start + length
        return self.norm(hidden)

    def logits(self, hidden):
        return nn.functional.linear(hidden, self.embed_tokens.weight)


class GraphStep:
    """Single-token decode of a prefilled ``LMCache`` replayed from one CUDA graph."""

    def __init__(self, lm: LoopedLM, cache: LMCache, token: int, position: int):
        device = lm.embed_tokens.weight.device
        states = [slot for slot in cache.slots if isinstance(slot, GDNState)]
        for slot in states:
            slot.freeze()
        self.lm, self.cache = lm, cache
        self.token = torch.full((1, 1), int(token), dtype=torch.long, device=device)
        self.position = torch.full((1,), int(position), dtype=torch.long, device=device)
        saved = [(slot.conv.clone(), slot.recurrent.clone()) for slot in states]
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        try:
            with torch.cuda.stream(stream):
                self._run()
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.logits = self._run()
        finally:
            for slot, (conv, recurrent) in zip(states, saved):
                slot.conv.copy_(conv)
                slot.recurrent.copy_(recurrent)

    def _run(self):
        return self.lm.logits(self.lm(self.token, self.cache, position=self.position))[0, -1].float()

    def __call__(self, token: int, position: int):
        self.token.fill_(int(token))
        self.position.fill_(int(position))
        self.graph.replay()
        return self.logits


def checkpoint_key(name: str) -> str | None:
    """Map a release LM tensor name onto ``LoopedLM``; vision tensors are not used."""
    if name.startswith("model.visual."):
        return None
    prefix = "model.language_model."
    if not name.startswith(prefix):
        raise ValueError(f"Unexpected ACE Music language-model tensor: {name}")
    return name[len(prefix):]
