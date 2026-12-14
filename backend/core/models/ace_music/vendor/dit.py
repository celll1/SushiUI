# Adapted from ACE-Music/ACE-Music-V1-Flash commit 6a0c54cd3d9c, Apache-2.0:
# acemusic/backend/pytorch/dit.py, dit_model.py, dit_tower.py, acemusic/dit_refiner.py.
# Modifications: built on the SushiUI Qwen3.5 layers; module names follow the release tensor names;
# the refiner read goes through the SushiUI attention conduit.
"""ACE Music V1 Flash DiT: two causal text towers and a bidirectional flow-matching backbone."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from core.attention import AttentionMode, dispatch_attention

from .qwen35 import DecoderLayer, LINEAR, RMSNorm, Rotary, TowerConfig
from .sampling import flow_sample, native_sampler, seeded_noise

WINDOW_FRAMES = 768
REFINER_LAYERS = tuple(range(18, 24))
REFINER_ROWS = 16
PROMPT_TOKENS = 512
LYRIC_TOKENS = 2048


class Tower(nn.Module):
    """Qwen3.5 layers; a bidirectional tower scans odd GDN layers backwards and carries the refiner."""

    refiner_backend = "native"

    def __init__(self, config: TowerConfig, *, bidirectional: bool, refiner: bool = False):
        super().__init__()
        self.bidirectional = bidirectional
        self.layers = nn.ModuleList(DecoderLayer(config, kind) for kind in config.layer_types)
        self.rotary = Rotary(config)
        self.refiner = refiner
        if refiner:
            if len(self.layers) != 24:
                raise ValueError("The ACE Music refiner needs the 24-layer DiT backbone")
            width = config.hidden_size
            for index in REFINER_LAYERS:
                layer = self.layers[index]
                layer.register_buffer("refiner_key", torch.zeros(REFINER_ROWS, width, dtype=torch.bfloat16))
                layer.register_buffer("refiner_value", torch.zeros(REFINER_ROWS, width, dtype=torch.bfloat16))
                layer.register_buffer("refiner_scale", torch.zeros((), dtype=torch.float32))

    def rope(self, length: int, dtype, device):
        return self.rotary(torch.arange(length, device=device), dtype)

    def forward(self, hidden, rope=None, *, audio_start: int | None = None):
        if rope is None:
            rope = self.rope(hidden.shape[1], hidden.dtype, hidden.device)
        cos, sin = rope
        causal = not self.bidirectional
        if self.refiner and audio_start is None:
            raise ValueError("Refiner DiT layers require the audio start position")
        for index, layer in enumerate(self.layers):
            reverse = self.bidirectional and index % 2 == 1 and layer.layer_type == LINEAR
            if self.refiner and index in REFINER_LAYERS:
                hidden = self._refiner_layer(layer, hidden, cos, sin, reverse, audio_start)
            else:
                hidden = layer(hidden, cos, sin, causal=causal, reverse=reverse)
        return hidden

    def _refiner_layer(self, layer, hidden, cos, sin, reverse, audio_start):
        """Audio rows read 16 learned key/value rows after the mixer, before the first residual."""
        mixed, query = layer.mix(layer.input_layernorm(hidden), cos, sin, causal=False, reverse=reverse,
                                 return_query=True)
        heads, width = query.shape[-2:]
        batch = query.shape[0]
        keys = layer.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1)
        values = layer.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1)
        audio_q = query[:, audio_start:].transpose(1, 2).contiguous()
        keys = keys.unsqueeze(0).expand(batch, -1, -1, -1).to(audio_q.dtype).contiguous()
        values = values.unsqueeze(0).expand(batch, -1, -1, -1).to(audio_q.dtype).contiguous()
        update = dispatch_attention(
            audio_q, keys, values, layout="BHSD", backend=self.refiner_backend,
            mode=AttentionMode.TRAINING if torch.is_grad_enabled() else AttentionMode.INFERENCE)
        update = update.transpose(1, 2).flatten(2)
        audio = mixed[:, audio_start:] + (layer.refiner_scale * update).to(mixed.dtype)
        residual = hidden + torch.cat((mixed[:, :audio_start], audio), dim=1)
        return residual + layer.mlp(layer.post_attention_layernorm(residual))


class TextEncoder(nn.Module):
    def __init__(self, config: TowerConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.transformer = Tower(config, bidirectional=False)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, input_ids):
        tokens = self.embed_tokens(input_ids.to(self.embed_tokens.weight.device))
        tokens = tokens.to(self.norm.weight.device)
        return self.norm(self.transformer(tokens))


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden))
        self.frequency_embedding_size = frequency_embedding_size

    def freqs(self, device):
        half = self.frequency_embedding_size // 2
        return torch.exp(-torch.log(torch.tensor(10000)) * torch.arange(0, half, dtype=torch.float32) / half
                         ).to(device=device)

    def forward(self, t):
        shape = t.shape
        flat = t.reshape(-1)
        args = flat[:, None].float() * self.freqs(flat.device)[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        embedding = embedding.to(dtype=self.mlp[0].weight.dtype)
        return self.mlp(embedding).reshape(*shape, -1)


class FlowText2Music(nn.Module):
    def __init__(self, config: TowerConfig, text_width: int, *, time_ids: int = 4096,
                 music_vocab: int = 32768, music_width: int = 512):
        super().__init__()
        hidden = config.hidden_size
        self.target_proj = nn.Linear(128, hidden)
        self.src_proj = nn.Linear(128, hidden)
        self.proj_in = nn.Conv1d(4 * hidden, hidden, 1)
        self.proj_out = nn.ConvTranspose1d(hidden, hidden, 1)
        self.prompt_proj = nn.Linear(text_width, hidden)
        self.lyric_proj = nn.Linear(text_width, hidden)
        self.flow_head = nn.Linear(hidden, 128)
        self.t_embed = TimestepEmbedding(hidden)
        self.embeddings = nn.Module()
        self.embeddings.mask_embed = nn.Embedding(2, hidden)
        self.embeddings.time_embed = nn.Embedding(time_ids, hidden)
        self.embeddings.ace_music_token_embed = nn.Embedding(music_vocab, music_width)
        self.embeddings.ace_music_token_proj = nn.Linear(music_width, hidden, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.transformer = Tower(config, bidirectional=True, refiner=True)
        self.final_norm = RMSNorm(hidden, config.rms_norm_eps)

    def prepare_window(self, source, chunk_mask, music_tokens, prompt, lyric):
        """Everything of one window that does not change with the ODE time."""
        dtype = self.proj_in.weight.dtype
        length = len(source)
        device = source.device
        pos = torch.arange(length, device=device)
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        static_tail = torch.cat([self.src_proj(source.to(dtype)), self.embeddings.mask_embed(chunk_mask),
                                 table(marks)], dim=-1)
        music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))
        prompt_h = self.prompt_proj(prompt)
        lyric_h = self.lyric_proj(lyric)
        prefix_h = torch.cat([prompt_h, lyric_h, self.vocal_ref_encoder.null_token.to(prompt_h.dtype)], dim=1)
        rope = self.transformer.rope(prefix_h.shape[1] + 1 + length, prefix_h.dtype, device)
        return prefix_h, static_tail, music_h, rope

    def forward(self, value, time, prepared):
        prefix_h, static_tail, music_h, rope = prepared
        dtype = self.proj_in.weight.dtype
        length = value.shape[0]
        audio = torch.cat([self.target_proj(value.to(dtype)), static_tail], dim=-1)
        audio_h = F.linear(audio, self.proj_in.weight[:, :, 0], self.proj_in.bias) + music_h
        time_h = self.t_embed(time).unsqueeze(1)
        packed = torch.cat([prefix_h, time_h, audio_h.unsqueeze(0)], dim=1)
        hidden = self.final_norm(self.transformer(packed, rope, audio_start=packed.shape[1] - length))
        audio_out = F.linear(hidden[0, -length:], self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
        return self.flow_head(audio_out)


class AceMusicDiT(nn.Module):
    """Release ``dit/weights.safetensors`` with its tensor names."""

    def __init__(self, tower: TowerConfig, text_tower: TowerConfig):
        super().__init__()
        self.model = FlowText2Music(tower, text_tower.hidden_size)
        self.prompt_encoder = TextEncoder(text_tower)
        self.lyrics_encoder = TextEncoder(text_tower)
        self.register_buffer("silence_latents", torch.zeros(1, 10000, 128))
        self.register_buffer("prompt_null_emb", torch.zeros(1, text_tower.hidden_size, dtype=torch.bfloat16))
        self.register_buffer("lyrics_null_emb", torch.zeros(1, text_tower.hidden_size, dtype=torch.bfloat16))


def refiner_check(header: dict) -> None:
    """Refuse a DiT whose refiner buffers are missing or malformed (header only)."""
    fields = {"refiner_key": ("BF16", [REFINER_ROWS, 2048]), "refiner_value": ("BF16", [REFINER_ROWS, 2048]),
              "refiner_scale": ("F32", [])}
    found = {name for name in header if name.rsplit(".", 1)[-1] in fields}
    expected = {f"model.transformer.layers.{index}.{field}" for index in REFINER_LAYERS for field in fields}
    if not found:
        raise ValueError("The ACE Music DiT weights have no refiner (layers 18-23)")
    if found != expected:
        raise ValueError("Incomplete or unexpected ACE Music refiner buffers")
    for name in expected:
        dtype, shape = fields[name.rsplit(".", 1)[-1]]
        if header[name]["dtype"] != dtype or list(header[name]["shape"]) != shape:
            raise ValueError(f"Invalid ACE Music refiner tensor {name}")


def denoise(model: FlowText2Music, silence, music_tokens, prompt, lyric, *, seed=None, noise=None,
            reference=None, redo: int = 0, sampler: str, forwards: int, shift: float,
            full_context: bool = False, on_forward=None):
    """One DiT pass over a window (or the whole song) with the release's continuation lock."""
    device = silence.device
    frames = len(music_tokens)
    if reference is None:
        reference = torch.zeros((0, 128), device=device)
    reference = torch.as_tensor(reference, device=device, dtype=torch.float32)
    if reference.ndim != 2 or reference.shape[1] != 128 or not 0 <= redo <= len(reference) < frames:
        raise ValueError("Invalid reference or overlap for ACE Music DiT generation")
    if not full_context and frames > WINDOW_FRAMES:
        raise ValueError("ACE Music music-token input exceeds one streaming window")
    padded = frames + (frames % 2 if full_context else 0)
    source = silence.repeat(math.ceil(padded / len(silence)), 1)[:padded]
    codes = torch.as_tensor(music_tokens, dtype=torch.long, device=device)
    codes = torch.cat((codes, codes[-1:].expand(padded - frames)))
    if noise is None:
        rows = frames if full_context else WINDOW_FRAMES
        noise = seeded_noise(rows, int(seed)).to(device)[:frames]
    else:
        noise = torch.as_tensor(noise, dtype=torch.float32, device=device)
        if not full_context and noise.shape == (WINDOW_FRAMES, 128):
            noise = noise[:frames]
        if noise.shape != (frames, 128):
            raise ValueError("Expected one row of noise per music-token frame")
    initial = torch.cat((noise, source[frames:]))
    mask = torch.arange(padded, device=device) < frames
    chunk_mask = mask.long()
    locked = len(reference) - redo
    window = model.prepare_window(source, chunk_mask, codes, prompt, lyric)

    def velocity(x0, eps, raw_t):
        state = (1 - raw_t) * x0 + raw_t * eps
        if locked:
            state[:locked] = (1 - raw_t) * reference[:locked] + raw_t * noise[:locked]
        value = torch.where(mask[:, None], state, source)
        result = model(value, torch.tensor([raw_t], device=device), window).float()
        if on_forward is not None:
            on_forward()
        return result

    result = flow_sample(native_sampler(sampler), velocity, initial, forwards, shift)[:frames]
    result[:locked] = reference[:locked]
    if redo:
        blend = torch.linspace(0, 1, redo, device=device)[:, None]
        result[locked:len(reference)] = torch.lerp(reference[locked:], result[locked:len(reference)], blend)
    return result
