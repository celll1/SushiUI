"""MOSS conditioning and FLUX.2 codec boundary shared by training and inference."""
from __future__ import annotations

from contextlib import nullcontext
from .performance import timed,phase

import torch

from core.models.components.vae_registry import normalize, denormalize, _pack_2x2, _unpack_2x2
from core.models.components.wiring import FLUX2_WIRING


def codec_stride(vae):
    from core.models.components.latent_adapter import NormalizedImageVAE
    return vae.spatial_scale_factor*2 if isinstance(vae,NormalizedImageVAE) else 16


def pack_latents(raw, vae):
    if raw.ndim != 4 or raw.shape[-2] % 2 or raw.shape[-1] % 2:
        raise ValueError('MOSS VAE latents must be [B,C,H,W] with even H/W')
    from core.models.components.latent_adapter import NormalizedImageVAE
    if isinstance(vae,NormalizedImageVAE):
        if raw.shape[1]!=vae.config.latent_channels:raise ValueError('MOSS normalized codec channel mismatch')
        return _pack_2x2(raw)
    if raw.shape[1] * 4 != vae.bn.running_mean.numel():
        raise ValueError('MOSS VAE channels do not match packed normalization statistics')
    return _pack_2x2(normalize(raw, vae, FLUX2_WIRING))


def unpack_latents(packed, vae):
    if packed.ndim != 4 or packed.shape[1] % 4:
        raise ValueError('MOSS packed latents must be [B,4C,H,W]')
    from core.models.components.latent_adapter import NormalizedImageVAE
    if isinstance(vae,NormalizedImageVAE):
        if packed.shape[1]!=4*vae.config.latent_channels:raise ValueError('MOSS normalized codec channel mismatch')
        return _unpack_2x2(packed)
    if packed.shape[1] != vae.bn.running_mean.numel():
        raise ValueError('MOSS packed channels do not match VAE statistics')
    return denormalize(_unpack_2x2(packed), vae, FLUX2_WIRING)


@timed('vae.encode')
def encode_images(vae, images, *, generator=None, sample=True):
    stride=codec_stride(vae)
    if images.ndim != 4 or images.shape[1] != 3 or any(size % stride for size in images.shape[-2:]):
        raise ValueError(f'MOSS images must be [B,3,H,W], aligned to {stride} pixels')
    distribution = vae.encode(images.to(dtype=vae.dtype)).latent_dist
    raw = distribution.sample(generator=generator) if sample else distribution.mode()
    return pack_latents(raw, vae)


@timed('vae.decode')
def decode_latents(vae, latents):
    raw = unpack_latents(latents.to(dtype=vae.dtype), vae)
    return vae.decode(raw, return_dict=False)[0]


@timed('text.encode')
def encode_prompts(text_encoder, tokenizer, prompts, *, device, max_sequence_length,
                   requires_grad=False, reference_images=None, processor=None):
    """Retain official thinking template and unpadded Qwen GDN forwards."""
    prompts = [prompts] if isinstance(prompts, str) else list(prompts)
    if not prompts or not all(isinstance(value, str) for value in prompts):
        raise ValueError('MOSS prompts must be a nonempty sequence of strings')
    if type(max_sequence_length) is not int or not 1 <= max_sequence_length <= 4096:
        raise ValueError('MOSS text length must be an integer in [1,4096]')
    packets=None
    if reference_images is not None:
        from .vision_conditioning import prepare_reference_inputs,preserve_position_state
        packets=prepare_reference_inputs(text_encoder,tokenizer,processor,prompts,reference_images,
            device=device,max_sequence_length=max_sequence_length)
    elif processor is not None:
        raise ValueError('MOSS reference processor requires explicit reference image lists')
    rows = []
    with nullcontext() if requires_grad else torch.no_grad():
        for index,value in enumerate(prompts):
            inputs=None if packets is None else packets[index]
            if inputs is None:
                with phase('text.tokenize',cuda=False):
                    formatted = tokenizer.apply_chat_template([dict(role='user',content=value)],
                        tokenize=False, add_generation_prompt=True, enable_thinking=True)
                    inputs = tokenizer(formatted, return_tensors='pt', truncation=True,max_length=max_sequence_length)
                with phase('transfer.text_inputs'):inputs=inputs.to(device)
            with preserve_position_state(text_encoder) if packets is not None and packets[index] is not None else nullcontext():
                output = text_encoder(**inputs, use_cache=False, return_dict=True)
            rows.append(output.last_hidden_state[0])
        length = max(row.shape[0] for row in rows)
        embeds = rows[0].new_zeros(len(rows), length, rows[0].shape[-1])
        mask = torch.zeros(len(rows),length,device=embeds.device,dtype=torch.bool)
        for index, row in enumerate(rows):
            embeds[index,:row.shape[0]] = row
            mask[index,:row.shape[0]] = True
    return embeds, mask
