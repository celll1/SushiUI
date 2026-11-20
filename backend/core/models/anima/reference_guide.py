"""Anima codec preparation; the shared guide updates an assembled flow state."""
import torch
from PIL import Image

from core.inference.partition_conditioning import FlowGuide, apply_flow_guides, normalize_reference_guides


@torch.no_grad()
def prepare_guides(vae, entries, *, width, height, device, dtype, seed, cancelled):
    from .anima_pipeline_ops import vae_encode_image
    guides = []
    for index, config in enumerate(normalize_reference_guides(entries)):
        cancelled()
        if config.strength == 0:
            continue
        image = config.image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        generator = torch.Generator(device=device).manual_seed((int(seed)+17011+index) % (2**63))
        clean = vae_encode_image(vae, image, device, dtype, generator=generator).float()
        if not torch.isfinite(clean).all():
            raise ValueError("Anima Reference Guide produced nonfinite encoded latents")
        noise = torch.randn(clean.shape, generator=generator, device=device, dtype=clean.dtype)
        guides.append(FlowGuide(clean, noise, config.strength, config.start/1000, config.end/1000))
        cancelled()
    return guides


def apply_guides(latents, guides, scheduler, index, predicted_x0, alignment_kwargs, *, velocity, start_step=0,
                 cancelled=None):
    total = len(scheduler.timesteps)-start_step
    sigma = scheduler.sigmas[index+1]
    # After the Euler step x = (1-sigma)*x0 + sigma*n with v = n - x0, so n = x + (1-sigma)*v.
    trajectory_noise = (latents.float() + (1-float(sigma))*velocity.float()) if guides else None
    latents, predicted_x0, noise = apply_flow_guides(latents, guides,
        progress=(index-start_step)/max(total-1, 1), sigma=sigma,
        predicted_x0=predicted_x0, alignment_noise=alignment_kwargs.get("alignment_noise"), cancelled=cancelled,
        trajectory_noise=trajectory_noise)
    if noise is not None:
        alignment_kwargs["alignment_noise"] = noise
    return latents, predicted_x0
