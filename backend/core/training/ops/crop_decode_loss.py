"""Crop Decode Auxiliary Loss (Phase 3).

Integrates autograd-enabled context crop decoding with VaeLossBank
to provide an opt-in auxiliary pixel-space reconstruction loss during diffusion training.

Flow:
    model_pred -> predict_x0 -> denormalise -> crop rect -> decode_crop_with_context
                                                                │
    clean GT latents -> denormalise -> crop rect -> decode_crop_with_context (detached)
                                                                ▼
                                                    VaeLossBank (LPIPS/L1/MSE/YCbCr-DC)
                                                                ▼
                                                    aux_loss (scaled by weight)

Measures and logs:
    - crop_decode_loss: raw auxiliary loss value
    - crop_decode_grad_norm_ratio: ||grad_aux|| / ||grad_main|| for coefficient balancing (Phase 3-3)
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from api.param_defaults import TRAINING_DEFAULTS

from core.inference.context_tiled_decode import spatial_compression_of
from core.models.components.vae_registry import denormalize
from core.training.ops.crop_decode import decode_crop_with_context, make_crop_rect
from core.training.ops.x0_recovery import predict_x0, snr_band_mask
from core.training.vae.vae_losses import VaeLossBank


def parse_snr_range(snr_str: str) -> Tuple[Optional[float], Optional[float]]:
    """Parse inclusive nonnegative SNR bounds, retaining empty/open endpoints."""
    if not isinstance(snr_str,str):raise ValueError('Crop decode SNR range must be a string')
    if not snr_str.strip():return None,None
    parts=snr_str.split(',')
    if len(parts)>2:raise ValueError('Crop decode SNR range needs at most two bounds')
    bounds=[]
    for part in parts:
        text=part.strip().lower()
        value=None if text in ('','none') else float(text)
        if value is not None and (not math.isfinite(value) or value<0):
            raise ValueError('Crop decode SNR bounds must be finite and nonnegative')
        bounds.append(value)
    if len(bounds)==1:bounds.append(None)
    if all(value is not None for value in bounds) and bounds[0]>bounds[1]:
        raise ValueError('Crop decode SNR lower bound exceeds upper bound')
    return tuple(bounds)


def crop_decode_loss_active(trainer: Any) -> bool:
    from api.param_defaults import TRAINING_DEFAULTS
    config = getattr(trainer, "config", {})
    value = lambda name: getattr(trainer, name, config.get(name, TRAINING_DEFAULTS[name]))
    return bool(value("crop_decode_loss_enable")) and float(value("crop_decode_loss_weight") or 0.) > 0


@contextmanager
def preserve_crop_vae_residency(trainer: Any):
    """Keep the decoder on its original device after region backward completes."""
    vae = getattr(trainer, "vae", None)
    parameter = next(vae.parameters(), None) if vae is not None else None
    original = (parameter.device, parameter.dtype) if parameter is not None else None
    try:
        yield
    finally:
        if original is not None:
            parameter = next(vae.parameters())
            if (parameter.device, parameter.dtype) != original:
                vae.to(device=original[0], dtype=original[1])


class CropDecodeLossModule(nn.Module):
    """Auxiliary crop-decode loss module backed by VaeLossBank."""

    def __init__(
        self,
        vae: Optional[nn.Module],
        metric: str = TRAINING_DEFAULTS["crop_decode_loss_metric"],
        margin_cells: int = TRAINING_DEFAULTS["crop_decode_loss_margin_cells"],
        out_cells: int = TRAINING_DEFAULTS["crop_decode_loss_out_cells"],
        snr_range: str = TRAINING_DEFAULTS["crop_decode_loss_snr_range"],
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.vae = vae
        self.metric = metric.lower().strip()
        self.margin_cells = max(0, int(margin_cells))
        self.out_cells = max(4, int(out_cells))
        self.snr_min, self.snr_max = parse_snr_range(snr_range)

        if vae is None and device is None:
            raise ValueError("Native RGB crop loss requires an explicit device")
        target_device = device if device is not None else next(vae.parameters()).device

        # Configure VaeLossBank for single metric evaluation
        bank_cfg: Dict[str, Any] = {
            "mse_weight": 1.0 if self.metric == "mse" else 0.0,
            "l1_weight": 1.0 if self.metric == "l1" else 0.0,
            "lpips_weight": 1.0 if self.metric == "lpips" else 0.0,
            "lpips_net": "vgg",
            "ycbcr_dc_weight": 1.0 if self.metric == "ycbcr_dc" else 0.0,
            "ycbcr_dc_y_weight": 1.0,
            "ycbcr_dc_chroma_weight": 0.5,
            "ycbcr_dc_eps": 1e-4,
            "pattern_weight": 0.0,
            "pattern_size": 8,
            "l_invented_weight": 0.0,
            "kl_weight": 0.0,
        }

        # If chosen metric is not recognized, fallback to lpips
        if all(bank_cfg[k] == 0.0 for k in ("mse_weight", "l1_weight", "lpips_weight", "ycbcr_dc_weight")):
            bank_cfg["lpips_weight"] = 1.0

        self.loss_bank = VaeLossBank(bank_cfg, target_device, kl_enabled=False)

        # Freeze VAE and loss bank parameters
        for p in self.loss_bank.parameters():
            p.requires_grad = False
        if self.vae is not None:
            for p in self.vae.parameters():
                p.requires_grad = False


def crop_decode_or_x0_capture_needed(trainer: Any) -> bool:
    """Whether an ops module must build this step's x_0 and reach the shared op.

    Two consumers now: the crop-decode auxiliary loss, and the convergence
    diagnostics' single-step x_0 (``BaseTrainer._run_convergence_diagnostics``),
    which had no producer at all before. With diagnostics off this is exactly
    the ``enable and weight > 0`` gate it replaced in every ops module, so a run
    that asks for neither is bit-identical -- pinned by
    ``convergence_diagnostics_test.py`` against the gate source at 032cf977.
    """
    crop_on = (bool(getattr(trainer, "crop_decode_loss_enable", TRAINING_DEFAULTS["crop_decode_loss_enable"]))
               and float(getattr(trainer, "crop_decode_loss_weight", TRAINING_DEFAULTS["crop_decode_loss_weight"]) or 0.0) > 0.0)
    return crop_on or bool(getattr(trainer, "convergence_diagnostics_enable", False))


def _capture_predicted_latent(
    trainer: Any,
    predicted_latent: Optional[torch.Tensor],
    *,
    model_pred: torch.Tensor,
    noisy_latents: torch.Tensor,
    timesteps: torch.Tensor,
    noise_process: str,
    prediction_target: str,
    noise_scheduler: Any,
    velocity_sign: Optional[str],
) -> None:
    """Hand this step's x_0 to the convergence diagnostics.

    Delivered in the DECODER's domain, not the trainer's: the consumer feeds it
    straight to ``vae.decode`` and compares it against ``_diag_gt_latent``,
    which is a raw ``vae.encode`` sample. One sample only -- the diagnostics
    decode a single image.

    Best-effort by construction: a diagnostic must never abort a training step.
    """
    vae = getattr(trainer, "vae", None)
    capture = getattr(trainer, "capture_predicted_latent", None)
    if vae is None or capture is None:
        return
    try:
        with torch.no_grad():
            x0 = predicted_latent
            if x0 is None:
                x0 = predict_x0(
                    noise_process=noise_process,
                    prediction_target=prediction_target,
                    noisy_latents=noisy_latents,
                    model_pred=model_pred,
                    timesteps=timesteps,
                    noise_scheduler=noise_scheduler,
                    velocity_sign=velocity_sign,
                )
            x0 = x0[:1].detach()
            if x0.ndim == 5 and x0.shape[2] == 1:
                x0 = x0.squeeze(2)
            if x0.ndim != 4:
                return
            capture(denormalize(x0, vae, getattr(trainer, "wiring", None)))
    except Exception as e:  # noqa: BLE001
        if not getattr(trainer, "_diag_x0_capture_warned", False):
            trainer._diag_x0_capture_warned = True
            print(f"{getattr(trainer, 'log_prefix', '')} [ConvergenceDiag] single-step x0 "
                  f"capture failed, so the latent diagnostics stay empty: {e}")


def compute_crop_decode_loss(
    trainer: Any,
    model_pred: torch.Tensor,
    noisy_latents: torch.Tensor,
    timesteps: torch.Tensor,
    clean_latents: torch.Tensor,
    noise_process: str,
    prediction_target: str,
    noise_scheduler: Any,
    velocity_sign: Optional[str] = None,
    alphas_cumprod_cached: Optional[torch.Tensor] = None,
    predicted_latent: Optional[torch.Tensor] = None,
    main_loss: Optional[torch.Tensor] = None,
    pixel_space: bool = False,
    crop_bounds: Optional[Tuple[int, int, int, int]] = None,
    gradient_reference: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], float]:
    """Compute crop decode auxiliary loss and log gradient norm diagnostics (Phase 3-2 & 3-3).

    Returns:
        (scaled_aux_loss_tensor, detached_raw_aux_loss)
    """
    enable = getattr(trainer, "crop_decode_loss_enable", TRAINING_DEFAULTS["crop_decode_loss_enable"])
    weight = getattr(trainer, "crop_decode_loss_weight", TRAINING_DEFAULTS["crop_decode_loss_weight"])
    crop_on = bool(enable) and float(weight or 0.0) > 0.0

    # The one producer of the diagnostics' single-step x_0: every arch that
    # reaches this op supplies one, and none of them did before.
    if not pixel_space and getattr(trainer, "convergence_diagnostics_enable", False):
        _capture_predicted_latent(
            trainer, predicted_latent,
            model_pred=model_pred, noisy_latents=noisy_latents, timesteps=timesteps,
            noise_process=noise_process, prediction_target=prediction_target,
            noise_scheduler=noise_scheduler, velocity_sign=velocity_sign,
        )
    if not crop_on:
        return None, 0.0

    vae = getattr(trainer, "vae", None)
    if vae is None and not pixel_space:
        return None, 0.0
    if pixel_space:
        if predicted_latent is None:
            raise ValueError("Native RGB crop loss requires predicted x0")
        if getattr(trainer, "crop_decode_loss_metric", TRAINING_DEFAULTS["crop_decode_loss_metric"]) == "lpips" and min(predicted_latent.shape[-2:]) < 32:
            raise ValueError("Iris LPIPS crop loss requires images at least 32 pixels per side")

    snr_min, snr_max = parse_snr_range(getattr(trainer, "crop_decode_loss_snr_range", TRAINING_DEFAULTS["crop_decode_loss_snr_range"]))
    mask = None
    if snr_min is not None or snr_max is not None:
        mask = snr_band_mask(noise_process=noise_process, timesteps=timesteps,
            noise_scheduler=noise_scheduler, snr_min=snr_min, snr_max=snr_max,
            alphas_cumprod_cached=alphas_cumprod_cached)
        if not mask.any():
            return None, 0.0

    # Lazy initialization of module on trainer (or re-init if VAE instance changed via VAE swap)
    loss_module: Optional[CropDecodeLossModule] = getattr(trainer, "_crop_decode_loss_module", None)
    if loss_module is None or getattr(loss_module, "vae", None) is not vae:
        from contextlib import nullcontext
        # Frozen perceptual-network construction must not shift Iris resume RNG.
        with torch.random.fork_rng(devices=[]) if pixel_space else nullcontext():
            loss_module = CropDecodeLossModule(
                vae=vae,
                metric=getattr(trainer, "crop_decode_loss_metric", TRAINING_DEFAULTS["crop_decode_loss_metric"]),
                margin_cells=getattr(trainer, "crop_decode_loss_margin_cells", TRAINING_DEFAULTS["crop_decode_loss_margin_cells"]),
                out_cells=getattr(trainer, "crop_decode_loss_out_cells", TRAINING_DEFAULTS["crop_decode_loss_out_cells"]),
                snr_range=getattr(trainer, "crop_decode_loss_snr_range", TRAINING_DEFAULTS["crop_decode_loss_snr_range"]),
                device=trainer.device,
            )
        trainer._crop_decode_loss_module = loss_module

    # Ensure VAE parameters are on the trainer's execution device (handles swap_onthefly CPU offload)
    if not pixel_space and hasattr(loss_module.vae, "parameters"):
        vae_p = next(loss_module.vae.parameters(), None)
        if vae_p is not None and vae_p.device != trainer.device:
            loss_module.vae.to(device=trainer.device, dtype=getattr(trainer, "vae_dtype", None))

    # SNR Band Filtering
    if mask is not None:
        # Subset batch to samples in band
        model_pred_sub = model_pred[mask]
        noisy_latents_sub = noisy_latents[mask]
        timesteps_sub = timesteps[mask]
        clean_latents_sub = clean_latents[mask]
        pred_x0_sub = predicted_latent[mask] if predicted_latent is not None else None
    else:
        model_pred_sub = model_pred
        noisy_latents_sub = noisy_latents
        timesteps_sub = timesteps
        clean_latents_sub = clean_latents
        pred_x0_sub = predicted_latent

    # Predict x0 if not supplied
    if pred_x0_sub is None:
        try:
            pred_x0_sub = predict_x0(
                noise_process=noise_process,
                prediction_target=prediction_target,
                noisy_latents=noisy_latents_sub,
                model_pred=model_pred_sub,
                timesteps=timesteps_sub,
                noise_scheduler=noise_scheduler,
                velocity_sign=velocity_sign,
            )
        except Exception as e:
            print(f"{trainer.log_prefix} [crop_decode_loss] predict_x0 failed: {e}")
            return None, 0.0

    # Ensure 4-D [B, C, H, W]
    if pred_x0_sub.ndim == 5 and pred_x0_sub.shape[2] == 1:
        pred_x0_sub = pred_x0_sub.squeeze(2)
    if clean_latents_sub.ndim == 5 and clean_latents_sub.shape[2] == 1:
        clean_latents_sub = clean_latents_sub.squeeze(2)

    # Packed VAE domains require whole-tensor denormalization before cropping.
    if pixel_space:
        pred_x0_sub = pred_x0_sub.float()
        clean_latents_sub = clean_latents_sub.detach().float()
    else:
        spec = getattr(trainer, "wiring", None)
        vae_param = next(loss_module.vae.parameters(), None)
        cast = ({"device": vae_param.device, "dtype": vae_param.dtype}
                if vae_param is not None else {})
        pred_x0_sub = denormalize(pred_x0_sub.to(**cast), loss_module.vae, spec)
        with torch.no_grad():
            clean_latents_sub = denormalize(
                clean_latents_sub.detach().to(**cast), loss_module.vae, spec)
    lat_h, lat_w = pred_x0_sub.shape[-2], pred_x0_sub.shape[-1]
    out_c = loss_module.out_cells
    margin = loss_module.margin_cells

    by0, by1, bx0, bx1 = crop_bounds if crop_bounds is not None else (0, lat_h, 0, lat_w)
    if not (0 <= by0 < by1 <= lat_h and 0 <= bx0 < bx1 <= lat_w):
        raise ValueError("Crop decode bounds must be nonempty and inside the supplied latent grid")
    c_h = min(out_c, by1 - by0)
    c_w = min(out_c, bx1 - bx0)

    # Random crop location (consistent across batch elements for efficient decode)
    max_y = by1 - by0 - c_h
    max_x = bx1 - bx0 - c_w
    y0 = by0 + (int(torch.randint(0, max_y + 1, (1,)).item()) if max_y > 0 else 0)
    x0 = bx0 + (int(torch.randint(0, max_x + 1, (1,)).item()) if max_x > 0 else 0)
    y1 = y0 + c_h
    x1 = x0 + c_w
    if pixel_space:
        pred_crop_rgb = pred_x0_sub[..., y0:y1, x0:x1]
        gt_crop_rgb = clean_latents_sub[..., y0:y1, x0:x1]
    else:
        rect = make_crop_rect(lat_h, lat_w, y0, y1, x0, x1, margin_cells=margin)
        scale = spatial_compression_of(loss_module.vae)

        # Decode predicted crop (differentiable into pred_x0_sub and model_pred_sub)
        pred_crop_rgb = decode_crop_with_context(loss_module.vae, pred_x0_sub, rect, scale=scale)

        # Decode target crop (detached GT)
        with torch.no_grad():
            gt_crop_rgb = decode_crop_with_context(loss_module.vae, clean_latents_sub, rect, scale=scale)
    # VAE Loss Bank evaluation
    bank_out = loss_module.loss_bank(pred_crop_rgb, gt_crop_rgb)
    if isinstance(bank_out, tuple):
        raw_aux_loss = bank_out[0]
    elif isinstance(bank_out, dict):
        raw_aux_loss = bank_out.get("total", bank_out.get(loss_module.metric, None))
    else:
        raw_aux_loss = bank_out

    if raw_aux_loss is None:
        raw_aux_loss = F.l1_loss(pred_crop_rgb, gt_crop_rgb)

    raw_val = raw_aux_loss.detach()
    if trainer is not None and hasattr(trainer, "log_extra_metric"):
        defer_metric = getattr(
            trainer, "defer_extra_metric", trainer.log_extra_metric)
        defer_metric("crop_decode_loss", raw_val)

    # Phase 3-3: Gradient Norm Ratio Diagnostic (||grad_aux|| / ||grad_main||)
    if main_loss is not None and hasattr(trainer, "log_extra_metric"):
        try:
            # Packed callers can retain the original prediction as the shared gradient reference.
            reference=model_pred if pixel_space else (model_pred_sub if gradient_reference is None else gradient_reference)
            g_aux = torch.autograd.grad(
                raw_aux_loss, reference,
                retain_graph=True, create_graph=False,
                allow_unused=True
            )[0]
            g_main = torch.autograd.grad(
                main_loss, reference,
                retain_graph=True, create_graph=False,
                allow_unused=True
            )[0]

            if g_aux is not None and g_main is not None:
                norm_aux = torch.linalg.norm(g_aux.flatten())
                norm_main = torch.linalg.norm(g_main.flatten())
                grad_ratio = (norm_aux / (norm_main + 1e-12)).detach()
                defer_metric("crop_decode_grad_norm_ratio", grad_ratio)
        except Exception:
            # Gradient probe is diagnostic only; non-fatal if autograd graph cannot bifurcate
            pass

    scaled_loss = raw_aux_loss * weight
    return scaled_loss, raw_val
