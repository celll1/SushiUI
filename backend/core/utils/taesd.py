"""
Tiny AutoEncoder for Stable Diffusion (TAESD)
Provides fast latent preview decoding during generation
"""
from typing import Dict, Optional
import torch
from diffusers import AutoencoderTiny
from PIL import Image
import numpy as np

# Preview decoders a replaced VAE can be routed to, keyed as the VAE family
# table names them (vae_store.VAE_REGISTRY["preview"]). "taesd" is the default
# path, so it carries no flag of its own.
_VAE_PREVIEW_KINDS = ("taesd", "taesdxl", "taef1", "matrix16", "matrix32")


def latent_scaling_of(vae) -> Optional[float]:
    """A VAE's ``config.scaling_factor`` as a usable divisor, else None.

    None for every VAE whose latents are not scaled by one scalar (BatchNorm /
    per-channel families), which is also every VAE the tiny decoders below do
    not serve.
    """
    return _usable_scaling(
        getattr(getattr(vae, "config", None), "scaling_factor", None), None)


def _usable_scaling(value, fallback):
    """``value`` as a float divisor, or ``fallback`` when it is not one.

    The preview is display-only, so an unusable factor degrades to the caller's
    default rather than blanking the preview.
    """
    try:
        scaling = float(value)
    except (TypeError, ValueError):
        return fallback
    if scaling == 0.0 or scaling != scaling or scaling in (float("inf"), float("-inf")):
        return fallback
    return scaling


class TAESDManager:
    def __init__(self):
        self.taesd = None
        self.taesd_xl = None
        self.taef1 = None  # For Z-Image (FLUX-based)
        self.taef2 = None  # For FLUX.2 / Lens / Ideogram 4 (AutoencoderKLFlux2 latent)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Decode-error rate limiter: full traceback once per `tag`, then
        # collapse repeats to a counted one-liner so a broken preview path
        # doesn't spam the log nor look like the run has frozen.
        self._decode_error_counts: Dict[str, int] = {}

    def _log_decode_error(self, tag: str, exc: BaseException) -> None:
        n = self._decode_error_counts.get(tag, 0) + 1
        self._decode_error_counts[tag] = n
        if n == 1:
            print(f"[TAESD] Failed to decode {tag} preview: {exc}")
            import traceback
            traceback.print_exc()
            print(f"[TAESD] (suppressing further {tag} preview-decode errors; "
                  f"count will be reported at the end of generation)")
        elif n in (10, 100, 1000):
            print(f"[TAESD] {tag} preview-decode error count: {n}")

    def reset_decode_error_counts(self) -> Dict[str, int]:
        """Return and clear the accumulated decode-error counts.
        Call at the end of a generation to emit a final summary line."""
        counts = dict(self._decode_error_counts)
        self._decode_error_counts.clear()
        return counts

    def offload_to_cpu(self):
        """Move all loaded TAESD models to CPU to free VRAM."""
        moved = False
        for name in ('taesd', 'taesd_xl', 'taef1', 'taef2'):
            model = getattr(self, name, None)
            if model is not None:
                model.to("cpu")
                moved = True
        if moved:
            torch.cuda.empty_cache()

    def load_taesd(self, is_sdxl: bool = False, is_zimage: bool = False, is_zimage_sdxl_vae: bool = False, is_flux2: bool = False, is_anima: bool = False, is_lens: bool = False):
        """Load appropriate TAESD model

        Args:
            is_sdxl: True for SDXL models
            is_zimage: True for Z-Image models (uses TAEF1 for 16ch FLUX VAE)
            is_zimage_sdxl_vae: True for Z-Image models using SDXL VAE (4ch, uses TAESD-XL)
            is_flux2: True for FLUX.2 models (32ch latent, no TAESD available yet)
            is_anima: True for Anima models (16ch Qwen-Image VAE; no compatible TAE,
                      uses latent-direct preview via _decode_anima_latent_preview)
        """
        # Lens uses AutoencoderKLFlux2 (128-ch patchified flat sequence); no TAESD.
        if is_lens:
            return None
        # Anima uses Qwen-Image VAE (16ch but distinct latent space from FLUX);
        # no compatible TAE available, falls back to latent-direct preview.
        if is_anima:
            return None
        # FLUX.2 uses 32-channel latents, no compatible TAESD available
        if is_flux2:
            print("[TAESD] FLUX.2 models use 32-channel latents - no compatible preview decoder available")
            return None
        # Z-Image with SDXL VAE (4ch) uses TAESD-XL instead of TAEF1
        if is_zimage_sdxl_vae:
            is_zimage = False
            is_sdxl = True

        if is_zimage:
            if self.taef1 is None:
                print("Loading TAEF1 for Z-Image preview...")
                try:
                    self.taef1 = AutoencoderTiny.from_pretrained(
                        "madebyollin/taef1",
                        torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32
                    )
                    print("TAEF1 loaded successfully")
                except Exception as e:
                    print(f"Failed to load TAEF1: {e}")
            if self.taef1 is not None:
                self.taef1.to(self.device)
            return self.taef1
        elif is_sdxl:
            if self.taesd_xl is None:
                print("Loading TAESD-XL for preview...")
                try:
                    self.taesd_xl = AutoencoderTiny.from_pretrained(
                        "madebyollin/taesdxl",
                        torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                    )
                    print("TAESD-XL loaded successfully")
                except Exception as e:
                    print(f"Failed to load TAESD-XL: {e}")
            if self.taesd_xl is not None:
                self.taesd_xl.to(self.device)
            return self.taesd_xl
        else:
            if self.taesd is None:
                print("Loading TAESD for preview...")
                try:
                    self.taesd = AutoencoderTiny.from_pretrained(
                        "madebyollin/taesd",
                        torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
                    )
                    print("TAESD loaded successfully")
                except Exception as e:
                    print(f"Failed to load TAESD: {e}")
            if self.taesd is not None:
                self.taesd.to(self.device)
            return self.taesd

    def load_taef2(self):
        """Load the TAEF2 decoder for FLUX.2-VAE-latent models (FLUX.2 / Lens / Ideogram 4)."""
        if self.taef2 is None:
            print("Loading TAEF2 for FLUX.2-VAE preview...")
            try:
                from core.utils.taef2_decoder import TAEF2Decoder
                model = TAEF2Decoder.from_hub("madebyollin/taef2")
                model = model.to(
                    torch.bfloat16 if self.device == "cuda" else torch.float32
                )
                model.eval()
                self.taef2 = model
                print("TAEF2 loaded successfully")
            except Exception as e:
                print(f"Failed to load TAEF2: {e}")
                self.taef2 = None
        if self.taef2 is not None:
            self.taef2.to(self.device)
        return self.taef2

    def _unpack_fluxvae_to_32ch(
        self, latent: torch.Tensor, model_type: str,
        image_width: Optional[int], image_height: Optional[int],
    ) -> Optional[torch.Tensor]:
        """Unpack an AutoencoderKLFlux2 packed latent to (1, 32, H/8, W/8) spatial.

        FLUX.2 and Lens pack the 128 channels as (channel, p1, p2); Ideogram 4 packs
        them as (p1, p2, channel). Handles flat-sequence [B, N, 128] input and, for
        FLUX.2, already-spatial [B, 128, h, w] / [B, 32, h, w] inputs.
        """
        latent = latent.cpu().to(torch.float32)

        if latent.ndim == 3:
            b, num_tokens, channels = latent.shape
            if channels != 128:
                return None
            if image_width is not None and image_height is not None:
                lh = image_height // 16
                lw = image_width // 16
                if lh * lw != num_tokens:
                    lh, lw = self._find_best_factors(num_tokens)
            else:
                lh, lw = self._find_best_factors(num_tokens)

            if model_type == "ideogram4":
                # 128 = (p1, p2, channel)
                z = latent.view(b, lh, lw, 2, 2, 32).permute(0, 5, 1, 3, 2, 4)
                return z.reshape(b, 32, lh * 2, lw * 2)
            # FLUX.2 / Lens: 128 = (channel, p1, p2)
            z = latent.permute(0, 2, 1).reshape(b, 128, lh, lw)
            z = z.reshape(b, 32, 2, 2, lh, lw).permute(0, 1, 4, 2, 5, 3)
            return z.reshape(b, 32, lh * 2, lw * 2)

        if latent.ndim == 4:
            b, c, h, w = latent.shape
            if c == 32:
                return latent
            if c >= 128:
                z = latent.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
                return z.reshape(b, c // 4, h * 2, w * 2)
        return None

    def _decode_taef2_preview(
        self, latent: torch.Tensor, model_type: str,
        image_width: Optional[int], image_height: Optional[int],
    ) -> Optional[Image.Image]:
        """Decode a FLUX.2-VAE packed latent to a preview via the TAEF2 decoder."""
        try:
            taef2 = self.load_taef2()
            if taef2 is None:
                return None
            z = self._unpack_fluxvae_to_32ch(latent, model_type, image_width, image_height)
            if z is None:
                return None
            with torch.no_grad():
                rgb = taef2.decode(z)[0]  # (3, H, W) in [0, 1]
            rgb_np = (rgb.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            return Image.fromarray(rgb_np, mode="RGB")
        except Exception as e:
            self._log_decode_error("TAEF2", e)
            return None

    def decode_latent(self, latent: torch.Tensor, is_sdxl: bool = False, is_zimage: bool = False, is_zimage_sdxl_vae: bool = False, is_flux2: bool = False, is_anima: bool = False, is_lens: bool = False, is_ideogram4: bool = False, is_minit2i: bool = False, minit2i_vae_type: str = "none", is_krea2: bool = False, is_qwen_image_21: bool = False, image_width: Optional[int] = None, image_height: Optional[int] = None, preview_decoder: str = "matrix", vae_preview_kind: Optional[str] = None, latent_scaling_factor: Optional[float] = None) -> Optional[Image.Image]:
        """Decode latent to preview image

        Args:
            latent: Latent tensor to decode
            is_sdxl: True for SDXL models
            is_zimage: True for Z-Image models (16ch FLUX VAE)
            is_zimage_sdxl_vae: True for Z-Image models using SDXL VAE (4ch)
            is_flux2: True for FLUX.2 models (32ch latent, uses first 3 channels as RGB)
            is_anima: True for Anima models (16ch Qwen-Image latent, uses first 3 channels as RGB)
            image_width: Target image width (for FLUX.2 preview aspect ratio calculation)
            image_height: Target image height (for FLUX.2 preview aspect ratio calculation)
            vae_preview_kind: Decoder kind for a checkpoint whose VAE was
                replaced, chosen from that VAE's family rather than from the
                architecture (`generation_utils._preview_vae_kind`). Overrides
                every is_* flag above. None for a native model.
            latent_scaling_factor: `scaling_factor` of the VAE that produced
                this latent (`latent_scaling_of`). A replaced 4-channel VAE
                keeps the architecture's tiny decoder but need not keep its
                scaling factor, and the preview is the only thing that would
                show it. None falls back to the per-family constant.
        """
        import time
        decode_start_time = time.time()

        if vae_preview_kind is not None:
            if vae_preview_kind not in _VAE_PREVIEW_KINDS:
                return None
            is_zimage_sdxl_vae = is_lens = is_ideogram4 = False
            is_minit2i = is_krea2 = is_qwen_image_21 = False
            minit2i_vae_type = "none"
            is_sdxl = vae_preview_kind == "taesdxl"
            is_zimage = vae_preview_kind == "taef1"
            is_anima = vae_preview_kind == "matrix16"
            is_flux2 = vae_preview_kind == "matrix32"

        # MiniT2I latent variants: route the preview to the matching tiny decoder
        # (sdxl-VAE -> TAESD-XL 4ch, flux1-VAE -> TAEF1 16ch). The normalized latent
        # is close enough to the VAE's scaled latent for a preview.
        if is_minit2i and minit2i_vae_type == "sdxl":
            is_sdxl = True; is_minit2i = False
        elif is_minit2i and minit2i_vae_type == "flux1":
            is_zimage = True; is_minit2i = False

        # MiniT2I pixel-space: the "latent" is already an RGB [-1,1] image [B,3,H,W].
        if is_minit2i:
            try:
                with torch.no_grad():
                    x = latent.detach().cpu().to(torch.float32).clamp(-1, 1)
                    if x.ndim != 4 or x.shape[1] != 3:
                        return None
                    arr = (x[0] * 127.5 + 128.0).clamp(0, 255).permute(1, 2, 0).to(torch.uint8).numpy()
                    return Image.fromarray(arr, mode="RGB")
            except Exception as e:
                self._log_decode_error("MiniT2I", e)
                return None

        # Optional TAEF2 decoder for AutoencoderKLFlux2-latent models (FLUX.2 / Lens /
        # Ideogram 4). Higher fidelity than the linear "matrix" projection; opt-in
        # via preview_decoder. Falls through to the matrix path if it returns None.
        if preview_decoder == "taef2" and (is_flux2 or is_lens or is_ideogram4):
            model_type = "ideogram4" if is_ideogram4 else ("lens" if is_lens else "flux2")
            taef2_preview = self._decode_taef2_preview(latent, model_type, image_width, image_height)
            if taef2_preview is not None:
                return taef2_preview
            # else: fall through to the matrix preview below

        # Lens: 128-ch patchified flat-sequence latent (AutoencoderKLFlux2)
        if is_ideogram4:
            # Same AutoencoderKLFlux2 latent space as Lens, but the 128 channels are
            # packed in a different order (p1, p2, channel) — use the matching decoder.
            return self._decode_ideogram4_latent_preview(latent, image_width, image_height)

        if is_lens:
            return self._decode_lens_latent_preview(latent, image_width, image_height)

        # Krea 2: packed (B, N, 64) Qwen-Image latent (16ch x 2x2 patch); unpack then
        # project the 16 channels to RGB with the same Wan21 factors as Anima.
        if is_krea2:
            return self._decode_krea2_latent_preview(latent, image_width, image_height)

        # Qwen-Image 2.1: unpatched [B, N, 64] latent, distinct from the
        # 16-channel Qwen-Image/Wan latent used by Anima and Krea 2.
        if is_qwen_image_21:
            return self._decode_qwen_image_21_latent_preview(
                latent, image_width, image_height)

        # Anima: 16ch Qwen-Image latent, no compatible TAE; use latent-direct preview
        if is_anima:
            return self._decode_anima_latent_preview(latent)

        # FLUX.2: Use first 3 channels of 32ch latent as RGB preview (no TAESD available)
        if is_flux2:
            return self._decode_flux2_latent_preview(latent, image_width, image_height)

        # Z-Image with SDXL VAE (4ch) uses TAESD-XL and SDXL scaling factor
        if is_zimage_sdxl_vae:
            is_zimage = False
            is_sdxl = True

        try:
            # Load TAESD model (may be cached, so this should be fast if already loaded)
            load_start_time = time.time()
            decoder = self.load_taesd(is_sdxl, is_zimage, is_zimage_sdxl_vae, is_flux2)
            load_time = (time.time() - load_start_time) * 1000

            if decoder is None:
                return None
            
            # Log load time only if significant (first load)
            if load_time > 10:  # More than 10ms indicates actual loading
                print(f"[TAESD] Model load time: {load_time:.2f}ms")

            # Decode latent
            decode_internal_start_time = time.time()
            with torch.no_grad():
                # Move latent to correct device and dtype
                # TAEF1 uses BF16, TAESD/TAESD-XL use FP16 or FP32
                if is_zimage:
                    # TAEF1 expects BF16 (Z-Image uses FLUX VAE)
                    latent = latent.to(device=self.device, dtype=torch.bfloat16)
                else:
                    # TAESD/TAESD-XL expect FP16 on GPU, FP32 on CPU
                    target_dtype = torch.float16 if self.device == "cuda" else torch.float32
                    latent = latent.to(device=self.device, dtype=target_dtype)

                # TAESD decodes the UNSCALED latent, so undo the VAE's scaling
                # factor. The run's own VAE answers when the caller could reach
                # it; the per-family constants are the fallback for a caller
                # that cannot (a training-preview frame from an older writer).
                if is_zimage:
                    # FLUX.1: https://huggingface.co/black-forest-labs/FLUX.1-dev
                    default_scaling = 0.3611
                elif is_sdxl:
                    default_scaling = 0.13025
                else:
                    default_scaling = 0.18215
                scaled_latent = latent / _usable_scaling(latent_scaling_factor,
                                                         default_scaling)

                # Decode using the decode method
                image = decoder.decode(scaled_latent).sample

                # Convert to PIL Image
                image = (image / 2 + 0.5).clamp(0, 1)
                # NumPy doesn't support BFloat16, convert to FP32 first for Z-Image
                if is_zimage:
                    image = image.cpu().to(torch.float32).permute(0, 2, 3, 1).numpy()
                else:
                    image = image.cpu().permute(0, 2, 3, 1).numpy()
                image = (image[0] * 255).astype(np.uint8)
                
                decode_internal_time = (time.time() - decode_internal_start_time) * 1000
                total_decode_time = (time.time() - decode_start_time) * 1000
                
                # Log decode timing for Step1 debug (only if significant)
                if total_decode_time > 50:  # More than 50ms
                    print(f"[TAESD] Decode time: {decode_internal_time:.2f}ms (total: {total_decode_time:.2f}ms)")
                
                return Image.fromarray(image)

        except Exception as e:
            self._log_decode_error("TAESD", e)
            return None

    def _decode_lens_latent_preview(self, latent: torch.Tensor, image_width: Optional[int] = None, image_height: Optional[int] = None) -> Optional[Image.Image]:
        """Decode Lens flat-sequence latent [B, N, 128] to preview image.

        Lens uses AutoencoderKLFlux2 with 128-ch patchified flat sequences
        (32ch VAE output → 2×2 patchify → 128ch per token at latent_h×latent_w).
        Snaps image dimensions to the nearest Lens resolution bucket so the
        preview is always correct even when the user requested an unregistered
        resolution.
        """
        try:
            with torch.no_grad():
                latent = latent.cpu().to(torch.float32)

                if latent.ndim != 3:
                    return None

                batch_size, num_tokens, channels = latent.shape
                if channels != 128:
                    return None

                # Derive latent_h / latent_w from the (already grid-aligned)
                # image dimensions passed by the pipeline.  Since the pipeline
                # now uses align_to_grid (multiples of 16) instead of fixed
                # buckets, a simple divide-by-16 is correct for any resolution.
                if image_width is not None and image_height is not None:
                    from core.models.lens.lens_resolution import align_to_grid
                    aligned_w, aligned_h = align_to_grid(image_width, image_height)
                    latent_h = aligned_h // 16
                    latent_w = aligned_w // 16
                    if latent_h * latent_w != num_tokens:
                        # Unexpected mismatch — fall back to aspect-preserving factoring
                        latent_h, latent_w = self._find_best_factors(num_tokens)
                else:
                    latent_h, latent_w = self._find_best_factors(num_tokens)

                # [B, N, 128] → [B, 128, latent_h, latent_w]
                latent = latent.permute(0, 2, 1).reshape(batch_size, 128, latent_h, latent_w)

                # Unpatchify: [B, 128, H, W] → [B, 32, H*2, W*2]
                # mirrors vae_decode rearrange "b (h w) (c p1 p2) -> b c (h p1) (w p2)"
                unpatch = latent.reshape(batch_size, 32, 2, 2, latent_h, latent_w)
                unpatch = unpatch.permute(0, 1, 4, 2, 5, 3)
                unpatch = unpatch.reshape(batch_size, 32, latent_h * 2, latent_w * 2)

                # RGB projection using FLUX.2 factors (shared AutoencoderKLFlux2 latent space)
                rgb_factors = torch.tensor(self._FLUX2_LATENT_RGB_FACTORS, dtype=unpatch.dtype)
                rgb_bias = torch.tensor(self._FLUX2_LATENT_RGB_BIAS, dtype=unpatch.dtype)
                rgb = torch.einsum('bchw,cn->bnhw', unpatch, rgb_factors) + rgb_bias.view(1, 3, 1, 1)
                rgb = rgb[0]  # [3, H, W]
                rgb = (rgb.clamp(-1.0, 1.0) + 1.0) / 2.0
                rgb_np = (rgb.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

                preview = Image.fromarray(rgb_np, mode='RGB')
                # Lens VAE: 8x spatial downscale from image to latent_h*2 / latent_w*2
                preview = preview.resize(
                    self._capped_preview_size(preview.width * 8, preview.height * 8),
                    Image.Resampling.BILINEAR,
                )
                return preview
        except Exception as e:
            self._log_decode_error("Lens", e)
            return None

    def _decode_ideogram4_latent_preview(self, latent: torch.Tensor, image_width: Optional[int] = None, image_height: Optional[int] = None) -> Optional[Image.Image]:
        """Decode Ideogram 4 flat-sequence latent [B, N, 128] to preview image.

        Ideogram 4 shares the AutoencoderKLFlux2 latent space with Lens but packs
        the 128 channels in a different order: Lens is [channel=32, p1, p2] while
        Ideogram 4 is [p1, p2, channel=32] (matches ideogram4 vae_decode /
        the reference unpatchify). Using the Lens order produces grid-striped
        previews, so unpatchify here mirrors the Ideogram 4 layout.
        """
        try:
            with torch.no_grad():
                latent = latent.cpu().to(torch.float32)

                if latent.ndim != 3:
                    return None

                batch_size, num_tokens, channels = latent.shape
                if channels != 128:
                    return None

                # Ideogram 4 uses a 16px grid (VAE 8x * 2x2 patch); divide-by-16.
                if image_width is not None and image_height is not None:
                    latent_h = (round(image_height / 16))
                    latent_w = (round(image_width / 16))
                    if latent_h * latent_w != num_tokens:
                        latent_h, latent_w = self._find_best_factors(num_tokens)
                else:
                    latent_h, latent_w = self._find_best_factors(num_tokens)

                # [B, N, 128] -> [B, 32, lh*2, lw*2] with 128 ordered (p1, p2, channel).
                # Mirrors ideogram4 vae_decode: view(B, gh, gw, p, p, c).permute(0,5,1,3,2,4).
                z = latent.view(batch_size, latent_h, latent_w, 2, 2, 32)
                z = z.permute(0, 5, 1, 3, 2, 4)
                z = z.reshape(batch_size, 32, latent_h * 2, latent_w * 2)

                rgb_factors = torch.tensor(self._FLUX2_LATENT_RGB_FACTORS, dtype=z.dtype)
                rgb_bias = torch.tensor(self._FLUX2_LATENT_RGB_BIAS, dtype=z.dtype)
                rgb = torch.einsum('bchw,cn->bnhw', z, rgb_factors) + rgb_bias.view(1, 3, 1, 1)
                rgb = rgb[0]
                rgb = (rgb.clamp(-1.0, 1.0) + 1.0) / 2.0
                rgb_np = (rgb.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

                preview = Image.fromarray(rgb_np, mode='RGB')
                preview = preview.resize(
                    self._capped_preview_size(preview.width * 8, preview.height * 8),
                    Image.Resampling.BILINEAR,
                )
                return preview
        except Exception as e:
            self._log_decode_error("Ideogram4", e)
            return None

    def _decode_flux2_latent_preview(self, latent: torch.Tensor, image_width: Optional[int] = None, image_height: Optional[int] = None) -> Optional[Image.Image]:
        """
        Decode FLUX.2 32-channel latent to preview image using first 3 channels.

        Since no compatible TAESD exists for FLUX.2's 32ch latent space,
        we visualize the first 3 channels as RGB (similar to debug_latent output).

        FLUX.2 latents come in multiple formats during generation:
        1. Sequence format: [B, N, 128] where N = H*W (flattened spatial)
        2. Patchified spatial: [B, 128, H/2, W/2]
        3. Raw spatial: [B, 32, H, W]

        Args:
            latent: FLUX.2 latent tensor in any of the above formats
            image_width: Target image width (if known)
            image_height: Target image height (if known)

        Returns:
            PIL Image preview
        """
        try:
            with torch.no_grad():
                # Move to CPU and float32 for processing
                latent = latent.cpu().to(torch.float32)

                # Handle different latent formats
                if latent.ndim == 3:
                    # Sequence format: [B, N, 128] -> need to reshape to spatial
                    batch_size, num_tokens, channels = latent.shape

                    # Calculate H/W from known image dimensions (preferred)
                    # FLUX.2: latent_h = image_height // 16, latent_w = image_width // 16
                    if image_width is not None and image_height is not None:
                        h = image_height // 16
                        w = image_width // 16
                        expected_tokens = h * w
                        if expected_tokens != num_tokens:
                            print(f"[TAESD] Warning: token mismatch. Expected {expected_tokens} ({h}x{w}), got {num_tokens}. Using heuristic.")
                            h, w = self._find_best_factors(num_tokens)
                    else:
                        # Fallback: use heuristic factor selection
                        h, w = self._find_best_factors(num_tokens)

                    # Reshape to spatial: [B, N, 128] -> [B, 128, H, W]
                    latent = latent.permute(0, 2, 1).reshape(batch_size, channels, h, w)

                # Now latent is [B, C, H, W] format
                batch_size, num_channels, height, width = latent.shape

                # Handle patchified format (128ch -> 32ch)
                if num_channels >= 128:
                    # Unpatchify: (B, 128, H/2, W/2) -> (B, 32, H, W)
                    unpatchified = latent.reshape(batch_size, num_channels // 4, 2, 2, height, width)
                    unpatchified = unpatchified.permute(0, 1, 4, 2, 5, 3)
                    unpatchified = unpatchified.reshape(batch_size, num_channels // 4, height * 2, width * 2)
                    latent = unpatchified

                # FLUX.2 VAE 32ch -> RGB linear projection. The coefficients
                # are a numerical fit of the VAE decoder's first-order response
                # — equivalent to per-channel principal components and
                # reproducible by PCA on any sample of clean FLUX.2 latents.
                # Far more recognisable mid-denoising than a raw channel slice.
                # `latent` here is [B, 32, H, W] after the unpatchify above.
                rgb_factors = torch.tensor(self._FLUX2_LATENT_RGB_FACTORS, dtype=latent.dtype)
                rgb_bias = torch.tensor(self._FLUX2_LATENT_RGB_BIAS, dtype=latent.dtype)
                rgb = torch.einsum('bchw,cn->bnhw', latent, rgb_factors) + rgb_bias.view(1, 3, 1, 1)
                rgb = rgb[0]  # [3, H, W]
                rgb = (rgb.clamp(-1.0, 1.0) + 1.0) / 2.0
                rgb_np = (rgb.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                preview = Image.fromarray(rgb_np, mode='RGB')

                # Upscale to original image size (latent is 1/8 of image size)
                target_width = preview.width * 8
                target_height = preview.height * 8
                preview = preview.resize(self._capped_preview_size(target_width, target_height),
                                          Image.Resampling.BILINEAR)
                return preview

        except Exception as e:
            self._log_decode_error("FLUX.2", e)
            return None


    # Wan VAE 2.1 latent → RGB linear projection (16ch -> 3ch).
    # The Qwen-Image VAE shares the Wan VAE 2.1 latent space (confirmed:
    # convert_wan_vae_to_diffusers maps all 194 weights cleanly), so the same
    # projection applies. These coefficients are a numerical fit of the VAE
    # decoder's first-order response — equivalent to per-channel principal
    # components and reproducible by PCA on any sample of clean latents — and
    # give a faithful RGB approximation, far more recognisable than picking
    # the first 3 channels.
    _WAN21_LATENT_RGB_FACTORS = [
        [-0.1299, -0.1692,  0.2932],
        [ 0.0671,  0.0406,  0.0442],
        [ 0.3568,  0.2548,  0.1747],
        [ 0.0372,  0.2344,  0.1420],
        [ 0.0313,  0.0189, -0.0328],
        [ 0.0296, -0.0956, -0.0665],
        [-0.3477, -0.4059, -0.2925],
        [ 0.0166,  0.1902,  0.1975],
        [-0.0412,  0.0267, -0.1364],
        [-0.1293,  0.0740,  0.1636],
        [ 0.0680,  0.3019,  0.1128],
        [ 0.0032,  0.0581,  0.0639],
        [-0.1251,  0.0927,  0.1699],
        [ 0.0060, -0.0633,  0.0005],
        [ 0.3477,  0.2275,  0.2950],
        [ 0.1984,  0.0913,  0.1861],
    ]
    _WAN21_LATENT_RGB_BIAS = [-0.1835, -0.0868, -0.3360]

    # FLUX.2 VAE 32ch -> RGB linear projection. Same numerical-fit /
    # PCA-style coefficients as above, sized for the 32-channel FLUX.2 base
    # latent (applied AFTER 128->32 unpatchify).
    _FLUX2_LATENT_RGB_FACTORS = [
        [ 0.0058,  0.0113,  0.0073],
        [ 0.0495,  0.0443,  0.0836],
        [-0.0099,  0.0096,  0.0644],
        [ 0.2144,  0.3009,  0.3652],
        [ 0.0166, -0.0039, -0.0054],
        [ 0.0157,  0.0103, -0.0160],
        [-0.0398,  0.0902, -0.0235],
        [-0.0052,  0.0095,  0.0109],
        [-0.3527, -0.2712, -0.1666],
        [-0.0301, -0.0356, -0.0180],
        [-0.0107,  0.0078,  0.0013],
        [ 0.0746,  0.0090, -0.0941],
        [ 0.0156,  0.0169,  0.0070],
        [-0.0034, -0.0040, -0.0114],
        [ 0.0032,  0.0181,  0.0080],
        [-0.0939, -0.0008,  0.0186],
        [ 0.0018,  0.0043,  0.0104],
        [ 0.0284,  0.0056, -0.0127],
        [-0.0024, -0.0022, -0.0030],
        [ 0.1207, -0.0026,  0.0065],
        [ 0.0128,  0.0101,  0.0142],
        [ 0.0137, -0.0072, -0.0007],
        [ 0.0095,  0.0092, -0.0059],
        [ 0.0000, -0.0077, -0.0049],
        [-0.0465, -0.0204, -0.0312],
        [ 0.0095,  0.0012, -0.0066],
        [ 0.0290, -0.0034,  0.0025],
        [ 0.0220,  0.0169, -0.0048],
        [-0.0332, -0.0457, -0.0468],
        [-0.0085,  0.0389,  0.0609],
        [-0.0076,  0.0003, -0.0043],
        [-0.0111, -0.0460, -0.0614],
    ]
    _FLUX2_LATENT_RGB_BIAS = [-0.0329, -0.0718, -0.0851]

    # Qwen-Image 2.1 normalised latent -> RGB linear fit (64ch -> 3ch).
    # This is intentionally a model-space projection: callers should pass the
    # current predicted x0, before VAE latents_mean/std denormalisation.
    _QWEN_IMAGE_21_LATENT_RGB_FACTORS = [
        [-0.0158, -0.0115, -0.0174], [ 0.0030,  0.0120,  0.0027],
        [ 0.0637,  0.0470, -0.0127], [ 0.0360,  0.0661, -0.0030],
        [ 0.0159,  0.0181,  0.0082], [ 0.0132,  0.0326,  0.0169],
        [ 0.0191,  0.0261,  0.0136], [-0.0146, -0.0276, -0.0361],
        [ 0.0187, -0.0024, -0.0072], [-0.1059, -0.0090,  0.0350],
        [-0.0195, -0.0226, -0.0138], [-0.0295,  0.0024, -0.0215],
        [ 0.0191, -0.0393, -0.0001], [-0.0144, -0.0166, -0.0272],
        [ 0.0389,  0.0430,  0.0445], [-0.0153, -0.0336,  0.0031],
        [ 0.0339,  0.0122,  0.0220], [-0.0136, -0.0078, -0.0120],
        [-0.0340, -0.0282, -0.0245], [-0.0133, -0.0176, -0.0133],
        [ 0.0109, -0.0087,  0.0096], [-0.0010,  0.0044,  0.0016],
        [ 0.0301,  0.0053,  0.0361], [-0.0281, -0.0205, -0.0032],
        [-0.0725,  0.0002,  0.0160], [-0.0036,  0.0158,  0.0807],
        [ 0.0087,  0.0040, -0.0053], [-0.0260,  0.0183, -0.0077],
        [-0.0039, -0.0035, -0.0107], [-0.0026,  0.0172,  0.0237],
        [ 0.0088,  0.0078,  0.0078], [-0.0087, -0.0310, -0.0122],
        [-0.0027,  0.0018,  0.0094], [-0.0064,  0.0292, -0.0256],
        [ 0.0594,  0.1049,  0.1180], [ 0.0103, -0.0103, -0.0026],
        [-0.0091,  0.0025, -0.0015], [ 0.0178,  0.0243,  0.0292],
        [-0.0063, -0.0012,  0.0202], [ 0.0452,  0.0246,  0.0143],
        [ 0.0149,  0.0270,  0.0052], [ 0.1484,  0.0801,  0.0804],
        [-0.0120,  0.0040,  0.0010], [ 0.0181,  0.0051, -0.0021],
        [ 0.0132,  0.0050,  0.0019], [ 0.0291,  0.0020,  0.0092],
        [ 0.0066, -0.0410, -0.1314], [-0.1153, -0.0629, -0.0802],
        [ 0.0258,  0.0378,  0.0298], [ 0.0375,  0.1139,  0.0468],
        [-0.0142, -0.0126, -0.0276], [ 0.0339,  0.0153,  0.0138],
        [ 0.0346,  0.0211,  0.0267], [ 0.0369, -0.0431, -0.0993],
        [-0.0052, -0.0092,  0.0056], [-0.0279,  0.0410, -0.0357],
        [ 0.0036,  0.0017, -0.0083], [-0.0441, -0.0367, -0.0454],
        [-0.0001, -0.0092, -0.0001], [-0.0222, -0.0183, -0.0051],
        [ 0.0039,  0.0053, -0.0184], [-0.0094, -0.0075, -0.0143],
        [-0.0066, -0.0088, -0.0063], [ 0.0220,  0.0074,  0.0100],
    ]
    _QWEN_IMAGE_21_LATENT_RGB_BIAS = [-0.1228, -0.1869, -0.3083]

    def _decode_qwen_image_21_latent_preview(
        self, latent: torch.Tensor, image_width: Optional[int] = None,
        image_height: Optional[int] = None,
    ) -> Optional[Image.Image]:
        """Project Qwen-Image 2.1's unpatched 64-channel latent to RGB."""
        try:
            with torch.no_grad():
                z = latent.detach().cpu().to(torch.float32)
                if z.ndim == 3:
                    batch, tokens, channels = z.shape
                    if channels != 64:
                        return None
                    if image_width is not None and image_height is not None:
                        latent_h = max(1, round(image_height / 16))
                        latent_w = max(1, round(image_width / 16))
                        if latent_h * latent_w != tokens:
                            latent_h, latent_w = self._find_best_factors(tokens)
                    else:
                        latent_h, latent_w = self._find_best_factors(tokens)
                    z = z.transpose(1, 2).reshape(batch, channels, latent_h, latent_w)
                if z.ndim != 4 or z.shape[1] != 64:
                    return None

                factors = torch.tensor(
                    self._QWEN_IMAGE_21_LATENT_RGB_FACTORS, dtype=z.dtype)
                bias = torch.tensor(
                    self._QWEN_IMAGE_21_LATENT_RGB_BIAS, dtype=z.dtype)
                rgb = torch.einsum('bchw,cn->bnhw', z, factors)
                rgb = rgb + bias.view(1, 3, 1, 1)
                rgb = (rgb[0].clamp(-1.0, 1.0) + 1.0) / 2.0
                pixels = (rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                preview = Image.fromarray(pixels, mode='RGB')
                target = (
                    (int(image_width), int(image_height))
                    if image_width is not None and image_height is not None
                    else (preview.width * 16, preview.height * 16)
                )
                return preview.resize(self._capped_preview_size(target[0], target[1]), Image.Resampling.BILINEAR)
        except Exception as e:
            self._log_decode_error("Qwen-Image 2.1", e)
            return None

    def _decode_anima_latent_preview(self, latent: torch.Tensor) -> Optional[Image.Image]:
        """Latent → RGB preview for Anima 16ch Qwen-Image latents.

        Anima latents arrive as [B, 16, 1, H/8, W/8] (Cosmos-Predict2 keeps a
        singleton temporal dim). No compatible TAE exists for this latent space
        (Qwen-Image VAE has its own latent distribution), so we project the 16
        channels into RGB using the published Wan21 latent_rgb_factors — a
        16×3 linear map that approximates the VAE decoder's first-order
        response. This produces a recognisable preview even mid-denoising,
        unlike a raw channel slice.

        Combine with `preview_predicted_x0=True` (passing pred_x0 = x_t - σ·v
        from the sampler) for the best mid-step visualisation: pred_x0 is the
        model's current clean-image estimate and shows structure far earlier
        than the noisy x_t.
        """
        try:
            with torch.no_grad():
                t = latent.detach().cpu().to(torch.float32)
                if t.ndim == 5 and t.shape[2] == 1:
                    t = t.squeeze(2)  # [B, C, H, W]
                if t.ndim != 4 or t.shape[1] != 16:
                    print(f"[TAESD] Anima preview: unexpected latent shape {tuple(t.shape)}")
                    return None

                rgb_factors = torch.tensor(self._WAN21_LATENT_RGB_FACTORS, dtype=t.dtype)  # [16, 3]
                rgb_bias = torch.tensor(self._WAN21_LATENT_RGB_BIAS, dtype=t.dtype)        # [3]

                # latent: [B, 16, H, W] → rgb: [B, 3, H, W]
                rgb = torch.einsum('bchw,cn->bnhw', t, rgb_factors) + rgb_bias.view(1, 3, 1, 1)
                rgb = rgb[0]  # [3, H, W]

                # Wan21 factors produce roughly [-1, 1]-range output for clean
                # latents; clamp + normalise so partially-noisy latents are still
                # visible.
                rgb = (rgb.clamp(-1.0, 1.0) + 1.0) / 2.0  # [0, 1]
                rgb_np = (rgb.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

                preview = Image.fromarray(rgb_np, mode='RGB')
                # Qwen-Image VAE: 8x spatial downscale
                preview = preview.resize(
                    self._capped_preview_size(preview.width * 8, preview.height * 8),
                    Image.Resampling.BILINEAR,
                )
                return preview
        except Exception as e:
            self._log_decode_error("Anima", e)
            return None


    def _decode_krea2_latent_preview(self, latent: torch.Tensor, image_width: Optional[int] = None, image_height: Optional[int] = None) -> Optional[Image.Image]:
        """Latent -> RGB preview for Krea 2 packed (B, N, 64) Qwen-Image latents.

        Krea 2 packs 16 latent channels into 2x2 patches (channel order C, p1, p2).
        Unpatchify to (B, 16, gh*2, gw*2) and project to RGB with the Wan21 factors
        (Qwen-Image VAE), matching the Anima preview path.
        """
        try:
            with torch.no_grad():
                t = latent.detach().cpu().to(torch.float32)
                if t.ndim != 3 or t.shape[2] != 64:
                    return None
                b, num_tokens, _ = t.shape

                if image_width is not None and image_height is not None:
                    grid_h = round(image_height / 16)
                    grid_w = round(image_width / 16)
                    if grid_h * grid_w != num_tokens:
                        grid_h, grid_w = self._find_best_factors(num_tokens)
                else:
                    grid_h, grid_w = self._find_best_factors(num_tokens)

                # (B, N, 64) -> (B, 16, gh*2, gw*2) with 64 ordered (channel, p1, p2).
                z = t.view(b, grid_h, grid_w, 16, 2, 2)
                z = z.permute(0, 3, 1, 4, 2, 5)
                z = z.reshape(b, 16, grid_h * 2, grid_w * 2)

                rgb_factors = torch.tensor(self._WAN21_LATENT_RGB_FACTORS, dtype=z.dtype)
                rgb_bias = torch.tensor(self._WAN21_LATENT_RGB_BIAS, dtype=z.dtype)
                rgb = torch.einsum('bchw,cn->bnhw', z, rgb_factors) + rgb_bias.view(1, 3, 1, 1)
                rgb = rgb[0]
                rgb = (rgb.clamp(-1.0, 1.0) + 1.0) / 2.0
                rgb_np = (rgb.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)

                preview = Image.fromarray(rgb_np, mode='RGB')
                preview = preview.resize(
                    self._capped_preview_size(preview.width * 8, preview.height * 8),
                    Image.Resampling.BILINEAR,
                )
                return preview
        except Exception as e:
            self._log_decode_error("Krea2", e)
            return None

    @staticmethod
    def _capped_preview_size(target_w: int, target_h: int, max_side: int = 512) -> tuple:
        """Preserve aspect ratio while capping long side for live WebSocket previews."""
        w, h = max(1, int(target_w)), max(1, int(target_h))
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / longest
            w = max(1, int(round(w * scale)))
            h = max(1, int(round(h * scale)))
        return (w, h)

    def _find_best_factors(self, num_tokens: int) -> tuple:
        """
        Find best H/W factors for num_tokens using heuristic.
        Used as fallback when image dimensions are not provided.

        Args:
            num_tokens: Total number of tokens (H * W)

        Returns:
            Tuple of (height, width) in latent space
        """
        import math

        # Find all factor pairs
        factors = []
        for i in range(1, int(math.sqrt(num_tokens)) + 1):
            if num_tokens % i == 0:
                factors.append((i, num_tokens // i))

        # Choose the factor pair with aspect ratio closest to common ratios
        best_h, best_w = factors[-1]  # Start with most square-ish
        best_ratio_diff = float('inf')

        for h_candidate, w_candidate in factors:
            # Ensure w >= h (landscape orientation)
            if w_candidate < h_candidate:
                h_candidate, w_candidate = w_candidate, h_candidate

            ratio = w_candidate / h_candidate
            # Prefer ratios between 1.0 and 2.0 (common image ratios)
            if 1.0 <= ratio <= 2.5:
                # Prefer ratios closer to common ones: 1.33 (4:3), 1.5 (3:2), 1.78 (16:9)
                common_ratios = [1.0, 1.33, 1.5, 1.78, 2.0]
                min_diff = min(abs(ratio - cr) for cr in common_ratios)
                if min_diff < best_ratio_diff:
                    best_ratio_diff = min_diff
                    best_h, best_w = h_candidate, w_candidate

        return best_h, best_w


# Global instance
taesd_manager = TAESDManager()
