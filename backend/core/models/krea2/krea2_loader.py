"""Component loader for Krea 2 (single-stream MMDiT + Qwen3-VL + Qwen-Image VAE).

Loads each sub-model to CPU; pipeline.py stages them to GPU per generation phase.
Supports the weight layouts enumerated in vendor/single_file.py:

  * Diffusers folder (krea/Krea-2-Raw): transformer/ (possibly sharded),
    text_encoder/, tokenizer/, vae/, scheduler/, model_index.json.
  * A folder containing only transformer/ -> the text encoder / VAE / tokenizer are
    auto-complemented (sibling probe + env override + HF hub fallback).
  * A single-file safetensors (diffusers / raw / comfy / sushiUI TE+DiT combined).

Auto-complement env overrides: ``KREA2_TE_DIR`` (Qwen3-VL text encoder dir),
``KREA2_VAE_DIR`` (Qwen-Image VAE dir). HF hub fallbacks:
``Qwen/Qwen3-VL-4B-Instruct`` (TE + tokenizer) and ``Qwen/Qwen-Image`` subfolder
``vae``.
"""

from __future__ import annotations

from core.models.components.latent_adapter import backbone_width as alignment_backbone_width

import json
import os
from typing import Optional

import torch

from .vendor.single_file import (
    KREA2_DEFAULT_CONFIG,
    build_krea2_transformer,
    detect_config_and_variant,
    load_single_file,
    normalize_state_dict,
    reject_unsupported_quant,
)
# Reuse ideogram4's sharded-state-dict assembler and FP8-aware Qwen3-VL TE loader.
from core.models.ideogram4.ideogram4_loader import _load_component_state_dict


TE_SIBLING_NAMES = ("text_encoder", "Qwen3-VL-4B-Instruct", "qwen3-vl-4b", "qwen3_vl_4b")
VAE_SIBLING_NAMES = ("vae", "qwen-image-vae", "qwen_image_vae", "Qwen-Image-VAE")
TE_HUB_ID = "Qwen/Qwen3-VL-4B-Instruct"
VAE_HUB_ID = "Qwen/Qwen-Image"
COMPANION_METADATA_KEY = "krea2_companions"


def _read_companions(model_path: str) -> Optional[dict]:
    from core.models.common.single_file_format import read_metadata

    raw = read_metadata(model_path).get(COMPANION_METADATA_KEY)
    if raw is None:
        return None
    value = json.loads(raw)
    if (not isinstance(value, dict) or value.get("version") != 1
            or not isinstance(value.get("scheduler_config"), dict)
            or not value["scheduler_config"]):
        raise ValueError("Invalid Krea companion metadata")
    for key in ("text_encoder", "tokenizer"):
        ref = value.get(key)
        if (not isinstance(ref, dict) or ref.get("kind") not in ("local", "hub")
                or not isinstance(ref.get("path"), str) or not ref["path"]):
            raise ValueError(f"Invalid Krea {key} companion reference")
    return value


def _companion_path(ref: dict, config_name: str) -> str:
    path = ref["path"]
    if ref["kind"] == "local" and not os.path.isfile(os.path.join(path, config_name)):
        raise ValueError(f"Saved Krea companion is missing {config_name}: {path}")
    return path


def _source_reference(path: Optional[str], hub: str) -> dict:
    return {"kind": "local", "path": os.path.abspath(path)} if path else {"kind": "hub", "path": hub}


def _has_config(d: Optional[str]) -> bool:
    return bool(d) and os.path.isdir(d) and os.path.isfile(os.path.join(d, "config.json"))


def _probe_sibling(base: str, names, validator) -> Optional[str]:
    """Walk `base` and up to 4 ancestors, probing each `names` entry (and one extra
    nesting level) for a directory passing `validator`."""
    cur = os.path.dirname(base.rstrip("/\\")) if os.path.isfile(base) else base
    cur = cur.rstrip("/\\")
    for _ in range(5):
        for nm in names:
            cand = os.path.join(cur, nm)
            if validator(cand):
                return cand
            cand2 = os.path.join(cand, nm)
            if validator(cand2):
                return cand2
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt
    return None


def _resolve_te_dir(model_path: str, override: Optional[str]) -> Optional[str]:
    if override and _has_config(override):
        return override
    env = os.environ.get("KREA2_TE_DIR")
    if _has_config(env):
        return env
    # Prefer the model's own text_encoder/ subfolder when present.
    own = os.path.join(model_path, "text_encoder") if os.path.isdir(model_path) else None
    if _has_config(own):
        return own
    found = _probe_sibling(model_path, TE_SIBLING_NAMES, _has_config)
    return found  # None -> hub fallback handled by caller


def _resolve_vae_dir(model_path: str, override: Optional[str]) -> Optional[str]:
    if override and _has_config(override):
        return override
    env = os.environ.get("KREA2_VAE_DIR")
    if _has_config(env):
        return env
    own = os.path.join(model_path, "vae") if os.path.isdir(model_path) else None
    if _has_config(own):
        return own
    return _probe_sibling(model_path, VAE_SIBLING_NAMES, _has_config)


def _load_qwen3vl_text_encoder(te_dir: str, torch_dtype: torch.dtype):
    """Load the Qwen3-VL text encoder. Delegates to the ideogram4 FP8-aware loader
    when the directory is laid out as ``<parent>/text_encoder`` (its expected shape);
    otherwise loads a standard checkpoint via transformers directly."""
    from transformers import AutoModel

    parent = os.path.dirname(te_dir.rstrip("/\\"))
    if os.path.basename(te_dir.rstrip("/\\")) == "text_encoder":
        # ideogram4 loader handles both standard bf16 and weight-only FP8 Qwen3-VL.
        from core.models.ideogram4.vendor.text_encoder import load_ideogram4_text_encoder
        return load_ideogram4_text_encoder(parent, torch_dtype=torch_dtype, device="cpu")

    print(f"[Krea2Loader] Loading Qwen3-VL text encoder (standard) from: {te_dir}")
    model = AutoModel.from_pretrained(te_dir, torch_dtype=torch_dtype, trust_remote_code=True)
    model.to("cpu")
    model.eval()
    return model


# Known-good Qwen-Image VAE config (matches the official Qwen-Image repo); used to
# build the module for embedded-VAE reattach without any download. dim_mult MUST be
# a list (the encoder ctor does `[1] + dim_mult`).
_QWEN_IMAGE_VAE_CONFIG = dict(
    base_dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
    attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0,
    input_channels=3,
)


def _build_embedded_qwen_image_vae(vae_state_dict, torch_dtype: torch.dtype):
    """Build an AutoencoderKLQwenImage from the known config and reattach the
    embedded (trained) weights — no download. Zero-match raises."""
    from diffusers import AutoencoderKLQwenImage
    from core.models.common.single_file_format import reattach_embedded_weights

    vae = AutoencoderKLQwenImage(**_QWEN_IMAGE_VAE_CONFIG)
    reattach_embedded_weights(vae, vae_state_dict, "VAE")
    vae = vae.to(torch_dtype).to("cpu").eval()
    return vae


def _load_qwen_image_vae(vae_dir: Optional[str], torch_dtype: torch.dtype):
    from diffusers import AutoencoderKLQwenImage

    if vae_dir and _has_config(vae_dir):
        print(f"[Krea2Loader] Loading Qwen-Image VAE from: {vae_dir}")
        vae = AutoencoderKLQwenImage.from_pretrained(vae_dir, torch_dtype=torch_dtype, low_cpu_mem_usage=True)
    else:
        # Shared store (downloads the Apache-2.0 Qwen-Image VAE once, reused across
        # archs). Falls back to the direct hub load if the store is unavailable.
        store_dir = None
        try:
            from core.models.common.vae_store import resolve_vae_dir
            store_dir = resolve_vae_dir("qwen_image", env_var="KREA2_VAE_DIR")
        except Exception as e:
            print(f"[Krea2Loader] VAE store resolution failed ({e}); falling back to hub")
        if store_dir and _has_config(store_dir):
            print(f"[Krea2Loader] Loading Qwen-Image VAE from shared store: {store_dir}")
            vae = AutoencoderKLQwenImage.from_pretrained(store_dir, torch_dtype=torch_dtype, low_cpu_mem_usage=True)
        else:
            print(f"[Krea2Loader] Loading Qwen-Image VAE from hub: {VAE_HUB_ID} (subfolder=vae)")
            vae = AutoencoderKLQwenImage.from_pretrained(
                VAE_HUB_ID, subfolder="vae", torch_dtype=torch_dtype, low_cpu_mem_usage=True
            )
    vae.eval()
    vae.to("cpu")
    return vae


def _tokenizer_source(te_dir: Optional[str]) -> str:
    candidates = (te_dir, os.path.join(os.path.dirname(te_dir), "tokenizer")) if te_dir else ()
    return next((folder for folder in candidates
                 if os.path.isfile(os.path.join(folder, "tokenizer_config.json"))), TE_HUB_ID)


def _load_tokenizer(te_dir: Optional[str], *, source: Optional[str] = None):
    from transformers import AutoTokenizer

    src = source or _tokenizer_source(te_dir)
    print(f"[Krea2Loader] Loading tokenizer from: {src}")
    return AutoTokenizer.from_pretrained(src, trust_remote_code=True)


def _load_scheduler(model_path: str):
    from diffusers import FlowMatchEulerDiscreteScheduler

    sched_dir = os.path.join(model_path, "scheduler") if os.path.isdir(model_path) else None
    if sched_dir and os.path.isfile(os.path.join(sched_dir, "scheduler_config.json")):
        return FlowMatchEulerDiscreteScheduler.from_pretrained(sched_dir)
    # Krea 2 resolution-aware exponential time shift defaults.
    return FlowMatchEulerDiscreteScheduler(
        base_shift=0.5, max_shift=1.15,
        base_image_seq_len=256, max_image_seq_len=6400,
        use_dynamic_shifting=True,
    )


def _detect_is_distilled_dir(model_path: str) -> bool:
    idx_path = os.path.join(model_path, "model_index.json")
    if os.path.isfile(idx_path):
        try:
            with open(idx_path, encoding="utf-8") as f:
                idx = json.load(f)
            return bool(idx.get("is_distilled", False))
        except Exception:
            pass
    return "turbo" in model_path.lower() or "distill" in model_path.lower()


def _build_transformer_from_dir(model_path: str, torch_dtype: torch.dtype):
    """Build the transformer from a diffusers folder (or a transformer-only folder)."""
    transformer_dir = os.path.join(model_path, "transformer")
    if not os.path.isdir(transformer_dir):
        transformer_dir = model_path  # allow pointing directly at the transformer dir
    cfg_path = os.path.join(transformer_dir, "config.json")
    config = dict(KREA2_DEFAULT_CONFIG)
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            file_cfg = json.load(f)
        for k in KREA2_DEFAULT_CONFIG:
            if k in file_cfg:
                config[k] = file_cfg[k]

    from core.rewiring.artifacts import read_directory_topology
    from .residual_unet import restore_topology, validate_topology_identity
    topology = read_directory_topology(transformer_dir)
    if topology is not None:
        topology = validate_topology_identity(topology, config)
    state_dict = _load_component_state_dict(transformer_dir, "diffusion_pytorch_model")
    reject_unsupported_quant(transformer_dir, {}, state_dict)
    diffusers_sd, _ = normalize_state_dict(state_dict, metadata={})
    transformer = build_krea2_transformer(diffusers_sd, config, torch_dtype, topology=topology)
    restore_topology(transformer, topology)
    return transformer


def load_krea2_components(
    model_path: str,
    torch_dtype: torch.dtype = torch.bfloat16,
    te_dir: Optional[str] = None,
    vae_dir: Optional[str] = None,
    load_text_encoder: bool = True,
    companion_path: Optional[str] = None,
) -> dict:
    """Load Krea 2 components from a diffusers directory or single-file safetensors.

    Returns a component dict consumed by PipelineManager.load_model():
        {type:"krea2", transformer, scheduler, text_encoder, tokenizer, vae,
         vae_scale_factor, is_distilled, text_encoder_select_layers, patch_size,
         config}
    """
    is_single_file = os.path.isfile(model_path) and (
        model_path.endswith(".safetensors") or model_path.endswith(".safetensors.index.json")
    )

    # The VAE this checkpoint was trained with, when it is not Krea 2's own. Read
    # BEFORE the transformer is built (design §8.2, §9.1); an unresolvable
    # declaration raises rather than falling back to the Qwen-Image VAE.
    declared_vae = None
    saved_companions = None
    if is_single_file:
        from core.models.common.vae_source import load_declared_latent_io
        declared_vae = load_declared_latent_io(model_path, arch="krea2")
        saved_companions = _read_companions(model_path)
        if saved_companions is not None and load_text_encoder:
            _companion_path(saved_companions["text_encoder"], "config.json")
            _companion_path(saved_companions["tokenizer"], "tokenizer_config.json")

    embedded_te_sd = None
    embedded_vae_sd = None
    if is_single_file:
        print(f"[Krea2Loader] Loading single-file: {model_path}")
        bundle = load_single_file(model_path, torch_dtype=torch_dtype)
        transformer = bundle["transformer"]
        is_distilled = bundle["is_distilled"]
        config = bundle["config"]
        embedded_te_sd = bundle.get("text_encoder_state_dict")
        embedded_vae_sd = bundle.get("vae_state_dict")
    else:
        print(f"[Krea2Loader] Loading diffusers directory: {model_path}")
        transformer = _build_transformer_from_dir(model_path, torch_dtype)
        is_distilled = _detect_is_distilled_dir(model_path)
        config = dict(getattr(transformer, "config", KREA2_DEFAULT_CONFIG))

    if declared_vae is not None:
        # in_channels is the PACKED width (C * patch^2), which is what
        # Krea2Transformer2DModel's config means and what the resize wrote back.
        pair = getattr(transformer,"vae_latent_bridge",None)
        expected = (alignment_backbone_width(pair.declaration)
            if pair is not None else declared_vae.latent_channels) * 4
        built = int(getattr(transformer.img_in, "in_features", 0))
        if built != expected:
            raise ValueError(
                f"{model_path} declares {declared_vae.latent_channels} latent "
                f"channels (img_in should face {expected} packed features) but was "
                f"built facing {built}; refusing to load a checkpoint whose "
                f"declaration and weights disagree about the latent space")
        print(f"[Krea2Loader] Declares a non-native VAE ({declared_vae.provenance}, "
              f"{declared_vae.latent_channels}ch, {declared_vae.vae_class})")

    companion_source = companion_path or model_path
    if saved_companions is None:
        scheduler = _load_scheduler(companion_source)
    else:
        from diffusers import FlowMatchEulerDiscreteScheduler
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(saved_companions["scheduler_config"])
    if getattr(transformer,"vae_latent_bridge",None) is not None and declared_vae is None:
        raise ValueError("Aligned Krea checkpoint is missing its codec declaration")

    resolved_vae = _resolve_vae_dir(companion_source, vae_dir)
    if saved_companions is None:
        resolved_te = _resolve_te_dir(companion_source, te_dir)
        tokenizer_source = _tokenizer_source(resolved_te)
    else:
        resolved_te = saved_companions["text_encoder"]["path"]
        tokenizer_source = saved_companions["tokenizer"]["path"]

    text_encoder = None
    tokenizer = None
    if load_text_encoder:
        if embedded_te_sd is not None and resolved_te is not None:
            # sushiUI bundle: rebuild the Qwen3-VL architecture from the resolved
            # config dir and load the embedded weights.
            from transformers import AutoConfig, AutoModel
            print("[Krea2Loader] Rebuilding embedded Qwen3-VL text encoder from bundle weights...")
            te_config = AutoConfig.from_pretrained(resolved_te, trust_remote_code=True)
            text_encoder = AutoModel.from_config(te_config, trust_remote_code=True).to(torch_dtype)
            text_encoder.load_state_dict(embedded_te_sd, strict=False)
            text_encoder.eval()
        elif resolved_te is not None:
            text_encoder = _load_qwen3vl_text_encoder(resolved_te, torch_dtype)
        else:
            print(f"[Krea2Loader] Text encoder dir not found; loading from hub: {TE_HUB_ID}")
            from transformers import AutoModel
            text_encoder = AutoModel.from_pretrained(TE_HUB_ID, torch_dtype=torch_dtype, trust_remote_code=True)
            text_encoder.to("cpu").eval()
        tokenizer = _load_tokenizer(resolved_te, source=tokenizer_source)

    # Embedded (trained) VAE from a bundle_vae single-file overrides default
    # resolution; absent -> resolve companion/store VAE as before.
    if declared_vae is not None:
        # The declared VAE carries its own class and config; the Qwen-Image
        # rebuild above only knows how to reattach Qwen-Image weights.
        vae = declared_vae.load_module(torch_dtype=torch_dtype)
        pair = getattr(transformer,"vae_latent_bridge",None)
        if pair is not None:
            from core.models.components.spatial_swap import restored_image_codec
            vae,declared_vae = restored_image_codec(vae,declared_vae,pair.declaration)
        vae.to("cpu")
        vae_embedded = bool(embedded_vae_sd is not None)
        vae_source, vae_path = declared_vae.provenance, declared_vae.path
    elif embedded_vae_sd is not None:
        print("[Krea2Loader] Using embedded VAE weights from single-file bundle")
        vae = _build_embedded_qwen_image_vae(embedded_vae_sd, torch_dtype)
        vae_embedded = True
    else:
        vae = _load_qwen_image_vae(resolved_vae, torch_dtype)
        vae_embedded = False
    if declared_vae is None:
        from core.models.common.vae_store import vae_identity
        vae_source, vae_path = vae_identity(vae, embedded=vae_embedded)
    vae_scale_factor = (vae.spatial_scale_factor if hasattr(vae, "spatial_scale_factor") else declared_vae.scale_factor if declared_vae is not None else
        (2 ** len(vae.temperal_downsample) if hasattr(vae, "temperal_downsample") else 8))

    select_layers = config.get("text_encoder_select_layers") or [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]

    print(f"[Krea2Loader] Loaded Krea 2 (is_distilled={is_distilled}, vae_scale_factor={vae_scale_factor})")
    return {
        "type": "krea2",
        "transformer": transformer,
        "scheduler": scheduler,
        "text_encoder": text_encoder,
        "tokenizer": tokenizer,
        "vae": vae,
        "vae_source": vae_source,
        "vae_path": vae_path,
        "vae_scale_factor": vae_scale_factor,
        "declared_vae": declared_vae,
        "vae_identity": (None if declared_vae is None else declared_vae.facts()),
        "is_distilled": bool(is_distilled),
        "text_encoder_select_layers": list(select_layers),
        "patch_size": 2,
        "config": config,
        "companion_references": {
            "version": 1,
            "text_encoder": (saved_companions["text_encoder"] if saved_companions is not None
                             else _source_reference(resolved_te, TE_HUB_ID)),
            "tokenizer": (saved_companions["tokenizer"] if saved_companions is not None
                          else _source_reference(tokenizer_source if os.path.isdir(tokenizer_source) else None, TE_HUB_ID)),
            "scheduler_config": dict(getattr(scheduler, "config", {})),
        },
    }
