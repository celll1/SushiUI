"""Loader for Anima models (DiT + Qwen3 text encoder + Qwen-Image VAE).

Supports two distribution formats:
  1. Split-files layout (HuggingFace official):
       <root>/split_files/diffusion_models/*.safetensors  -> DiT
       <root>/split_files/text_encoders/qwen_3_*.safetensors -> Qwen3 weights
       <root>/split_files/vae/qwen_image_vae*.safetensors -> Qwen-Image VAE
  2. Single DiT safetensors (derivatives like OOO_Anima):
       text encoder and VAE must be auto-discovered or specified.
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors import safe_open

from .anima_models import Anima, ANIMA_DIT_CONFIG
from .discovery import (
    QWEN3_TE_PATTERNS, QWEN_VAE_PATTERNS, ANIMA_KEY_SIGNATURES,
    _strip_net_prefix, is_anima_state_dict_keys, is_anima_safetensors,
    detect_anima_split_layout, _find_first, inspect_anima_component_candidate,
)


# Known-good Qwen-Image VAE config (matches the official Qwen-Image repo).
# dim_mult MUST be a list, not a tuple — the encoder's __init__ does `[1] + dim_mult`.
QWEN_IMAGE_VAE_CONFIG = dict(
    base_dim=96,
    z_dim=16,
    dim_mult=[1, 2, 4, 4],
    num_res_blocks=2,
    attn_scales=[],
    temperal_downsample=[False, True, True],
    dropout=0.0,
    input_channels=3,
)


def discover_anima_components(dit_path: str, models_root: Optional[str] = None,
                              text_encoder_override: Optional[str] = None,
                              vae_override: Optional[str] = None) -> Dict[str, Optional[str]]:
    """Find Qwen3 text encoder + Qwen-Image VAE for a given DiT path.

    Search order:
      1. explicit overrides
      2. split-files layout next to the DiT
      3. <models_root>/text_encoders/, <models_root>/vae/
      4. compatible sibling files, then configured model roots (TE only)
    """
    out = {"dit": dit_path, "text_encoder": text_encoder_override, "vae": vae_override}

    split = detect_anima_split_layout(dit_path)
    if split:
        if not out["text_encoder"]:
            out["text_encoder"] = split.get("text_encoder")
        if not out["vae"]:
            out["vae"] = split.get("vae")

    search_dirs: List[Path] = []
    if models_root:
        search_dirs.append(Path(models_root) / "text_encoders")
        search_dirs.append(Path(models_root) / "vae")
        search_dirs.append(Path(models_root) / "anima_components")
    # Sibling of the dit file as a last resort
    dit_p = Path(dit_path)
    if dit_p.is_file():
        search_dirs.append(dit_p.parent)

    if not out["text_encoder"]:
        for d in search_dirs:
            f = _find_first(d, QWEN3_TE_PATTERNS)
            if f:
                out["text_encoder"] = str(f)
                break
    if not out["vae"]:
        for d in search_dirs:
            f = _find_first(d, QWEN_VAE_PATTERNS)
            if f:
                out["vae"] = str(f)
                break

    if not out["text_encoder"]:
        from core.models.common.model_root import configured_model_roots
        matches = {}
        for root in configured_model_roots(models_root):
            for subdir in ("text_encoders", "anima_components", "split_files/text_encoders",
                           "anima/split_files/text_encoders", "anima/text_encoders", ""):
                candidate = _find_first(Path(root) / subdir, QWEN3_TE_PATTERNS)
                if candidate:
                    matches[os.path.normcase(os.path.realpath(candidate))] = str(candidate)
        if len(matches) > 1:
            raise ValueError("Multiple compatible Anima Qwen3 encoders found; select text_encoder_path explicitly")
        if matches:
            out["text_encoder"] = next(iter(matches.values()))
    return out


# -------- Loading ----------

def anima_state_dict_is_quantized(sd: Dict[str, torch.Tensor]) -> Tuple[bool, bool]:
    """``(has_int8, has_fp8)`` for an already-``net.``-stripped Anima DiT state dict.

    Exposed so callers that must know BEFORE building the model -- above all
    ``vram_optimization._anima_quantize_fp8``, which must not re-quantize an
    already-quantized DiT -- can ask without importing the vendor modules
    themselves.
    """
    try:
        from core.models.ideogram4.vendor.int8_linear import is_int8_state_dict
        from core.models.ideogram4.vendor.fp8_linear import is_fp8_state_dict
    except Exception as e:
        print(f"[AnimaLoader] weight-only quant detection unavailable ({e}); "
              f"treating the checkpoint as unquantized")
        return False, False
    return bool(is_int8_state_dict(sd)), bool(is_fp8_state_dict(sd))


def _swap_quantized_linears(model, sd: Dict[str, torch.Tensor], dtype: torch.dtype) -> int:
    """Replace ``nn.Linear``s that have a quantized saved weight. Returns the count.

    A no-op (and silent) on an ordinary bf16 checkpoint, which is every Anima
    checkpoint that ships today.
    """
    has_int8, has_fp8 = anima_state_dict_is_quantized(sd)
    if not (has_int8 or has_fp8):
        return 0
    from core.models.ideogram4.vendor.int8_linear import swap_linears_to_int8
    from core.models.ideogram4.vendor.fp8_linear import swap_linears_to_fp8

    n_int8 = swap_linears_to_int8(model, sd, compute_dtype=dtype) if has_int8 else 0
    n_fp8 = swap_linears_to_fp8(model, sd, compute_dtype=dtype) if has_fp8 else 0
    parts = []
    if n_int8:
        parts.append(f"{n_int8} Int8Linear")
    if n_fp8:
        parts.append(f"{n_fp8} Fp8Linear")
    print(f"[AnimaLoader] weight-only quantized DiT: swapped {' + '.join(parts) or 'no'} Linear(s); "
          f"the remaining Linears load as {dtype}")
    return n_int8 + n_fp8


def load_anima_dit(dit_path: str, device: str = "cpu",
                   dtype: torch.dtype = torch.bfloat16,
                   state_dict: Optional[dict] = None,
                   latent_channels: Optional[int] = None) -> Anima:
    """Instantiate the Anima DiT and load weights from a single safetensors file.

    Handles the optional `net.` prefix that some third-party Anima DiT
    checkpoints carry. An embedded ``first_stage_model.*`` VAE section (bundle_vae)
    is ignored here (loaded strict=False); the caller extracts it separately.

    ``state_dict`` may be supplied to reuse an already-read state dict (avoids a
    second file read when the caller has already split off the embedded VAE).

    WEIGHT-ONLY QUANTIZED CHECKPOINTS. A checkpoint carrying per-output-row
    ``.weight_scale`` siblings keeps its int8 / float8 Linear weights: the
    matching ``nn.Linear`` modules are replaced by ``Int8Linear`` / ``Fp8Linear``
    before the load, and ``assign=True`` then installs the stored tensors with
    their dtypes intact (this path never casts, which is exactly what a
    quantized weight needs).

    INT8 and FP8 are detected INDEPENDENTLY and both swaps run, because
    ``quantize_transformer_fp8.py --format int8`` emits a MIXED checkpoint on
    purpose: a layer whose per-row crest factor makes int8 worse than e4m3 falls
    back to e4m3 in the same file (one layer does, on the Anima conversion). Each
    detector and each swap helper gates on the weight DTYPE as well as the shared
    ``.weight_scale`` suffix, so neither can claim the other's layers and the
    order of the two calls does not matter. Same reasoning, same helpers as
    ``krea2/vendor/single_file.build_krea2_transformer``.
    """
    from accelerate import init_empty_weights

    from .residual_unet import preflight_artifact, restore_topology
    from core.models.components.spatial_swap import install,validate_loaded
    from .partition_global import install as install_global, METADATA_KEY, APPLICATION_METADATA_KEY
    from core.models.common.single_file_format import read_metadata
    import json
    global_declaration = None
    artifact_metadata = {}
    if Path(dit_path).exists() or Path(str(dit_path)+".index.json").is_file():
        artifact_metadata = read_metadata(dit_path)
        application = artifact_metadata.get(APPLICATION_METADATA_KEY)
        if application is not None and application != "partition_only":
            raise ValueError(f"Unsupported Anima global adapter application: {application!r}")
        if METADATA_KEY in artifact_metadata:
            global_declaration = json.loads(artifact_metadata[METADATA_KEY])
    alignment=None
    # In-memory callers may supply weights without a backing artifact.
    if state_dict is not None and not Path(dit_path).exists() and not Path(str(dit_path)+".index.json").is_file():
        topology, config = None, dict(ANIMA_DIT_CONFIG)
        if latent_channels:
            config["in_channels"] = config["out_channels"] = int(latent_channels)
    else:
        topology, config, alignment = preflight_artifact(dit_path, latent_channels,include_alignment=True)
    with init_empty_weights():
        model = Anima(**config)
        install(model,alignment)
        from core.models.components.native_codec_io import install as install_native, read as read_native
        install_native(model, read_native(artifact_metadata))
        install_global(model, global_declaration, dtype=dtype)
        restore_topology(model, topology)
        from .local_refiner import install_from_metadata
        install_from_metadata(model, artifact_metadata, config, alignment, topology=topology)
        from .stagewise_config import install as install_stagewise, KEY as STAGEWISE_KEY
        install_stagewise(model,artifact_metadata.get(STAGEWISE_KEY))
        from .partition_global_kv import install as install_global_kv, METADATA_KEY as GLOBAL_KV_KEY
        install_global_kv(model, artifact_metadata.get(GLOBAL_KV_KEY), dtype=dtype)
        from core.block_ops.ports import restore as restore_operators
        restore_operators(model, 'anima', artifact_metadata)
        model.to(dtype)

    if state_dict is not None:
        sd = state_dict
    else:
        from core.models.common.single_file_format import read_state_dict
        sd, _md = read_state_dict(dit_path)
    sd={key:value for key,value in sd.items() if not key.startswith(("vae.","first_stage_model."))}
    # Strip net. prefix if present
    if any(k.startswith("net.") for k in sd.keys()):
        sd = {(k[len("net."):] if k.startswith("net.") else k): v for k, v in sd.items()}
    if getattr(model, '_native_codec_io', None) is not None and any(k.startswith('vae_latent_bridge.') for k in sd):
        raise ValueError('Native codec IO checkpoint contains forbidden latent bridge weights')
    from core.models.components.local_refiner import read_manifest
    read_manifest(artifact_metadata, sd)

    # Detected and verified around the swap: the report fires on EITHER a
    # ``.weight_scale`` key or an int8/float8 ``.weight``, while the swap helpers
    # require both, so a scale-less (or partially matched) quantized file would
    # otherwise swap nothing and fall through to the strict=False load below --
    # every scale an unexpected key, every quantized code cast into a bf16
    # parameter, no warning that matters. Same check, same helper as the FLUX.2
    # loader.
    # ``scaled_quantization_report`` narrows the census to the SCALED case: a
    # file whose float8 weights carry no scales at all is a plain dtype cast and
    # loads correctly through the cast below, so it must not be refused as
    # scale-stripped.
    from core.models.common.quantized_checkpoint_guard import (
        cast_float8_tensors, quantized_state_dict_report, scaled_quantization_report,
        verify_quantized_swap,
    )
    census = quantized_state_dict_report(sd)
    if getattr(model, '_block_operators', None) and census is not None:
        raise ValueError('Anima block operator artifacts require floating native weights')
    quant_report = scaled_quantization_report(
        census, arch="Anima", path=dit_path, label="DiT")
    if getattr(model, "latent_detail_refiner", None) is not None and census is not None:
        raise ValueError("Anima local refiner does not support a quantized backbone")
    if census is not None and quant_report is None:
        # The pure-cast case, and the one place it needs help: the load below
        # uses ``assign=True`` (the module is built on the meta device, so there
        # is no parameter to cast INTO), which would install the e4m3 tensors as
        # parameters and leave a DiT no matmul can run. Cast them here, which is
        # what every other loader's non-assign load does implicitly.
        sd = cast_float8_tensors(sd, dtype)
    swapped = _swap_quantized_linears(model, sd, dtype)
    verify_quantized_swap(quant_report, swapped, arch="Anima", path=dit_path,
                          label="DiT")

    # assign=True installs the checkpoint's tensors AS the parameters, shape
    # check included -- so a DiT built at the wrong channel count loads without a
    # word and then reshapes garbage in unpatchify. Compare the two widths first.
    expected_in = ((config["in_channels"] + (1 if config["concat_padding_mask"] else 0))
                   * config["patch_spatial"] ** 2 * config["patch_temporal"])
    saved_in = sd.get("x_embedder.proj.1.weight")
    if saved_in is not None and int(saved_in.shape[1]) != expected_in:
        raise ValueError(
            f"{dit_path}: x_embedder faces {int(saved_in.shape[1])} packed features "
            f"but this DiT was built for {expected_in} "
            f"({config['in_channels']} latent channels + padding mask); the "
            f"checkpoint's declared latent space and its weights disagree")

    # assign=True leaves anything the state dict does not supply on the meta
    # device, so a file that is not a DiT at all (a LoRA reached through the
    # resume path, whose metadata declares the same architecture) would return a
    # model that only fails later, on the first .to(device).
    if not any(k in sd for k in model.state_dict()):
        raise ValueError(
            f"{dit_path}: contributes no Anima DiT weights; it declares the "
            f"architecture but carries none of its keys (an adapter file?)")

    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    if any(key.startswith('token_lift_io.') for key in (*missing, *unexpected)):
        raise ValueError('Anima token-lift structural weights are missing or unexpected')
    from core.rewiring.preservation import validate_loaded as validate_preservation
    validate_preservation(model, missing, unexpected)
    if hasattr(model, 'token_lift_io') and any(not torch.isfinite(p).all() for p in model.token_lift_io.parameters()):
        raise ValueError('Anima token-lift structural weights must be finite')
    if any(key.startswith("rewiring_modules.") for key in (*missing, *unexpected)):
        raise ValueError("Anima hybrid module weights are missing or unexpected")
    if hasattr(model, "rewiring_modules") and any(
            not torch.isfinite(parameter).all() for parameter in model.rewiring_modules.parameters()):
        raise ValueError("Anima hybrid module weights must be finite")
    from .partition_global import validate_loaded as validate_global_loaded
    validate_global_loaded(model, missing, unexpected)
    from .partition_global_kv import validate_loaded as validate_global_kv_loaded
    validate_global_kv_loaded(model, missing, unexpected)
    # Filter out buffers that are re-initialized in __init__ (not saved in checkpoint).
    expected_missing_substrings = ("seq", "dim_spatial_range", "dim_temporal_range", "inv_freq")
    real_missing = [k for k in missing if not any(s in k for s in expected_missing_substrings)]
    from core.block_ops.ports import validate_loaded as validate_operators
    validate_operators(model, real_missing, unexpected)
    if (alignment is not None or getattr(model, '_native_codec_io', None) is not None) and (real_missing or unexpected):
        raise ValueError(f"Codec-bound Anima checkpoint does not match its native transformer: "
            f"missing={real_missing[:5]}, unexpected={unexpected[:5]}")
    validate_loaded(model)
    if real_missing:
        # Don't hard-fail; some derivative checkpoints may legitimately omit keys.
        # Surface a warning so the user can investigate.
        print(f"[AnimaLoader] WARNING: {len(real_missing)} missing key(s); first 5: {real_missing[:5]}")
    if unexpected:
        print(f"[AnimaLoader] WARNING: {len(unexpected)} unexpected key(s); first 5: {unexpected[:5]}")

    # Move to device
    if device != "cpu":
        model = model.to(device)
    model = model.eval().requires_grad_(False)
    restore_topology(model, topology)
    from core.rewiring.provenance import restore as restore_initialization
    restore_initialization(model, artifact_metadata)
    return model


def load_qwen3_text_encoder(qwen3_path: str,
                             config_dir: Optional[str] = None,
                             device: str = "cpu",
                             dtype: torch.dtype = torch.bfloat16):
    """Load Qwen3-0.6B text encoder.

    Args:
        qwen3_path: Either a HuggingFace-style directory or a single .safetensors file.
        config_dir: Directory containing Qwen3 config.json/tokenizer.json (required for
                    safetensors-only loading). If None, uses the bundled
                    backend/core/models/anima/configs/qwen3_06b/.
    Returns:
        (model, tokenizer)
    """
    if qwen3_path.endswith(".safetensors"):
        report = inspect_anima_component_candidate(qwen3_path, "text_encoder")
        if not report["compatible"]:
            raise ValueError("Invalid Anima Qwen3 text encoder: " + report["reason"])
    elif os.path.isdir(qwen3_path):
        with open(os.path.join(qwen3_path, "config.json"), encoding="utf-8") as handle:
            declaration = json.load(handle)
        if any(declaration.get(key) != expected for key, expected in
               (("model_type", "qwen3"), ("hidden_size", 1024), ("num_hidden_layers", 28),
                ("vocab_size", 151936))):
            raise ValueError("Anima requires a Qwen3-0.6B text encoder directory")
    import transformers
    from transformers import AutoTokenizer

    if config_dir is None:
        config_dir = os.path.join(os.path.dirname(__file__), "configs", "qwen3_06b")

    if os.path.isdir(qwen3_path):
        tokenizer = AutoTokenizer.from_pretrained(qwen3_path, local_files_only=True)
        causal, info = transformers.AutoModelForCausalLM.from_pretrained(
            qwen3_path, torch_dtype=dtype, local_files_only=True, output_loading_info=True,
        )
        missing = [key for key in info.get("missing_keys", []) if key != "lm_head.weight"]
        if missing or info.get("mismatched_keys") or info.get("error_msgs"):
            raise ValueError(f"Incomplete Anima Qwen3 text encoder: missing={missing[:5]}")
        model = causal.model
    else:
        if not os.path.isdir(config_dir):
            raise FileNotFoundError(
                f"Qwen3 config directory not found at {config_dir}. "
                "Expected config.json, tokenizer.json, etc. "
                "Download from the Qwen/Qwen3-0.6B-Base HuggingFace repository."
            )
        tokenizer = AutoTokenizer.from_pretrained(config_dir, local_files_only=True)
        qwen3_config = transformers.Qwen3Config.from_pretrained(config_dir, local_files_only=True)
        model = transformers.Qwen3ForCausalLM(qwen3_config).model

        state_dict = safetensors_load_file(qwen3_path, device="cpu")

        # Remove 'model.' prefix if present
        new_sd = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_sd[k[len("model."):]] = v
            else:
                new_sd[k] = v
        info = model.load_state_dict(new_sd, strict=False)
        if info.missing_keys:
            raise ValueError(f"Incomplete Anima Qwen3 text encoder: missing={info.missing_keys[:5]}")
        print(f"[AnimaLoader] Qwen3 load: missing=0, unexpected={len(info.unexpected_keys)}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.config.use_cache = False
    model = model.eval().requires_grad_(False).to(device, dtype=dtype)
    return model, tokenizer


def load_t5_tokenizer(config_dir: Optional[str] = None):
    """Load the T5 tokenizer used by the LLM Adapter to produce target_input_ids."""
    from transformers import T5TokenizerFast

    if config_dir is None:
        config_dir = os.path.join(os.path.dirname(__file__), "configs", "t5_old")

    if not os.path.isdir(config_dir):
        raise FileNotFoundError(
            f"T5 tokenizer config directory not found at {config_dir}. "
            "Expected spiece.model and tokenizer.json. "
            "Download from the google/t5-v1_1-xxl HuggingFace repository."
        )

    spiece_path = os.path.join(config_dir, "spiece.model")
    tokenizer_path = os.path.join(config_dir, "tokenizer.json")
    tokenizer = T5TokenizerFast(
        vocab_file=spiece_path if os.path.isfile(spiece_path) else None,
        tokenizer_file=tokenizer_path if os.path.isfile(tokenizer_path) else None,
    )
    # Sanity: the constructor can succeed on a corrupted spiece.model file
    # and then explode much later from encode_prompt's tokenize_for_anima.
    # Run a trivial encode round-trip so the error surfaces here, where
    # the message points at the actual file rather than the generation path.
    try:
        _ = tokenizer.encode("validation", add_special_tokens=False)
    except Exception as e:
        raise RuntimeError(
            f"T5 tokenizer at {config_dir} loaded but encode() failed: {e}. "
            "Check spiece.model and tokenizer.json against the "
            "google/t5-v1_1-xxl repository."
        ) from e
    return tokenizer


def load_qwen_image_vae(vae_path: str, device: str = "cpu",
                        dtype: torch.dtype = torch.bfloat16):
    """Load the Qwen-Image VAE (16ch latents, 8x spatial downscale).

    Builds the diffusers AutoencoderKLQwenImage with the known Qwen-Image config
    (passing dim_mult as a list to sidestep a tuple/list bug in the diffusers
    encoder constructor) and loads weights from a safetensors file directly.

    We don't use from_single_file because the Qwen-Image VAE single-files ship
    without diffusers config metadata, so SingleFileMixin can't pick the right
    class automatically; direct construction with the known config is simpler
    and more robust across diffusers versions.
    """
    from diffusers import AutoencoderKLQwenImage

    vae = AutoencoderKLQwenImage(**QWEN_IMAGE_VAE_CONFIG)

    sd = safetensors_load_file(vae_path, device="cpu") if vae_path.endswith(".safetensors") \
         else torch.load(vae_path, map_location="cpu", weights_only=True)

    # The Qwen-Image VAE safetensors ships in the native Wan-VAE key layout
    # (encoder.middle.0.residual.*, encoder.downsamples.*, conv1/conv2 at root,
    # etc.). Convert to the diffusers AutoencoderKLQwenImage layout
    # (encoder.mid_block.resnets.*, encoder.down_blocks.*, quant_conv, ...)
    # using diffusers' own Wan-VAE converter — Qwen-Image VAE is derived from
    # Wan VAE 2.1 and uses the same key structure.
    native_signature_keys = ("decoder.middle.0.residual.0.gamma",
                              "encoder.middle.0.residual.0.gamma",
                              "conv1.weight")
    if any(k in sd for k in native_signature_keys):
        try:
            from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
            sd = convert_wan_vae_to_diffusers(sd)
            print(f"[AnimaLoader] Converted native Wan/Qwen-Image VAE keys to diffusers layout "
                  f"({len(sd)} keys after conversion).")
        except Exception as e:
            print(f"[AnimaLoader] WARNING: convert_wan_vae_to_diffusers failed: {e}")

    info = vae.load_state_dict(sd, strict=False)
    print(f"[AnimaLoader] Qwen-Image VAE load: missing={len(info.missing_keys)}, "
          f"unexpected={len(info.unexpected_keys)}")
    if info.unexpected_keys:
        print(f"[AnimaLoader]   unexpected (first 5): {list(info.unexpected_keys)[:5]}")
    if info.missing_keys:
        print(f"[AnimaLoader]   missing    (first 5): {list(info.missing_keys)[:5]}")

    vae = vae.to(dtype).to(device).eval().requires_grad_(False)
    return vae


def build_qwen_image_vae_from_embedded(vae_state_dict, device: str = "cpu",
                                       dtype: torch.dtype = torch.bfloat16):
    """Build the Qwen-Image VAE from the known config and reattach embedded (trained)
    weights — no companion file / download. Zero-match raises. The embedded weights
    are already in diffusers AutoencoderKLQwenImage layout (saved from trainer.vae)."""
    from diffusers import AutoencoderKLQwenImage
    from core.models.common.single_file_format import reattach_embedded_weights

    vae = AutoencoderKLQwenImage(**QWEN_IMAGE_VAE_CONFIG)
    reattach_embedded_weights(vae, vae_state_dict, "VAE")
    vae = vae.to(dtype).to(device).eval().requires_grad_(False)
    return vae


def resolve_qwen_image_vae_store_dir() -> Optional[str]:
    """Resolve a shared-store Qwen-Image VAE directory (downloads once), or None."""
    try:
        from core.models.common.vae_store import resolve_vae_dir
        return resolve_vae_dir("qwen_image")
    except Exception as e:
        print(f"[AnimaLoader] Qwen-Image VAE store resolution failed: {e}")
        return None


def load_anima_components(
    dit_path: str,
    text_encoder_path: Optional[str] = None,
    vae_path: Optional[str] = None,
    models_root: Optional[str] = None,
    device: str = "cpu",
    dit_dtype: torch.dtype = torch.bfloat16,
    te_dtype: torch.dtype = torch.bfloat16,
    vae_dtype: torch.dtype = torch.bfloat16,
    qwen3_config_dir: Optional[str] = None,
    companion_path: Optional[str] = None,
) -> Dict[str, Any]:
    """High-level entry point: discover companion files (if needed), load all components,
    return a dict ready for the pipeline manager.

    ``companion_path``: where to look for the Qwen3 TE / Qwen-Image VAE when they
    do not live beside ``dit_path``. Training resumes use the base as a legacy
    discovery hint; a saved exact TE identity takes precedence over that hint.
    """
    from .te_source import resolve_declared, describe
    selected_te = resolve_declared(dit_path, explicit=text_encoder_path,
                                  models_root=models_root, companion_path=companion_path)
    discovered = discover_anima_components(
        companion_path or dit_path, models_root=models_root,
        text_encoder_override=selected_te or text_encoder_path,
        vae_override=vae_path,
    )
    discovered["dit"] = dit_path
    te_reference = describe(discovered["text_encoder"]) if discovered.get("text_encoder") else None
    # The VAE this checkpoint was trained with, when it is not Anima's own. Read
    # BEFORE the DiT is built (design §8.2, §9.1); an unresolvable declaration
    # raises rather than falling back to the Qwen-Image VAE.
    from core.models.common.vae_source import load_declared_latent_io
    declared_vae = load_declared_latent_io(discovered["dit"], arch="anima")

    # Read the DiT single-file once and split off any embedded VAE section. A
    # native bundle_vae save writes ``first_stage_model.``; a VAE-swap save uses
    # the unified ``vae.`` prefix (design §8.7). Both are split off here so
    # neither reaches the DiT load.
    from core.models.common.single_file_format import read_state_dict
    from .residual_unet import preflight_artifact
    preflight_artifact(discovered["dit"], declared_vae.latent_channels if declared_vae is not None else None)
    raw_dit_sd, _dit_md = read_state_dict(discovered["dit"])
    from core.models.components.spatial_swap import read_declaration,restored_image_codec
    alignment=read_declaration(_dit_md)
    from core.models.components.native_codec_io import read as read_native, restore_codec
    native_io = read_native(_dit_md)
    if (alignment is not None or native_io is not None) and declared_vae is None:
        raise ValueError("Aligned Anima checkpoint is missing its codec declaration")
    _VAE_PREFIXES = ("first_stage_model.", "vae.")
    embedded_vae_sd = {
        k[len(p):]: v for k, v in raw_dit_sd.items()
        for p in _VAE_PREFIXES if k.startswith(p)
    } or None
    dit_only_sd = {k: v for k, v in raw_dit_sd.items()
                   if not k.startswith(_VAE_PREFIXES)}

    # TE is always a companion; VAE may be embedded OR (new) resolved from the store.
    if not discovered.get("text_encoder"):
        raise FileNotFoundError(
            "Anima requires a companion Qwen3 text encoder (not embedded in the DiT "
            f"save) but could not locate one.\n"
            f"  DiT: {dit_path}\n"
            "  - Qwen3 text encoder: " + ", ".join(QWEN3_TE_PATTERNS) + "\n"
            "Search order (first hit wins):\n"
            f"  1. explicit overrides (text_encoder_path={text_encoder_path})\n"
            "  2. split_files/ layout next to the DiT (split_files/text_encoders/)\n"
            f"  3. models_root subdirs: {models_root}/text_encoders/, {models_root}/anima_components/\n"
            "  4. the DiT file's sibling directory\n"
        )

    print(f"[AnimaLoader] DiT          : {discovered['dit']}")
    print(f"[AnimaLoader] Text encoder : {discovered['text_encoder']}")
    print(f"[AnimaLoader] VAE          : "
          + ("embedded (bundle_vae)" if embedded_vae_sd else str(discovered['vae'])))

    if declared_vae is not None:
        print(f"[AnimaLoader] Declares a non-native VAE ({declared_vae.provenance}, "
              f"{declared_vae.latent_channels}ch, {declared_vae.vae_class})")
        if discovered.get("vae"):
            print(f"[AnimaLoader] Ignoring companion VAE {discovered['vae']}: the "
                  f"checkpoint was trained in the declared VAE's latent space")
    latent_channels = (declared_vae.latent_channels if declared_vae is not None
                       else ANIMA_DIT_CONFIG["in_channels"])
    dit = load_anima_dit(discovered["dit"], device="cpu", dtype=dit_dtype,
                         state_dict=dit_only_sd, latent_channels=latent_channels)
    from core.models.common.component_identity import stable_artifact
    from .te_source import confirm_loaded
    with stable_artifact(discovered["text_encoder"]):
        text_encoder, qwen3_tokenizer = load_qwen3_text_encoder(
            discovered["text_encoder"], config_dir=qwen3_config_dir,
            device="cpu", dtype=te_dtype,
        )
        confirm_loaded(discovered["text_encoder"], te_reference)
    t5_tokenizer = load_t5_tokenizer()

    vae_source = None
    vae_path = None
    if declared_vae is not None:
        # The declared VAE carries its own class and config; the Qwen-Image
        # rebuild below only knows how to reattach Qwen-Image weights.
        vae = declared_vae.load_module(torch_dtype=vae_dtype)
        if alignment is not None:
            vae,declared_vae=restored_image_codec(vae,declared_vae,alignment)
        elif native_io is not None:
            vae, declared_vae = restore_codec(vae, declared_vae, native_io)
        vae.to("cpu").eval().requires_grad_(False)
        vae_source = declared_vae.provenance
        vae_path = declared_vae.path if (
            declared_vae.path and os.path.isdir(str(declared_vae.path))) else None
    elif embedded_vae_sd is not None:
        vae = build_qwen_image_vae_from_embedded(embedded_vae_sd, device="cpu", dtype=vae_dtype)
        vae_source = "embedded (checkpoint)"
    elif discovered.get("vae"):
        vae = load_qwen_image_vae(discovered["vae"], device="cpu", dtype=vae_dtype)
        vae_source = str(discovered["vae"])
        vae_path = str(discovered["vae"]) if os.path.isfile(str(discovered["vae"])) else None
    else:
        # New: shared-store hub fallback, AFTER the existing local search order.
        store_dir = resolve_qwen_image_vae_store_dir()
        if store_dir and os.path.isdir(store_dir):
            from diffusers import AutoencoderKLQwenImage
            print(f"[AnimaLoader] Loading Qwen-Image VAE from shared store: {store_dir}")
            vae = AutoencoderKLQwenImage.from_pretrained(
                store_dir, torch_dtype=vae_dtype, low_cpu_mem_usage=True
            ).to("cpu").eval().requires_grad_(False)
            vae_source = str(store_dir)
            vae_path = str(store_dir) if os.path.isdir(str(store_dir)) else None
        else:
            raise FileNotFoundError(
                "Anima could not locate a Qwen-Image VAE. Not embedded in the DiT save, "
                "no companion file found (see filenames: " + ", ".join(QWEN_VAE_PATTERNS) + "), "
                "and the shared VAE store (<models_dir>/vae/qwen_image, "
                "Qwen/Qwen-Image subfolder vae) could not be resolved/downloaded.\n"
                f"  DiT: {dit_path}\n"
                "Place a Qwen-Image VAE under split_files/vae/, models_root/vae/, or the DiT's "
                "sibling directory, or ensure network access for the store download."
            )

    from .anima_scheduler import AnimaFlowMatchScheduler
    scheduler = AnimaFlowMatchScheduler(num_train_timesteps=1000)

    return {
        "type": "anima",
        "transformer": dit,
        "text_encoder": text_encoder,
        "tokenizer": qwen3_tokenizer,
        "t5_tokenizer": t5_tokenizer,
        "vae": vae,
        "vae_source": vae_source,
        "vae_path": vae_path,
        "scheduler": scheduler,
        "vae_scale_factor": (alignment["new_scale"] if alignment is not None else declared_vae.scale_factor if declared_vae is not None else 8),
        "latent_channels": alignment["new_channels"] if alignment is not None else latent_channels,
        "declared_vae": declared_vae,
        "vae_identity": (None if declared_vae is None else declared_vae.facts()),
        "paths": discovered,
        "text_encoder_reference": te_reference,
    }
