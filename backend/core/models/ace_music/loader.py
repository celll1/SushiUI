"""Header-first detection, preflight and loading of the ACE Music V1 Flash release tree."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import torch
from safetensors import safe_open

RELEASE_ID = "ace-music-v1-flash"
UPSTREAM_REVISION = "6a0c54cd3d9c"
LOOP_DEPTH = 2
REQUIRED_FILES = (
    "lm/config.json", "lm/model.safetensors", "lm/tokenizer.json", "lm/tokenizer_config.json",
    "lm/loop/config.json", "lm/loop/weights.safetensors",
    "dit/config.json", "dit/weights.safetensors", "dit/tokenizer/tokenizer.json",
    "dit/tokenizer/tokenizer_config.json",
    "decoder/config.json", "decoder/weights.safetensors",
)
_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def release_root(path) -> Path | None:
    """The release directory (``config.json`` model ``ace-music-v1-flash``), or None."""
    try:
        root = Path(path)
        if not root.is_dir():
            return None
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return root if isinstance(config, dict) and config.get("model") == RELEASE_ID else None


def is_ace_music_root(path) -> bool:
    return release_root(path) is not None


def read_header(path) -> dict:
    with open(path, "rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < size <= 64 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length in {path}")
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return header


def release_digest(root: Path) -> str:
    """sha256 over the configs, the loop weights and every weight file's size and header."""
    import hashlib
    digest = hashlib.sha256()
    for name in ("config.json", "lm/config.json", "lm/loop/config.json", "lm/loop/weights.safetensors",
                 "dit/config.json", "decoder/config.json"):
        digest.update(name.encode() + (root / name).read_bytes())
    for name in ("lm/model.safetensors", "dit/weights.safetensors", "decoder/weights.safetensors"):
        path = root / name
        with open(path, "rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            digest.update(name.encode() + str(path.stat().st_size).encode() + stream.read(size))
    return digest.hexdigest()


def _configs(root: Path):
    from .vendor.qwen35 import TowerConfig
    lm_raw = json.loads((root / "lm/config.json").read_text(encoding="utf-8"))
    dit_raw = json.loads((root / "dit/config.json").read_text(encoding="utf-8"))
    decoder = json.loads((root / "decoder/config.json").read_text(encoding="utf-8"))
    if dit_raw.get("patch_size") != 1:
        raise ValueError("ACE Music V1 Flash requires the patch-1 DiT")
    return (TowerConfig.from_dict(lm_raw), TowerConfig.from_dict(dit_raw["tower"]),
            TowerConfig.from_dict(dit_raw["text_tower"]), dit_raw, decoder)


def build_empty(root: Path, depth: int = LOOP_DEPTH):
    from .vendor.decoder import SpecDecoder
    from .vendor.dit import AceMusicDiT
    from .vendor.lm import LoopedLM
    lm_config, tower, text_tower, dit_raw, decoder_config = _configs(root)
    with torch.device("meta"):
        lm = LoopedLM(lm_config, depth=depth)
        dit = AceMusicDiT(tower, text_tower)
        decoder = SpecDecoder(C0=int(decoder_config["width"]), D=int(decoder_config["latent_channels"]),
                              n_fft=int(decoder_config["fft_size"]))
    return lm, dit, decoder, dit_raw, decoder_config


def _bundle_shape(module, shape):
    """The release decoder bundle stores convolution weights with a moved axis."""
    if isinstance(module, torch.nn.ConvTranspose2d):
        return [shape[1], shape[2], shape[3], shape[0]]
    if isinstance(module, torch.nn.Conv2d):
        return [shape[0], shape[2], shape[3], shape[1]] if shape[2:] != (1, 1) else [shape[0], shape[1]]
    if isinstance(module, torch.nn.Conv1d) and shape[2] == 1:
        return [shape[0], shape[1]]
    return list(shape)


def _compare(label, header, expected, *, shape_of=lambda name, shape: list(shape)):
    missing = sorted(set(expected) - set(header))
    unexpected = sorted(set(header) - set(expected))
    if missing or unexpected:
        raise ValueError(f"ACE Music {label} tensors differ: missing {missing[:4]}, unexpected {unexpected[:4]}")
    for name, tensor in expected.items():
        info = header[name]
        if info["dtype"] not in _DTYPES:
            raise ValueError(f"Unsupported ACE Music {label} dtype {info['dtype']} for {name}")
        if list(info["shape"]) != shape_of(name, tuple(tensor.shape)):
            raise ValueError(f"Wrong ACE Music {label} shape for {name}: {info['shape']}")


def preflight_ace_music(path) -> dict:
    """Validate every file, header and shape without reading weights."""
    from .vendor.dit import refiner_check
    from .vendor.lm import checkpoint_key
    root = release_root(path)
    if root is None:
        raise ValueError(f"Not an ACE Music V1 Flash release directory: {path}")
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete ACE Music V1 Flash release, missing: {missing}")
    lm, dit, decoder, _, _ = build_empty(root)
    lm_header = {}
    for name, info in read_header(root / "lm/model.safetensors").items():
        key = checkpoint_key(name)
        if key is not None:
            lm_header[key] = info
    _compare("language model", lm_header,
             {k: v for k, v in lm.state_dict().items() if not k.startswith("loop.")})
    loop_header = read_header(root / "lm/loop/weights.safetensors")
    width = lm.config.hidden_size
    _compare("loop", loop_header, {"projection.weight": torch.empty(width, width, device="meta"),
                                   "log_a": torch.empty(width, device="meta"),
                                   "dt_bias": torch.empty(width, device="meta")})
    dit_header = read_header(root / "dit/weights.safetensors")
    refiner_check(dit_header)
    _compare("DiT", dit_header, dit.state_dict())
    modules = dict(decoder.named_modules())
    _compare("decoder", read_header(root / "decoder/weights.safetensors"), decoder.state_dict(),
             shape_of=lambda name, shape: _bundle_shape(modules.get(name.rsplit(".", 1)[0]), shape)
             if name.endswith(".weight") else list(shape))
    return {"root": root}


def _read(path, keys=None, *, rename=lambda name: name):
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for name in handle.keys():
            target = rename(name)
            if target is None or (keys is not None and target not in keys):
                continue
            state[target] = handle.get_tensor(name)
    return state


def load_lm_tokenizer(root: Path):
    from transformers import AutoTokenizer
    from .vendor.protocol import validate_music_tokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(root / "lm"), extra_special_tokens={}, local_files_only=True)
    validate_music_tokenizer(tokenizer)
    return tokenizer


def load_tokenizers(root: Path):
    from transformers import AutoTokenizer
    dit_tokenizer = AutoTokenizer.from_pretrained(str(root / "dit/tokenizer"), local_files_only=True)
    return load_lm_tokenizer(root), dit_tokenizer


def _load_lm_weights(root: Path, lm, torch_dtype) -> None:
    from .vendor.lm import LoopInjection, checkpoint_key, ortho_epsilon
    from .vendor.qwen35 import Rotary
    lm_state = {k: v.to(torch_dtype) for k, v in _read(root / "lm/model.safetensors", rename=checkpoint_key).items()}
    result = lm.load_state_dict(lm_state, strict=False, assign=True)
    if result.unexpected_keys or any(not key.startswith("loop.") for key in result.missing_keys):
        raise ValueError("ACE Music language-model tensors do not match the looped tower")
    del lm_state
    lm.loop = LoopInjection.from_weights(_read(root / "lm/loop/weights.safetensors"), width=lm.config.hidden_size,
                                         dtype=torch_dtype, ortho_eps=ortho_epsilon(root / "lm/loop"))
    lm.rotary = Rotary(lm.config)


def _finish(modules) -> None:
    for module in modules:
        module.eval().requires_grad_(False)
        stray = [name for name, tensor in [*module.named_parameters(), *module.named_buffers()] if tensor.is_meta]
        if stray:
            raise RuntimeError(f"ACE Music tensors were left uninitialized: {stray[:4]}")


def _model_identity(root: Path, torch_dtype) -> dict:
    return {"release": RELEASE_ID, "upstream_revision": UPSTREAM_REVISION, "root": root.name,
            "release_digest": release_digest(root), "weight_dtype": str(torch_dtype),
            "license": "ACE Music v1 Flash Community License",
            "source": "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash"}


def _finetune(path):
    """The overlay file's preflight when ``path`` is a finetune file rather than the release directory."""
    from .lm_finetune import is_ace_music_file, preflight_finetune
    if release_root(path) is None and is_ace_music_file(path):
        return preflight_finetune(path)
    return None


def load_ace_music_lm(path, torch_dtype=torch.bfloat16, *, depth: int = LOOP_DEPTH) -> dict:
    """Load only the language model and its tokenizer onto the CPU (plan-stage training).

    A finetune file is applied to every tensor it holds; ``overlaid`` names them.
    """
    from .lm_finetune import apply_finetune, finetune_identity
    from .vendor.lm import LoopedLM
    from .vendor.qwen35 import TowerConfig
    finetune = _finetune(path)
    if finetune is not None:
        path = finetune["root"]
    preflight_ace_music(path)
    root = release_root(path)
    config = TowerConfig.from_dict(json.loads((root / "lm/config.json").read_text(encoding="utf-8")))
    with torch.device("meta"):
        lm = LoopedLM(config, depth=depth)
    _load_lm_weights(root, lm, torch_dtype)
    identity = _model_identity(root, torch_dtype)
    if finetune is not None:
        apply_finetune(lm, finetune, torch_dtype, staged=False)
        identity.update(finetune_identity(finetune))
    _finish((lm,))
    lm_tokenizer = load_lm_tokenizer(root)
    if len(lm_tokenizer) != lm.config.vocab_size:
        raise ValueError("The ACE Music LM tokenizer does not match its vocabulary")
    return dict(type="ace_music", root=str(root), lm=lm, lm_tokenizer=lm_tokenizer, model_identity=identity,
                overlaid=tuple(finetune["modules"].values()) if finetune is not None else ())


def load_ace_music_from_path(path, torch_dtype=torch.bfloat16, *, depth: int = LOOP_DEPTH) -> dict:
    """Load the LM, DiT and decoder onto the CPU; generation stages them onto the device.

    A finetune file overlays the LM during the stages in its ``ace_music_apply_stages`` (``lm_overlay``).
    """
    from .lm_finetune import apply_finetune, covers_every_stage, finetune_identity
    from .vendor.decoder import unfold_bundle
    finetune = _finetune(path)
    if finetune is not None:
        path = finetune["root"]
    preflight_ace_music(path)
    root = release_root(path)
    lm, dit, decoder, dit_raw, decoder_config = build_empty(root, depth)
    from .vendor.qwen35 import Rotary, TowerConfig
    _load_lm_weights(root, lm, torch_dtype)
    overlay = None
    if finetune is not None:
        overlay = apply_finetune(lm, finetune, torch_dtype, staged=not covers_every_stage(finetune["stages"]))
    dit.load_state_dict(_read(root / "dit/weights.safetensors"), strict=True, assign=True)
    dit.model.transformer.rotary = Rotary(TowerConfig.from_dict(dit_raw["tower"]))
    for encoder in (dit.prompt_encoder, dit.lyrics_encoder):
        encoder.transformer.rotary = Rotary(TowerConfig.from_dict(dit_raw["text_tower"]))
    decoder.load_state_dict(unfold_bundle(decoder, _read(root / "decoder/weights.safetensors")), strict=True,
                            assign=True)
    _finish((lm, dit, decoder))
    lm_tokenizer, dit_tokenizer = load_tokenizers(root)
    if len(lm_tokenizer) != lm.config.vocab_size:
        raise ValueError("The ACE Music LM tokenizer does not match its vocabulary")
    identity = _model_identity(root, torch_dtype)
    if finetune is not None:
        identity.update(finetune_identity(finetune))
    return dict(type="ace_music", root=str(root), lm=lm, dit=dit, decoder=decoder,
                lm_tokenizer=lm_tokenizer, dit_tokenizer=dit_tokenizer,
                sampler_settings=dict(dit_raw.get("sampler") or {}), decoder_config=decoder_config,
                sample_rate=48000, frame_rate=25, latent_channels=128,
                model_identity=identity, lm_overlay=overlay)
