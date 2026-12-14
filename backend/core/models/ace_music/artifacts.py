"""Persist and validate the ACE Music generation sidecar: tokens, latents, plan, score, settings."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .vendor.protocol import MUSIC_TOKEN_VOCAB

SCHEMA_VERSION = 1


def _digest(path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sidecar_paths(audio_path) -> dict:
    audio_path = Path(audio_path)
    return {"json": audio_path.with_suffix(".acemusic.json"), "npz": audio_path.with_suffix(".acemusic.npz"),
            "abc": audio_path.with_suffix(".abc")}


def write_ace_music_sidecar(audio_path, result, *, media_sha256=None) -> str:
    """The sidecar, not the seed, reproduces a song: the LM sampler differs across runtimes."""
    audio_path = Path(audio_path)
    paths = sidecar_paths(audio_path)
    song = result.song
    np.savez_compressed(
        paths["npz"],
        music_tokens=np.asarray(song.music_tokens, dtype=np.int32),
        music_ids=np.asarray(song.music_ids, dtype=np.int64),
        music_prefix_ids=np.asarray(song.music_prefix_ids, dtype=np.int64),
        abc_prompt_ids=np.asarray(song.abc_prompt_ids, dtype=np.int64),
        abc_ids=np.asarray(song.abc_ids, dtype=np.int64),
        latents=result.latents.cpu().float().numpy())
    artifacts = {paths["npz"].name: _digest(paths["npz"]),
                 audio_path.name: media_sha256 or _digest(audio_path)}
    if song.abc is not None:
        paths["abc"].write_text(song.abc, encoding="utf-8")
        artifacts[paths["abc"].name] = _digest(paths["abc"])
    metadata = dict(
        version=SCHEMA_VERSION, architecture="ace_music", seed=result.seed, sample_rate=result.sample_rate,
        chat=song.chat, plan=song.plan, metadata=song.metadata, condition=song.condition.to_dict(),
        abc=song.abc, plan_attempts=song.attempts, warnings=song.warnings, windows=result.windows,
        effective_config=result.effective_config, timings=result.timings, model_identity=result.model_identity,
        artifacts=artifacts)
    paths["json"].write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(paths["json"])


@dataclass(frozen=True)
class AceMusicArtifacts:
    metadata: dict
    music_tokens: np.ndarray
    music_ids: np.ndarray
    music_prefix_ids: np.ndarray
    abc_prompt_ids: np.ndarray
    abc_ids: np.ndarray
    latents: np.ndarray


def load_ace_music_sidecar(audio_path) -> AceMusicArtifacts:
    """Load a generation sidecar after hash, schema and shape validation."""
    paths = sidecar_paths(audio_path)
    try:
        metadata = json.loads(paths["json"].read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"No readable ACE Music sidecar for {Path(audio_path).name}") from error
    if metadata.get("version") != SCHEMA_VERSION or metadata.get("architecture") != "ace_music":
        raise ValueError("Unsupported ACE Music sidecar schema")
    expected = metadata.get("artifacts", {}).get(paths["npz"].name)
    if not isinstance(expected, str) or not paths["npz"].is_file() or _digest(paths["npz"]) != expected:
        raise ValueError("ACE Music token/latent artifact hash mismatch")
    with np.load(paths["npz"], allow_pickle=False) as stored:
        arrays = {name: np.asarray(stored[name]) for name in
                  ("music_tokens", "music_ids", "music_prefix_ids", "abc_prompt_ids", "abc_ids", "latents")}
    tokens, latents = arrays["music_tokens"], arrays["latents"]
    if tokens.ndim != 1 or tokens.dtype.kind not in "iu" or np.any(tokens < 0) or np.any(tokens >= MUSIC_TOKEN_VOCAB):
        raise ValueError(f"ACE Music music_tokens must be a vector in [0,{MUSIC_TOKEN_VOCAB})")
    if latents.ndim != 2 or latents.shape != (tokens.size, 128) or not np.isfinite(latents).all():
        raise ValueError("ACE Music latents must be a finite [frames,128] array aligned with the tokens")
    return AceMusicArtifacts(metadata=metadata, **arrays)
