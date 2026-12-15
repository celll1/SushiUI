# Adapted from ACE-Music/ACE-Music-V1-Flash commit 6a0c54cd3d9c, Apache-2.0:
# acemusic/lm/contract.py, acemusic/lm/conditions.py, acemusic/options.py, acemusic/lm/stages.py
# (plan/ABC helpers), acemusic/timeline.py (window arithmetic).
# Modifications: helpers only, no process protocol; the language identifier is optional; a music budget with an
# end allowance (music_token_budget).
"""Byte-stable prompt format, plan/ABC handling and DiT condition text of ACE Music V1 Flash."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import yaml

SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
MUSIC_TOKEN_RATE_HZ = 25
MUSIC_TOKEN_VOCAB = 32_768
MIN_AUTOMATIC_DURATION_SECONDS = 30
MAX_DURATION_SECONDS = 600
MAX_CODE_NEW_TOKENS = MAX_DURATION_SECONDS * MUSIC_TOKEN_RATE_HZ
COT_RETRY_SEED_STRIDE = 1_000_003
PLAN_TOKENS = 1024
ABC_TOKENS = 8192
PLAN_FIELDS = ("bpm", "caption", "duration", "keyscale", "language", "timesignature")

FRAME_RATE = 25
SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE
CONTEXT_FRAMES = 256
HOP_FRAMES = 512
WINDOW_FRAMES = CONTEXT_FRAMES + HOP_FRAMES
REDO_CHOICES = (12, 16, 32)

SAMPLING_DEFAULTS = {
    "plan": {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0},
    "abc": {"temperature": 0.7, "top_k": 30, "top_p": 0.9, "penalty": 1.005, "window": 100},
    "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50},
}
SAMPLING_RANGES = {
    "temperature": (0.05, 2.0),
    "top_k": (1, 1000),
    "top_p": (0.01, 1.0),
    "penalty": (1.0, 2.0),
    "window": (0, 100),
}

_BIDI_AND_BOM = "\ufeff\u200b\u200c\u200d\u200e\u200f\u061c\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"


def usable_caption(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and text.casefold() not in {"n/a", "none", "null"} else None


def _strip_line_marks(line: str) -> str:
    return line.strip().strip(_BIDI_AND_BOM).strip()


def is_instrumental_lyric(value: Any) -> bool:
    text = str(value or "")
    if not _strip_line_marks(text):
        return True
    for line in text.splitlines():
        stripped = _strip_line_marks(line)
        if not stripped:
            continue
        if re.fullmatch(r"\[\s*\*\s*\]", stripped):
            continue
        if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", stripped):
            continue
        return False
    return True


def prepare_user_prompt(caption: str, lyrics: str) -> str:
    caption = caption.lstrip("\ufeff").strip()
    if not caption:
        raise ValueError("ACE Music needs a caption")
    lyrics = lyrics.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lyrics = "\n".join(line.strip() for line in lyrics.splitlines())
    if is_instrumental_lyric(lyrics):
        lyrics = "[Instrumental]"
    return f"# Caption\n{caption}\n\n# Lyric\n{lyrics}\n"[:4096]


def build_chat_prompt(user_prompt: str, *, system_prompt: str = SYSTEM_PROMPT) -> str:
    return (f"<|im_start|>system\n{system_prompt.rstrip()}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            "<|im_start|>assistant\n")


def chat_for(caption: str, lyrics: str, use_abc: bool) -> str:
    user = prepare_user_prompt(caption, lyrics)
    return build_chat_prompt(user + f"\n\n# Reference\nnone\nuse_abc: {str(bool(use_abc)).lower()}")


def validate_music_tokenizer(tokenizer) -> tuple[int, int]:
    first = tokenizer.convert_tokens_to_ids("<|00000|>")
    last = tokenizer.convert_tokens_to_ids("<|32767|>")
    if first is None or last is None:
        raise ValueError("The ACE Music tokenizer lacks the music-token range")
    first, last = int(first), int(last)
    if last - first + 1 != MUSIC_TOKEN_VOCAB:
        raise ValueError(f"Music tokens are not 32768 contiguous ids: first={first} last={last}")
    for raw in (0, 1, 17, 1024, 32767):
        if tokenizer.convert_tokens_to_ids(f"<|{raw:05d}|>") != first + raw:
            raise ValueError(f"Music token <|{raw:05d}|> is not contiguous")
    return first, last


def stop_token_ids(tokenizer) -> frozenset[int]:
    values = (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"))
    return frozenset(int(value) for value in values if value is not None and int(value) >= 0)


def cot_stop_token_ids(tokenizer) -> frozenset[int]:
    marker_ids = tokenizer.encode("</think>", add_special_tokens=False)
    marker_id = tokenizer.convert_tokens_to_ids("</think>")
    if len(marker_ids) != 1 or marker_id is None or marker_ids[0] != int(marker_id):
        raise ValueError("The ACE Music tokenizer must encode </think> as one special token")
    return stop_token_ids(tokenizer) | {int(marker_id)}


def extract_cot(text: str) -> tuple[str, bool]:
    marker = "</think>"
    if marker in text:
        return text.split(marker, 1)[0] + marker, True
    return text, False


def parse_cot_metadata(cot_text: str) -> dict[str, Any]:
    body = cot_text.replace("<think>", "").replace("</think>", "").strip()
    try:
        parsed = yaml.safe_load(body)
    except Exception as error:
        raise ValueError(f"The plan is not valid YAML: {error}") from error
    if not isinstance(parsed, dict):
        raise TypeError(f"The plan YAML must be a mapping, got {type(parsed).__name__}")
    result: dict[str, Any] = {}
    for key in ("caption", "bpm", "keyscale", "timesignature", "duration", "language"):
        value = parsed.get(key)
        if key == "caption":
            value = usable_caption(value)
        if value in (None, "", "N/A"):
            continue
        result[key] = str(value) if key == "timesignature" else value
    return result


def code_generation_budget(duration_seconds: float, *, configured_max: int = MAX_CODE_NEW_TOKENS) -> int:
    if not math.isfinite(duration_seconds) or not 0 < duration_seconds <= MAX_DURATION_SECONDS:
        raise ValueError(f"duration must be finite and in (0, {MAX_DURATION_SECONDS}] seconds")
    budget = math.floor(duration_seconds * MUSIC_TOKEN_RATE_HZ)
    if budget < 2:
        raise ValueError("duration must allow at least one music-token pair")
    if budget > configured_max:
        raise ValueError(f"duration requires {budget} tokens, more than {configured_max}")
    return budget


def music_token_budget(duration_seconds: float, allowance_seconds: float = 0.0) -> int:
    """The release budget for ``duration + allowance`` seconds, capped at the 600 s song limit."""
    if not math.isfinite(allowance_seconds) or allowance_seconds < 0:
        raise ValueError("The end allowance must be finite and non-negative")
    return code_generation_budget(min(float(duration_seconds) + allowance_seconds, MAX_DURATION_SECONDS))


def inferred_duration_seconds(meta: dict[str, Any]) -> float:
    value = meta.get("duration")
    if isinstance(value, bool):
        raise TypeError("The plan duration must be a finite number")
    try:
        duration = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("The plan duration must be a finite number") from error
    if not math.isfinite(duration):
        raise ValueError("The plan duration must be a finite number")
    return duration


def automatic_duration(meta: dict[str, Any]) -> float:
    return max(MIN_AUTOMATIC_DURATION_SECONDS, min(inferred_duration_seconds(meta), MAX_DURATION_SECONDS))


def replace_cot_field(cot_text: str, key: str, value: str) -> str:
    """Change one YAML value of the plan (or append it), preserving everything else."""
    start = cot_text.index("<think>") + len("<think>")
    end = cot_text.index("</think>", start)
    node = yaml.compose(cot_text[start:end])
    if not isinstance(node, yaml.MappingNode):
        raise TypeError("The plan YAML must be a mapping")
    matches = [v for k, v in node.value if k.value == key]
    if len(matches) > 1:
        raise ValueError(f"The plan has duplicate {key} fields")
    if matches:
        field = matches[0]
        return cot_text[:start + field.start_mark.index] + value + cot_text[start + field.end_mark.index:]
    return cot_text[:end].rstrip() + f"\n{key}: {value}\n" + cot_text[end:]


def replace_cot_duration(cot_text: str, duration_seconds: float) -> str:
    code_generation_budget(duration_seconds)
    return replace_cot_field(cot_text, "duration", format(duration_seconds, ".15g"))


def cot_retry_seed(seed: int, attempt: int) -> int:
    return seed + attempt * COT_RETRY_SEED_STRIDE


def raw_music_tokens(token_ids, first: int, last: int) -> list[int]:
    return [token - first for token in token_ids if first <= token <= last]


def completed_abc_prefix(text: str) -> str:
    """The score through its last complete bar, or "" without a key header and a note."""
    header = re.search(r"^K:[^\n]*\n", text, re.M)
    if header is None:
        return ""
    body = text[header.end():]
    excluded = re.compile(r'^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*', re.M)
    notation = excluded.sub(lambda match: " " * len(match[0]), body)
    boundary = None
    for match in re.finditer(r"\|(?:\||\]|:)?|:\|", notation):
        boundary = match.end()
    if boundary is None or not re.search(r"[A-Ga-gzZ]", notation[:boundary]):
        return ""
    return text[:header.end() + boundary]


def given_plan_prefix(text: str, given: dict[str, str]) -> str | None:
    """The plan cut at the first given field that is missing or differs, with that field written."""
    fields = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r"(?m)^([a-z_]+):(.*)$", text)]
    for key in PLAN_FIELDS:
        if key not in given:
            continue
        written = next((field for field in fields if field[1] == key), None)
        if written is not None and written[2] == given[key]:
            continue
        if written is not None:
            cut = written[0]
        else:
            later = [f[0] for f in fields if f[1] in PLAN_FIELDS and PLAN_FIELDS.index(f[1]) > PLAN_FIELDS.index(key)]
            cut = min(later) if later else text.index("</think>")
        return text[:cut] + f"{key}: {given[key]}\n"
    return None


def score_metas(abc: str) -> dict:
    """Key, metre and tempo of an ABC score, spelled the way the plan writes them."""
    metas = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        bpm = float(tempo[3]) * 4 * int(tempo[1]) / int(tempo[2])
        metas["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return metas


def validate_sampling(values: dict | None) -> dict:
    """Per-stage sampling with the release defaults where a value is not given."""
    values = values or {}
    out = {}
    for stage, defaults in SAMPLING_DEFAULTS.items():
        out[stage] = {}
        for name, default in defaults.items():
            value = (values.get(stage) or {}).get(name)
            value = default if value is None or value == "" else float(value)
            low, high = SAMPLING_RANGES[name]
            if not low <= value <= high:
                raise ValueError(f"ACE Music {stage} {name} must be between {low} and {high}")
            if isinstance(default, int):
                if not float(value).is_integer():
                    raise ValueError(f"ACE Music {stage} {name} must be a whole number")
                value = int(value)
            out[stage][name] = value
    return out


MUSIC_TOKEN_TASK_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
CAPTION_PROMPT = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"
LYRIC_PROMPT = "# Languages\n{}\n\n# Lyric\n{}<|endoftext|>\n"
TRAINING_LANGUAGES = (
    "en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "tr", "id", "pl", "th", "hi", "sv", "vi", "ar",
    "he", "nl", "zh", "nb", "uk", "el", "tl", "fi", "hu", "cs", "hr", "da", "ca", "ro", "ms", "fa", "sr",
    "pa", "bn", "af", "ta", "az", "sk", "sw", "zu", "lv", "te", "bg", "lt", "kk", "is", "ur", "la")


@dataclass(frozen=True)
class Condition:
    caption: str
    lyrics: str
    duration_seconds: float
    bpm: Any = None
    timesignature: Any = None
    keyscale: Any = None
    vocal_language: Any = None
    caption_source: str = "cot"

    def to_dict(self) -> dict:
        return dict(caption=self.caption, lyrics=self.lyrics, duration_seconds=self.duration_seconds,
                    bpm=self.bpm, timesignature=self.timesignature, keyscale=self.keyscale,
                    vocal_language=self.vocal_language, caption_source=self.caption_source)


class LanguageUnavailable(RuntimeError):
    """The lyrics need a language code and none could be determined."""


_identifier = None


def lyric_words(lyrics: str) -> str:
    """The lyrics without ``[section]`` tags; empty for an instrumental."""
    return re.sub(r"\[[^\]]*\]", " ", lyrics or "").strip()


def dit_language(planned: Any, lyrics: str) -> str:
    """One language code: ``zxx`` for tag-only lyrics, else the plan's, else py3langid's."""
    global _identifier
    words = lyric_words(lyrics)
    if not words:
        return "zxx"
    first = str(planned or "").split(",")[0].strip()
    if first and first not in ("unknown", "und", "zxx", "None", "none", "null", "N/A"):
        return first
    if _identifier is None:
        try:
            from py3langid.langid import MODEL_FILE, LanguageIdentifier
        except ImportError as error:
            raise LanguageUnavailable(
                "The plan gave no lyrics language and py3langid is not installed; "
                "set the ACE Music language explicitly") from error
        _identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
        _identifier.set_languages(list(TRAINING_LANGUAGES))
    return _identifier.classify(words)[0]


def _meta_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    text = str(value).strip()
    return "N/A" if text in {"", "-1", "None", "none", "null", "N/A"} else text


def format_condition(condition: Condition) -> tuple[str, str]:
    timesignature = _meta_text(condition.timesignature)
    if timesignature != "N/A":
        timesignature = timesignature.replace("time signature", "").strip() or "N/A"
    metadata = (f"- bpm: {_meta_text(condition.bpm)}\n"
                f"- timesignature: {timesignature}\n"
                f"- keyscale: {_meta_text(condition.keyscale)}\n"
                f"- duration: {math.ceil(condition.duration_seconds)} seconds\n")
    prompt_text = CAPTION_PROMPT.format(MUSIC_TOKEN_TASK_INSTRUCTION, condition.caption, metadata)
    lyric_text = LYRIC_PROMPT.format(dit_language(condition.vocal_language, condition.lyrics), condition.lyrics)
    return prompt_text, lyric_text


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    overlap: int
    redo: int

    @property
    def locked(self) -> int:
        return self.overlap - self.redo


def stream_windows(frames: int, redo: int, *, fixed_window: bool = False, retake: bool = False,
                   rendered: int = 0) -> list[Window]:
    """The release's window plan: [0,256) first, then 512 new frames behind 256 of overlap."""
    if redo not in REDO_CHOICES:
        raise ValueError("ACE Music redo must be 12, 16 or 32 frames")
    windows, previous = [], rendered
    while previous < frames:
        overlap = min(previous, CONTEXT_FRAMES)
        if fixed_window:
            target = previous - overlap + WINDOW_FRAMES
        else:
            target = previous + HOP_FRAMES if previous or retake else CONTEXT_FRAMES
        end = min(frames, target)
        windows.append(Window(previous - overlap, end, overlap, 0 if retake else min(overlap, redo)))
        previous, retake = end, False
    return windows
