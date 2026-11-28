"""Indexed literal caption matching with conservative script boundaries."""

import unicodedata


def auxiliary_caption_types(config):
    if not config or not config.get("enabled") or not config.get("match_natural_language"):
        return ()
    return ("natural_language", "tags") if config.get("caption_auto_discover") else ("natural_language",)


def normalize_name(value):
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().replace("_", " ").split())


def concept_name(value):
    """Concept key in caption tag form: parentheses escaped as ``normalize_tag_for_output`` writes them.

    Prompt emphasis uses bare parentheses, so only the escaped form names a tag unambiguously.
    """
    from .tag_group_utils import normalize_tag_for_output
    name = normalize_name(value)
    return normalize_tag_for_output(name) if name else name


def caption_text(value):
    """A name or caption as natural-language text writes it: parentheses unescaped."""
    return normalize_name(str(value).replace("\\(", "(").replace("\\)", ")"))


_PUNCTUATION = str.maketrans({char: " " for char in "-‐‑‒–—﹘﹣"} | {
    char: "'" for char in "‘’ʼ＇"})


def _text(value, script_aware):
    value = caption_text(value)
    return " ".join(value.translate(_PUNCTUATION).split()) if script_aware else value


def _word(char):
    return char.isalnum() or char == "_" or unicodedata.category(char).startswith("M")


def _hiragana(char):
    return "\u3041" <= char <= "\u3096"


def _cjk(char):
    return ("\u3400" <= char <= "\u9fff" or "\uf900" <= char <= "\ufaff"
            or "\u30a1" <= char <= "\u30fa" or "\uff66" <= char <= "\uff9d"
            or "\U00020000" <= char <= "\U0003134f")


def _boundary(outside, inside, script_aware):
    if not outside or not _word(outside):
        return True
    # Japanese particles are Hiragana; adjacent Han/Katakana still reject partial names.
    return script_aware and _cjk(inside) and _hiragana(outside)


class CaptionMatcher:
    def __init__(self, names, *, script_aware=False):
        self.script_aware = script_aware
        self.trie = {}
        owners = {}
        for name, aliases in sorted(names.items()):
            for alias in (name, *aliases):
                phrase = _text(alias, script_aware)
                if not phrase:
                    continue
                if phrase in owners and owners[phrase] != name:
                    raise ValueError(f"Ambiguous concept caption alias {phrase!r}: {owners[phrase]!r}, {name!r}")
                owners[phrase] = name
                node = self.trie
                for char in phrase:
                    node = node.setdefault(char, {})
                node[None] = name

    def match(self, caption):
        text = _text(caption, self.script_aware)
        matched = set()
        for begin, char in enumerate(text):
            if char not in self.trie or not _boundary(text[begin - 1] if begin else "", char, self.script_aware):
                continue
            node = self.trie
            for end in range(begin, len(text)):
                node = node.get(text[end])
                if node is None:
                    break
                name = node.get(None)
                if name is not None and _boundary(text[end + 1] if end + 1 < len(text) else "", text[end], self.script_aware):
                    matched.add(name)
        return matched
