"""Bailing tokenizer loading keeps the serialized byte-level BPE backend."""

import json
import os
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.models.ming_image_01.vendor.tokenization_bailing import BailingTokenizer

SPECIAL = ["<|startoftext|>", "<|endoftext|>", "[CLS]", "[gMASK]", "<|role_end|>", "<role>", "</role>"]
TEMPLATE = ("<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|>"
            "<role>HUMAN</role>a witch with long hair holding a wooden staff<|role_end|><role>ASSISTANT</role>")
package_dir = os.environ.get("SUSHIUI_MING_TOKENIZER_PACKAGE")
PACKAGE = Path(package_dir) if package_dir else None


def write_package(directory):
    backend = Tokenizer(BPE())
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(["a witch with long hair holding a wooden staff", "detailed thinking off",
                                 "HUMAN ASSISTANT SYSTEM 你是一个友好的AI助手。"] * 8,
                                BpeTrainer(vocab_size=400, special_tokens=SPECIAL,
                                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    backend.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<|startoftext|>", "eos_token": "<|role_end|>", "pad_token": "<|role_end|>",
        "cls_token": "[CLS]", "gmask_token": "[gMASK]", "additional_special_tokens": ["<role>", "</role>"],
        "add_bos_token": False, "add_eos_token": False, "clean_up_tokenization_spaces": False,
        "chat_template": "unused"}), encoding="utf-8")
    return backend


def test_from_pretrained_keeps_serialized_merges_and_byte_level_pretokenizer(tmp_path):
    reference = write_package(tmp_path)
    tokenizer = BailingTokenizer.from_pretrained(str(tmp_path), local_files_only=True)
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    assert backend["model"]["merges"] and backend["pre_tokenizer"] is not None
    ids = tokenizer(TEMPLATE, add_special_tokens=False)["input_ids"]
    assert ids == reference.encode(TEMPLATE, add_special_tokens=False).ids
    assert tokenizer.decode(ids) == TEMPLATE


def test_cache_tokenizer_identity_ignores_padding_state_and_separates_mergeless_backend(tmp_path):
    from types import SimpleNamespace
    from transformers import PreTrainedTokenizerFast
    from core.models.ming_image_01.cache import tokenizer_identity
    write_package(tmp_path)
    tokenizer = BailingTokenizer.from_pretrained(str(tmp_path), local_files_only=True)
    before = tokenizer_identity(SimpleNamespace(tokenizer=tokenizer))
    tokenizer(["a witch", "a witch with long hair"], padding=True)
    assert tokenizer_identity(SimpleNamespace(tokenizer=tokenizer)) == before
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    backend["model"]["merges"], backend["pre_tokenizer"] = [], None
    mergeless = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(backend)))
    assert tokenizer_identity(SimpleNamespace(tokenizer=mergeless)) != before


@pytest.mark.skipif(PACKAGE is None or not (PACKAGE / "tokenizer.json").is_file(),
                    reason="set SUSHIUI_MING_TOKENIZER_PACKAGE to the official tokenizer directory")
def test_official_template_roles_are_special_and_prompt_words_are_merged():
    tokenizer = BailingTokenizer.from_pretrained(str(PACKAGE), local_files_only=True)
    ids = tokenizer(TEMPLATE, add_special_tokens=False)["input_ids"]
    assert ids == Tokenizer.from_file(str(PACKAGE / "tokenizer.json")).encode(TEMPLATE, add_special_tokens=False).ids
    assert tokenizer.decode(ids) == TEMPLATE
    tokens = tokenizer.convert_ids_to_tokens(ids)
    human = tokens.index("<role>", 1)
    assert tokens[human:human + 4] == ["<role>", "H", "UMAN", "</role>"]
    assert "Ġwitch" in tokens and "Ġhair" in tokens
