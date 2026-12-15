"""CPU contracts of the ACE Music plan-stage training core: target format, masking, loss and LoRA targets."""

import torch

from core.models.ace_music.ace_music_lora import iter_ace_music_lora_targets, normalize_stages
from core.models.ace_music.plan_training import (build_plan_example, collate, plan_fields, plan_loss,
                                                 plan_text)
from ace_music_vendor_test import tiny_config

MODEL_PLAN = (
    "<think>\nbpm: 86\ncaption: A mellow, instrumental lo-fi hip-hop track built around a warm electric piano\n"
    "  playing gentle chords with a touch of vinyl crackle texture. A clean-toned electric\n"
    "  guitar weaves melodic lines throughout the piece.\nduration: 30\nkeyscale: C major\nlanguage: unknown\n"
    "timesignature: 4\n</think>")


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 97 for c in text]


def test_plan_text_reproduces_a_model_written_plan():
    import yaml
    fields = yaml.safe_load(MODEL_PLAN.removeprefix("<think>\n").removesuffix("</think>"))
    assert plan_text(fields) == MODEL_PLAN


def test_plan_fields_normalise_and_drop_unusable_values():
    fields, dropped = plan_fields(" soft piano ", 95.4, {"bpm": "120.0", "keyscale": "Bb  minor",
                                                        "timesignature": "3", "language": "xx"})
    assert fields == {"caption": "soft piano", "duration": 95, "bpm": 120, "keyscale": "B♭ minor",
                      "timesignature": 3}
    assert dropped == ["language"]
    fields, dropped = plan_fields("c", None, {"bpm": "fast", "keyscale": "H dur", "timesignature": "4/4"})
    assert fields == {"caption": "c"} and dropped == ["bpm", "keyscale", "timesignature"]


def test_example_masks_the_chat_and_collate_pads_after_tokens():
    tokenizer = CharTokenizer()
    first = build_plan_example(tokenizer, caption="lo-fi beat", lyrics="", plan_caption=None,
                               duration_seconds=31.2, meta={})
    second = build_plan_example(tokenizer, caption="a longer caption for the second song", lyrics="[Verse]\nla",
                                plan_caption="detailed", duration_seconds=12, meta={"bpm": "90"})
    target = tokenizer.encode(plan_text({"caption": "lo-fi beat", "duration": 31}))
    assert first["labels"][-len(target):] == target and set(first["labels"][:-len(target)]) == {-100}
    ids, labels = collate([first, second], pad_id=0)
    assert ids.shape[1] == max(len(first["input_ids"]), len(second["input_ids"]))
    assert (labels[0, len(first["labels"]):] == -100).all()


def _tiny_lm():
    from core.models.ace_music.vendor.lm import LoopInjection, LoopedLM
    torch.manual_seed(4)
    lm = LoopedLM(tiny_config(), depth=2)
    for parameter in lm.parameters():
        parameter.data.normal_(0, 0.08)
    lm.loop = LoopInjection.from_weights({"projection.weight": torch.randn(64, 64) * 0.1,
                                          "log_a": torch.randn(64), "dt_bias": torch.randn(64)},
                                         width=64, dtype=torch.float32, context=128, ortho_eps=1e-6)
    return lm


def test_plan_loss_with_checkpointing_matches_plain_backward():
    lm = _tiny_lm().train()
    ids = torch.randint(0, 97, (2, 21))
    labels = ids.clone()
    labels[:, :12] = -100
    labels[1, 17:] = -100
    losses, grads = [], []
    for checkpointing in (False, True):
        lm.zero_grad()
        lm.gradient_checkpointing = checkpointing
        loss = plan_loss(lm, ids, labels)
        loss.backward()
        losses.append(loss.detach())
        grads.append(lm.layers[9].linear_attn.in_proj_qkv.weight.grad.clone())
    torch.testing.assert_close(losses[0], losses[1])
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-6)
    with torch.no_grad():
        logits = lm.logits(lm(ids))[:, :-1]
        mask = labels[:, 1:] != -100
        expected = torch.nn.functional.cross_entropy(logits[mask], labels[:, 1:][mask])
    torch.testing.assert_close(losses[0], expected)


def test_lora_targets_cover_mixers_and_mlp():
    lm = _tiny_lm()
    attention = list(iter_ace_music_lora_targets(lm, {"attention": True}))
    both = list(iter_ace_music_lora_targets(lm, {"attention": True, "mlp": True}))
    assert len(attention) == 18 * 5 + 6 * 4 and len(both) == len(attention) + 24 * 3
    assert {t.path for t in attention if t.path.startswith("layers.3.")} == {
        f"layers.3.self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "o_proj")}
    assert normalize_stages("") == ("plan",) and normalize_stages("plan, abc") == ("plan", "abc")
