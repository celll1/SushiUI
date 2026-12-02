from core.prompts.prompt_parser import parse_prompt_attention
from core.prompts.prompt_schedule import PromptTexts, build_prompt_schedule


def test_edits_preserve_positions_and_follow_global_steps_in_nested_branches():
    schedule = build_prompt_schedule(10, "x [x:b:0.6] [b:[c:d:0.3]:0.6] <[e:0.3]> [f::8]!")
    assert schedule.ends == (3, 6, 8, 10)
    assert [value.positive for value in schedule.values] == [
        "x x b <> f!", "x x b <e> f!", "x b d <e> f!", "x b d <e> !",
    ]


def test_step_endpoints_and_unreachable_edits():
    schedule = build_prompt_schedule(100, "[a:b:0][c:d:1][e:f:.58][g:h:100][i:j:200]")
    assert schedule.ends == (1, 58, 100)
    assert schedule.at_step(0).positive == "bcegi"
    assert schedule.at_step(1).positive == "bdegi"
    assert schedule.at_step(58).positive == "bdfgi"


def test_literal_brackets_and_weights_pass_through_to_attention_parser():
    prompt = r"\[literal:0.2\] [quiet] (strong:1.2) [plain:(negative:-1):0.5] [bad:0..5]"
    schedule = build_prompt_schedule(4, prompt)
    assert schedule.ends == (2, 4)
    assert schedule.values[0].positive == r"\[literal:0.2\] [quiet] (strong:1.2) plain [bad:0..5]"
    assert not schedule.values[0].has_negative_weight
    assert schedule.values[1].has_negative_weight
    assert ("negative", -1.0) in parse_prompt_attention(schedule.values[1].positive)
    assert ("quiet", 1 / 1.1) in parse_prompt_attention(schedule.values[1].positive)
    assert ("strong", 1.2) in parse_prompt_attention(schedule.values[1].positive)


def test_joint_schedule_deduplicates_encoding_and_supports_revisiting_steps():
    schedule = build_prompt_schedule(8, "a", "[x:[y:x:5]:2]", "[v:w:7]")
    assert schedule.ends == (2, 5, 7, 8)
    assert schedule.values == (
        PromptTexts("a", "x", "v"), PromptTexts("a", "y", "v"),
        PromptTexts("a", "x", "v"), PromptTexts("a", "x", "w"),
    )
    calls = []

    def encode(texts):
        calls.append(texts)
        return object()

    conditioning = schedule.map(encode)
    assert len(calls) == 3
    cursor = conditioning.cursor()
    first = cursor.current
    assert not cursor.advance(1)
    assert cursor.advance(2)
    assert not cursor.advance(2)
    assert cursor.advance(5)
    assert cursor.current is first
    assert cursor.advance(7)
    assert cursor.advance(3)
    assert cursor.current is conditioning.at_step(3)


def test_unedited_and_non_changing_prompts_form_one_interval():
    assert build_prompt_schedule(5, "[quiet] (strong:1.2)", "neutral").ends == (5,)
    assert build_prompt_schedule(5, "[a:a:2]").values == (PromptTexts("a", "", ""),)
    assert build_prompt_schedule(0, "a").at_step(0).positive == "a"


def test_segment_change_discards_both_prediction_caches():
    import torch

    from core.inference.fbcache import FirstBlockCache
    from core.inference.spectrum_forecaster import SpectrumForecaster

    cursor = build_prompt_schedule(8, "[a:b:2]").cursor()
    spectrum = SpectrumForecaster(8, warmup_steps=1, window_size=6, flex_window=0)
    fbcache = FirstBlockCache(threshold=0.1)
    indicator = torch.ones(2)
    assert not fbcache.use_cache(indicator, 0)
    fbcache.store(indicator)
    assert fbcache.use_cache(indicator, 1)
    spectrum.record(1, indicator)
    assert not spectrum.is_anchor(2)

    assert cursor.advance(2, spectrum, fbcache)
    assert spectrum.is_anchor(2)
    assert fbcache.get() is None
    assert not fbcache.use_cache(indicator, 2)
    spectrum.record(2, -indicator)
    torch.testing.assert_close(spectrum.forecast(4), -indicator, atol=0.1, rtol=0)
    assert not cursor.advance(3, spectrum, fbcache)
