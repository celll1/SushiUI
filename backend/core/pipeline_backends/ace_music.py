"""ACE Music V1 Flash audio generation dispatch."""
import random


class AceMusicMixin:
    def _generate_txt2aud_ace_music(self, params, progress_callback=None, step_callback=None):
        from core.inference.cancellation import raise_if_cancelled
        from core.models.ace_music.pipeline import generate
        from core.models.ace_music.vendor.protocol import LanguageUnavailable
        if not self.ace_music_components:
            raise ValueError("Load the ACE Music V1 Flash release directory before generating music")
        seed = params.get("seed")
        seed = random.randrange(2**32) if seed is None or int(seed) < 0 else int(seed)

        def cancelled():
            raise_if_cancelled()
            return False

        bands = {"plan": (0, 500), "abc": (500, 1500), "music": (2000, 5500), "dit": (7500, 2000),
                 "decode": (9500, 500)}

        def progress(stage, n, total):
            if progress_callback:
                start, width = bands[stage]
                progress_callback(start + int(width * min(n, total) / max(total, 1)), 10000)

        from core.models.ace_music.vendor.protocol import ABC_TOKENS
        score = str(params.get("ace_music_score") or "").strip()
        if score:
            count = len(self.ace_music_components["lm_tokenizer"].encode(score, add_special_tokens=False))
            if count > ABC_TOKENS:
                from api.error_handlers import ValidationError
                raise ValidationError("ACE Music score is too long",
                                      detail=f"The score has {count} tokens; the score stage holds {ABC_TOKENS}.")
        try:
            return generate(self.ace_music_components, params, self.device, seed, cancelled, progress)
        except LanguageUnavailable as exc:
            from api.error_handlers import ValidationError
            raise ValidationError("ACE Music needs the lyrics language", detail=str(exc)) from exc
