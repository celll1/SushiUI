"""Native prompt encoding with request-scoped null conditioning."""

from .vendor.text.qwen3_vl import Qwen3VLTextEncoder


class IrisTextEncoder(Qwen3VLTextEncoder):
    def encode_training(self, prompts):
        return self._run(prompts)

    def null(self, negative_prompt=""):
        # Upstream's disk cache omits weight identity; encode until shared cache wiring exists.
        return self.encode([negative_prompt])
