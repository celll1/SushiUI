"""Native prompt encoding with request-scoped null conditioning."""

from .vendor.text.qwen3_vl import Qwen3VLTextEncoder


class IrisTextEncoder(Qwen3VLTextEncoder):
    def null(self, negative_prompt=""):
        # Upstream's disk cache omits weight identity; encode until shared cache wiring exists.
        return self.encode([negative_prompt])
