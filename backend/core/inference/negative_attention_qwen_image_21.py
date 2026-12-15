"""Qwen-Image 2.1 hook for ``negative_attention_routing`` (math in ``core.inference.negative_attention``).

Target-image queries attend one softmax over ``[prefix ; target]``. Text and
condition-image prefix tokens never attend to the target and modulate from t=0,
so the negative and empty-prompt prefixes are extracted once per generation
(``kv_cache_mode="prefix"``). Each layer attends the target keys once and merges
the three prefixes in exactly (``joint_routed_output``).
"""

from core.inference.negative_attention import NegativeAttention, joint_routed_output


class QwenNegativeAttention:
    """Routing state armed on every block's attention during the conditional pass."""

    def __init__(self, alpha, negative_cache, null_cache):
        self.routing = NegativeAttention(negative_cache, null_cache, alpha)

    def target_output(self, block_idx, query, key, value, prefix_len, key_valid):
        """Routed BSHD output of target ``query`` over ``key``/``value`` = ``[positive prefix ; target (; refs)]``."""
        contexts = [(key[:, :prefix_len], value[:, :prefix_len],
                     None if key_valid is None else key_valid[:, :prefix_len])]
        for cache in (self.routing.negative, self.routing.null):
            contexts.append((*cache.get_layer(block_idx).get(), cache.key_valid))
        return joint_routed_output(query, key[:, prefix_len:], value[:, prefix_len:], contexts, self.routing)


def arm(transformer, state):
    if state is not None:
        from core.models.qwen_image_21.vendor.transformer import QwenImage21AttnProcessor
        if any(not isinstance(block.attn.processor, QwenImage21AttnProcessor)
               for block in transformer.transformer_blocks):
            raise ValueError(
                "Qwen-Image 2.1 negative attention routing requires QwenImage21AttnProcessor"
            )
    for block in transformer.transformer_blocks:
        block.attn._negative_attention = state
