"""SD1.5 and SDXL conditioning carried across a prompt interval."""

from typing import NamedTuple

import torch


class SDConditioning(NamedTuple):
    positive: torch.Tensor
    negative: torch.Tensor
    pooled: torch.Tensor | None
    negative_pooled: torch.Tensor | None
    nag: torch.Tensor | None
    nag_pooled: torch.Tensor | None
    weights: dict[str, torch.Tensor | None] | None
    # negative_attention_routing: the negative text and the empty prompt, each encoded on its own.
    routed: torch.Tensor | None = None
    null: torch.Tensor | None = None

    def to(self, device, dtype=None):
        def move(tensor):
            return tensor.to(device=device, dtype=dtype) if tensor is not None else None

        weights = None if self.weights is None else {key: move(value) for key, value in self.weights.items()}
        return self._replace(**{field: move(getattr(self, field)) for field in self._fields if field != "weights"},
                             weights=weights)


def sd_img2img_start_step(steps, strength, override=None):
    if override is not None:
        return override
    return max(steps - min(int(steps * strength), steps), 0)
