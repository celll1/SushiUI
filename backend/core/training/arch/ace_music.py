"""ACE Music V1 Flash plan-stage language-model training handler."""
from __future__ import annotations

from core.training.arch.base_arch import ArchHandler, PHASE2_PENDING, declare_adapter_capability, resolve_scope_csv
from core.training.components.wiring import ACE_MUSIC_WIRING


class AceMusicArchHandler(ArchHandler):
    name = "ace_music"
    wiring = ACE_MUSIC_WIRING
    adapter_capability = declare_adapter_capability(
        "ace_music", additive_family=False, initial_dora="deferred",
        additive_reason=PHASE2_PENDING,
        quantized_base_reason="ACE Music trains LoRA over its dense BF16 language model; no quantized base is loaded",
    )
    velocity_sign = None  # token cross-entropy, no velocity target
    pixel_align = 1
    consumes_reconstruction_loss_weight = False
    consumes_crop_decode_loss = False

    def lora_adapter_class(self):
        from core.training.adapters import AceMusicLoRAAdapter
        return AceMusicLoRAAdapter

    def lora_adapter_kwargs(self, trainer):
        from api.param_defaults import TRAINING_DEFAULTS
        objective = str((trainer.config or {}).get(
            "ace_music_training_objective", TRAINING_DEFAULTS["ace_music_training_objective"]))
        scope_csv = resolve_scope_csv(trainer, "ace_music_lora_scope", TRAINING_DEFAULTS["ace_music_lora_scope"])
        wanted = {part.strip() for part in scope_csv.split(",") if part.strip()}
        unknown = wanted - {"attention", "mlp"}
        if unknown:
            raise ValueError(f"Unknown ACE Music LoRA scope(s): {sorted(unknown)}")
        return {"objective": objective, "scope": {"attention": "attention" in wanted, "mlp": "mlp" in wanted}}

    def load_components(self, trainer) -> None:
        from core.training.ops.ace_music_ops import load_components
        load_components(trainer)

    def setup_block_swap(self, trainer) -> None:
        if int(getattr(trainer, "blocks_to_swap", 0) or 0):
            raise ValueError("ACE Music plan training does not support block swap")

    def depth_blocks(self, trainer):
        return getattr(getattr(trainer, "transformer", None), "layers", None)

    def setup_attention_backend(self, trainer) -> None:
        if getattr(trainer, "attention_backend", "native") != "native":
            raise ValueError("ACE Music training supports native attention only")

    def encode_prompt(self, trainer, prompt, *, requires_grad: bool = False):
        raise NotImplementedError("ACE Music builds its chat token sequences inside its training loop")

    def vae_encode(self, trainer, image_tensor, **kwargs):
        raise NotImplementedError("ACE Music plan training does not consume audio latents")

    def vae_decode(self, trainer, latents, *, latent_h=None, latent_w=None):
        raise NotImplementedError("ACE Music plan training has no training-time samples")

    def train_step(self, trainer, ctx):
        raise NotImplementedError("ACE Music uses its token-native training loop")

    def sample(self, trainer, sample_ctx):
        return None
