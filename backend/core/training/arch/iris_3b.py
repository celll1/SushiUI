"""Iris pixel-flow hooks for the shared training spine."""

from core.training.arch.base_arch import ArchHandler, declare_adapter_capability
from core.models.components.wiring import IRIS_3B_WIRING
from core.training.ops import iris_3b_ops as ops


class Iris3BArchHandler(ArchHandler):
    name = "iris_3b"
    wiring = IRIS_3B_WIRING
    pixel_align = 16
    dit_checkpoint_block_count = 24
    supports_dit_partition_training = True
    timestep_convention = "t0"
    velocity_sign = "eps_minus_x0"
    cfg_null_stage = "caption"
    consumes_reconstruction_loss_weight = True
    consumes_crop_decode_loss = True
    consumes_control_crop_decode_loss = True
    supplies_predicted_latent = True
    supplies_control_predicted_latent = True
    guidance_loss_live_text_encoder = True
    consumes_block_loop_features = True
    wires_sample_step_progress = True
    adapter_capability = declare_adapter_capability("iris_3b", additive_family=True,
        initial_dora="dense_only", additive_reason="Iris dense LoRA/LoHa/LoKr and their decomposed forms are enabled",
        quantized_base_additive_family=True,
        quantized_base_reason="Additive Iris adapters use a pinned dequant forward; DoRA requires a floating base")

    def dit_partition_adapter(self):
        from core.models.iris_3b.partition import IrisPartitionAdapter
        return IrisPartitionAdapter()

    def lora_adapter_class(self):
        from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter
        return Iris3BLoRAAdapter

    def resolve_wiring(self, trainer):
        cfg = trainer.iris_3b_config
        self.pixel_align = cfg.model.patch_size
        return self.wiring.replace(te_out_dim=cfg.text_encoder.dim)

    def load_components(self, trainer):
        ops.load_components(trainer)

    def setup_block_swap(self, trainer):
        from core.models.iris_3b.training_memory import setup_block_swap
        setup_block_swap(trainer)

    def setup_attention_backend(self, trainer):
        ops.setup_attention_backend(trainer)

    def encode_prompt(self, trainer, prompt, *, requires_grad=False, reference_image_paths=None, cfg_null=False):
        return ops.encode_prompt(trainer, prompt, requires_grad=requires_grad,
                                 reference_image_paths=reference_image_paths, cfg_null=cfg_null)

    def vae_encode(self, trainer, image_tensor, **kwargs):
        return ops.vae_encode(trainer, image_tensor, **kwargs)

    def vae_decode(self, trainer, latents, *, latent_h, latent_w):
        return latents

    def check_vae_compatibility(self, facts, **kwargs):
        return False, "Iris generates native RGB pixels without a VAE"

    def depth_blocks(self, trainer):
        from core.models.iris_3b.training_memory import block_layers
        return block_layers(trainer.transformer)

    def repa_tap(self, trainer):
        from core.training.repa import RepaTapPoint
        return RepaTapPoint(module=trainer.transformer,
            hidden_size=trainer.iris_3b_config.model.hidden_size,
            depth=len(trainer.transformer.blocks))

    def train_step(self, trainer, ctx):
        from core.training.ops import iris_3b_ops
        return iris_3b_ops.train_step(trainer, ctx)

    def sample(self, trainer, sample_ctx):
        return ops.generate_sample(trainer, sample_ctx)
