"""Anima training and native image-grid contracts."""

from __future__ import annotations

from core.training.arch.base_arch import (
    ArchHandler, SampleContext, TrainStepContext, resolve_scope_csv,
    PHASE2_PENDING, QUANTIZED_ADDITIVE_PENDING,
    declare_adapter_capability,
)
from core.training.components.wiring import ANIMA_WIRING


class AnimaArchHandler(ArchHandler):
    cfg_null_stage = "caption"
    dit_checkpoint_block_count = 28
    supports_dit_partition_training = True
    supports_grid_checkpointing = True

    def activation_dispatch_workload(self, trainer, latents):
        from core.models.anima.partition_training import activation_workload
        return activation_workload(trainer, latents)

    def dit_partition_adapter(self):
        from core.models.anima.partition import AnimaPartitionAdapter
        return AnimaPartitionAdapter()

    # Its forward installs these on the inner module (ops/anima_ops.py).
    consumes_block_loop_features = True
    name = "anima"
    wiring = ANIMA_WIRING
    adapter_capability = declare_adapter_capability(
        "anima",
        additive_family=True,
        initial_dora="dense_only",
        additive_reason=PHASE2_PENDING,
        quantized_base_reason=(
            f"{QUANTIZED_ADDITIVE_PENDING}; this loader can produce FP8/INT8 "
            f"Linears"),
    )
    wires_sample_step_progress = True
    pixel_align = 16  # vae_scale(8) * patch_spatial(2); patchify asserts on non-/16 dims
    # noisy_latents = (1-sigma)*latents + sigma*noise (ops/anima_ops.py train_step).
    # sampler t=0 is clean.
    timestep_convention = "t0"
    # ops/anima_ops.py train_step: target = noise - latents.
    velocity_sign = "eps_minus_x0"
    consumes_reconstruction_loss_weight = True
    consumes_crop_decode_loss = True
    supplies_predicted_latent = True

    def resolve_wiring(self,trainer):
        from core.models.components.latent_adapter import NormalizedImageVAE
        vae=getattr(trainer,"vae",None)
        if isinstance(vae,NormalizedImageVAE):
            self.pixel_align=vae.pixel_alignment(2)
            return self.wiring.replace(latent_channels=vae.config.latent_channels,
                latent_ndim=4,vae_scale_factor=vae.spatial_scale_factor,
                vae_norm="identity",vae_norm_pack=1)
        return getattr(trainer,"wiring",None) or self.wiring

    def calibrate_before_training(self,trainer,datasets,bucket_manager):
        from core.models.anima.local_refiner import validate_buckets
        validate_buckets(trainer,bucket_manager)
        from core.models.anima.vae_alignment import calibrate
        calibrate(trainer,datasets)

    def apply_vae_swap(self,trainer,resolved,module=None):
        from core.models.components.native_codec_io import declaration, restore_codec
        native = declaration(trainer.transformer)
        if native is not None:
            from core.models.components.latent_io import ResizeReport
            trainer.vae, trainer.vae_identity = restore_codec(
                module if module is not None else trainer.vae, resolved, native)
            trainer.vae_latent_channels = native['channels']
            trainer.wiring = self.resolve_wiring(trainer)
            return ResizeReport((), native['channels'], native['channels'], native['channels'], 0, 0)
        pair=getattr(trainer.transformer,"vae_latent_bridge",None)
        if pair is None:
            if module is not None:
                from core.models.components.latent_io import resize_latent_io
                from dataclasses import replace
                trainer.vae=module
                trainer.vae_identity=replace(resolved,state_dict=None)
                trainer.vae_latent_channels=resolved.latent_channels
                trainer.wiring=self.wiring.replace(latent_channels=resolved.latent_channels,
                    vae_scale_factor=resolved.scale_factor,vae_norm=resolved.norm,vae_norm_pack=resolved.norm_pack)
                return resize_latent_io(trainer.transformer,self.wiring.latent_io,resolved.latent_channels)
            from core.training.vae_swap import initialization_mode
            if module is None and initialization_mode(trainer.config,"anima")=="paired_spatial":
                from core.models.anima.vae_alignment import initialize_swap
                return initialize_swap(trainer,resolved,handler=self)
            raise ValueError('Legacy zero Anima swaps are restore-only; use paired_spatial for fresh clean-head initialization')
        if module is None and resolved.source!=pair.declaration["source"]:
            raise ValueError("Changing an aligned Anima VAE requires a fresh base checkpoint")
        from dataclasses import replace
        from core.models.components.latent_io import ResizeReport
        trainer.vae_identity=replace(resolved,state_dict=None)
        trainer.vae_latent_channels=pair.declaration["new_channels"]
        trainer.wiring=self.resolve_wiring(trainer)
        width=trainer.transformer.in_channels
        return ResizeReport((),width,width,width,0,0)

    def check_vae_compatibility(self,facts,*,trainer=None,base_model_path=None):
        scale=facts.get("scale_factor")
        if facts.get("ndim") not in (4,5) or type(scale) is not int or scale<1:
            return False,"Anima VAE swap requires declared image codec geometry"
        return True,None

    def lora_adapter_class(self):
        from core.training.adapters import AnimaLoRAAdapter
        return AnimaLoRAAdapter

    def lora_adapter_kwargs(self, trainer):
        # Default = DEFAULT_TRAINING_SCOPE (attention + mlp + llm_adapter, no
        # AdaLN modulation).
        scope_csv = resolve_scope_csv(
            trainer, "anima_lora_scope", "attention,mlp,llm_adapter")
        wanted = {tok.strip(): True for tok in scope_csv.split(",") if tok.strip()}
        adapter_override = trainer.config.get("train_adapter")
        if adapter_override is not None:
            wanted["llm_adapter"] = bool(adapter_override)
        elif hasattr(trainer, "train_llm_adapter") or "train_llm_adapter" in trainer.config:
            wanted["llm_adapter"] = bool(
                getattr(trainer, "train_llm_adapter",
                        trainer.config.get("train_llm_adapter", True))
            )
        return {"scope": {
            "attention": wanted.get("attention", True),
            "mlp": wanted.get("mlp", True),
            "mod": wanted.get("mod", False),
            "llm_adapter": wanted.get("llm_adapter", True),
        }}

    def load_components(self, trainer) -> None:
        # P3b: body lives in ops/anima_ops (shared with the base_trainer
        # load-time dispatcher, which cannot route via self.arch — self.arch
        # binds after loading; see the construction-order note in anima_ops).
        from core.training.ops import anima_ops
        anima_ops.load_components(trainer)

    def setup_block_swap(self, trainer) -> None:
        # P3b: body lives in ops/anima_ops (shared with the base_trainer
        # setup_anima_block_swap delegator, called late by mode subclasses).
        from core.training.ops import anima_ops
        anima_ops.setup_block_swap(trainer)

    def depth_blocks(self, trainer):
        transformer = getattr(trainer, "transformer", None)
        return getattr(transformer, "blocks", None)

    def repa_tap(self, trainer):
        # The tap sits on the Anima DiT itself, whose block loop stashes the
        # image stream [B, T, H, W, D] — already a grid, so no token slice.
        # Same `inner` resolution as the TREAD/BlockSkip arming in
        # ops/anima_ops.train_step, so both write to one module.
        from core.training.repa import RepaTapPoint

        inner = getattr(trainer.transformer, "module", trainer.transformer)
        return RepaTapPoint(module=inner,
                            hidden_size=int(inner.model_channels),
                            depth=len(inner.blocks))

    def setup_attention_backend(self, trainer) -> None:
        # P3b: body lives in ops/anima_ops (shared with base_trainer delegator).
        from core.training.ops import anima_ops
        anima_ops.setup_attention_backend(trainer, trainer.attention_backend)

    def encode_prompt(self, trainer, prompt, *, requires_grad: bool = False):
        # P4: body lives in ops/anima_ops (shared with base_trainer delegator).
        from core.training.ops import anima_ops
        return anima_ops.encode_prompt(trainer, prompt)

    def collate_aux(self, trainer, batch) -> dict:
        # P4: body lives in ops/anima_ops (shared with base_trainer call sites).
        # Overrides the base_arch no-op default; the train-loop dispatches here
        # via ``self.arch.collate_aux`` only on the ``is_anima`` branch.
        from core.training.ops import anima_ops
        return anima_ops.collate_aux(trainer, batch)

    def vae_encode(self, trainer, image_tensor, *, image=None, width=None, height=None,
                   vae_device=None, debug_preprocessing=False):
        from core.training.ops import anima_ops
        return anima_ops.vae_encode(
            trainer, image_tensor, image=image, width=width, height=height,
            vae_device=vae_device, debug_preprocessing=debug_preprocessing,
        )

    def vae_decode(self, trainer, latents, *, latent_h, latent_w):
        raise NotImplementedError("anima.vae_decode: phase P5/P7")

    def train_step(self, trainer, ctx: TrainStepContext):
        # P6b: verbatim body in ops/anima_ops.train_step. The LLM-adapter payload
        # rides in ctx.anima_aux (the dispatcher extracts it from mnt_attention_mask
        # when that is a dict); text tensor is ctx.text_embeddings.
        from core.training.ops import anima_ops
        return anima_ops.train_step(
            trainer,
            latents=ctx.latents,
            prompt_embeds=ctx.text_embeddings,
            anima_aux=ctx.anima_aux,
            timesteps=ctx.timesteps,
            debug_save_path=ctx.debug_save_path,
            debug_captions=ctx.debug_captions,
            debug_reference_image_paths=ctx.debug_reference_image_paths,
            profile_vram=ctx.profile_vram,
            alphas_cumprod_cached=ctx.alphas_cumprod_cached,
            repa_pixels=ctx.repa_pixels,
            cfg_drop_mask=ctx.cfg_drop_mask,
        )

    def sample(self, trainer, sample_ctx: SampleContext):
        # P7: verbatim body in ops/anima_ops.generate_sample.
        from core.training.ops import anima_ops
        return anima_ops.generate_sample(
            trainer,
            prompt=sample_ctx.prompt,
            height=sample_ctx.height,
            width=sample_ctx.width,
            num_inference_steps=sample_ctx.num_inference_steps,
            guidance_scale=sample_ctx.guidance_scale,
            timestep_shift=sample_ctx.anima_timestep_shift,
            seed=sample_ctx.seed,
            negative_prompt=sample_ctx.negative_prompt,
            cfg_schedule_type=sample_ctx.cfg_schedule_type,
            cfg_schedule_min=sample_ctx.cfg_schedule_min,
            cfg_schedule_max=sample_ctx.cfg_schedule_max,
            cfg_schedule_power=sample_ctx.cfg_schedule_power,
            cfg_initial_update_enabled=sample_ctx.cfg_initial_update_enabled,
            cfg_initial_update_max_rms=sample_ctx.cfg_initial_update_max_rms,
            cfg_initial_update_sigma_min=sample_ctx.cfg_initial_update_sigma_min,
            cfg_guidance_interval_enabled=sample_ctx.cfg_guidance_interval_enabled,
            cfg_guidance_interval_sigma_max=sample_ctx.cfg_guidance_interval_sigma_max,
            cfg_rescale_snr_alpha=sample_ctx.cfg_rescale_snr_alpha,
            dynamic_threshold_percentile=sample_ctx.dynamic_threshold_percentile,
            dynamic_threshold_mimic_scale=sample_ctx.dynamic_threshold_mimic_scale,
            step_progress_callback=sample_ctx.step_progress_callback,
        )
