"""Offline Anima token-lift U-Net ablations using the shared residual runtime."""
import torch
from torch.nn import functional as F

from .vae_token_lift import AnimaTokenLiftProbe


class RestorePolicy:
    def __init__(self, up):
        self.mode = up

    def down(self, region, grid, pooled):
        return pooled

    def up(self, region, update):
        return update

    def up_from_coarse(self, region, delta, update):
        if self.mode == 'bilinear':
            return None
        return F.interpolate(delta, size=update.shape[-2:], mode='nearest')-update

    def before(self, index, hidden, prefix, height, width):
        return hidden

    def after(self, index, hidden, prefix, height, width):
        return hidden


def pool_rotary(rotary, old_height, old_width, height, width):
    if old_height % height or old_width % width or rotary.shape[0] != old_height*old_width:
        raise ValueError('Rotary pooling requires a divisible image grid')
    channels = rotary.shape[-1]
    grid = rotary.reshape(1, old_height, old_width, channels).permute(0, 3, 1, 2)
    pooled = F.avg_pool2d(grid, (old_height//height, old_width//width))
    return pooled.permute(0, 2, 3, 1).reshape(height*width, 1, 1, channels)


class AnimaLiftUNetProbe(AnimaTokenLiftProbe):
    """Full-canvas, image-only probe; policies are experimental, not artifact topology."""

    def __init__(self, backbone, regions, *, up='nearest', position='parent_average', down='avg_pool'):
        super().__init__(backbone)
        if up not in ('nearest', 'bilinear') or position not in ('parent_average', 'coarse_integer', 'doubled'):
            raise ValueError('Unsupported token-lift U-Net ablation policy')
        if down not in ('avg_pool', 'rms_pool'):
            raise ValueError('Unsupported token-lift pooling policy')
        from core.models.anima.residual_unet import native_config
        from core.rewiring.spec import OPERATORS, build_spec
        declared = [dict(region, **dict(OPERATORS, down=down)) for region in regions]
        self.topology = build_spec('anima', [dict(name='main', block_count=len(backbone.blocks))],
                                   declared, native_config(backbone))
        self.up_policy, self.position_policy, self.down_policy = up, position, down

    def _run_backbone(self, x, timesteps, context, *, fps=None, padding_mask=None,
                      target_input_ids=None, target_attention_mask=None, source_attention_mask=None,
                      **kwargs):
        if kwargs:
            raise ValueError('Token-lift U-Net probe accepts only native full-canvas text/image arguments')
        from core.models.anima import anima_attention as attention
        from core.models.anima.vae_alignment import map_image
        from core.rewiring.runtime import run_rewired_stream
        model = self.backbone
        text = model._preprocess_text_embeds(context, target_input_ids, target_attention_mask, source_attention_mask)
        mapped = map_image(model, x, sigma=timesteps)
        hidden, rotary, _ = model.prepare_embedded_sequence(mapped, fps=fps, padding_mask=padding_mask)
        b, frames, height, width, channels = hidden.shape
        if frames != 1:
            raise ValueError('Token-lift U-Net requires image frames')
        clock = timesteps[:, None] if timesteps.ndim == 1 else timesteps
        embedding, adaln = model.t_embedder(clock)
        embedding = model.t_embedding_norm(embedding)
        params = attention.AttentionParams.create_attention_params(model.attn_mode, model.split_attn,
            attention.AttentionMode.TRAINING if model.training else attention.AttentionMode.INFERENCE)
        model._stamp_style_context()
        use_fp32 = hidden.dtype == torch.float16

        def execute(index, value, current):
            rope, h, w = current
            output = model.blocks[index](value.reshape(b, 1, h, w, channels), embedding, text, params,
                use_fp32, rope_emb_L_1_1_D=rope, adaln_lora_B_T_3D=adaln, extra_per_block_pos_emb=None)
            return output.reshape(b, h*w, channels)

        def coarse_context(current, value, h, w, prefix):
            parent, ph, pw = current
            if self.position_policy == 'parent_average':
                rope = pool_rotary(parent, ph, pw, h, w)
            else:
                rope = model.pos_embedder(value.reshape(b, 1, h, w, channels), fps=fps)
                if self.position_policy == 'doubled':
                    rope = 2*rope
            return rope, h, w

        value = run_rewired_stream(hidden.reshape(b, height*width, channels), self.topology,
            'main', height, width, 0, (rotary, height, width), execute, coarse_context,
            extensions=RestorePolicy(self.up_policy))
        hidden = value.reshape(b, 1, height, width, channels)
        output = model.final_layer(hidden, embedding, adaln_lora_B_T_3D=adaln, use_fp32=use_fp32)
        prediction = map_image(model, model.unpatchify(output), output=True, x_t=x, sigma=clock)
        if getattr(model, 'latent_detail_refiner', None) is not None:
            from core.models.anima.local_refiner import refine
            prediction = refine(model, x, prediction, hidden, clock)
        return prediction
