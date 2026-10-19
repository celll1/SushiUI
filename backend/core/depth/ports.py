"""Explicit native block contracts; unsupported models never use shape inference."""
from dataclasses import dataclass
from importlib import import_module

import torch


@dataclass(frozen=True)
class DepthPort:
    architecture: str
    blocks: str
    count: str
    state_argument: str
    zero_outputs: tuple[str, ...]

    def linear_projection(self, block):
        if self.architecture not in ('anima', 'qwen_image_21', 'krea2', 'moss_image'):
            raise ValueError(f'Analytical folding is unsupported for {self.architecture}: terminal output has nonlinear normalization')
        return self.zero_outputs[-1], block.get_submodule(self.zero_outputs[-1])

    def terminal_gate(self, block, arguments):
        if self.architecture == 'moss_image':
            return arguments['modulation'].unbind(1)[5][:, None]
        if self.architecture == 'anima':
            modulation = block.adaln_modulation_mlp(arguments['emb_B_T_D'])
            if block.use_adaln_lora:
                modulation = modulation + arguments['adaln_lora_B_T_3D']
            return modulation.chunk(3, dim=-1)[2][:, :, None, None, :]
        if self.architecture == 'qwen_image_21':
            from core.models.qwen_image_21.vendor.transformer import _select_modulation_rows
            modulation = arguments['modulation'].chunk(2, dim=-1)[1]
            gate = modulation.chunk(2, dim=-1)[1]
            return _select_modulation_rows(gate, arguments.get('target_token_mask')).tanh()
        if self.architecture == 'krea2':
            return (arguments['temb'].unflatten(-1, (6, -1)) + block.scale_shift_table).unbind(-2)[5]
        self.linear_projection(block)

    def topology_port(self):
        return import_module('core.models.zimage_residual_unet' if self.architecture == 'zimage'
                             else f'core.models.{self.architecture}.residual_unet')

    def config(self, model):
        owner = self.topology_port()
        if self.architecture in ('anima', 'zimage', 'ming_image_01'):
            return owner.native_config(model)
        return owner.native_config(dict(model.config))

    def update_count(self, model, count):
        if hasattr(model, self.count):
            setattr(model, self.count, count)
        if hasattr(model, 'register_to_config'):
            model.register_to_config(**{self.count: count})

    def identity(self, block):
        with torch.no_grad():
            for path in self.zero_outputs:
                output = block.get_submodule(path)
                if not isinstance(output, torch.nn.Linear):
                    raise ValueError(f'Identity projection is not native Linear: {path}')
                output.weight.zero_()
                if output.bias is not None:
                    output.bias.zero_()

    def validate(self, model):
        from torch import nn
        blocks = getattr(model, self.blocks, None)
        if not isinstance(blocks, nn.ModuleList) or not blocks:
            raise ValueError('Depth conversion requires the declared native block list')
        if self.config(model)[self.count] != len(blocks):
            raise ValueError('Native depth config and block count disagree')
        if self.architecture == 'anima' and model.extra_per_block_abs_pos_emb:
            raise ValueError('Depth conversion does not support per-block absolute position injection')
        for name in ('_block_offloader', '_orig_mod', '_fbcache', '_style_ctx', '_tread_config',
                     '_blockskip_config', '_block_skip_config', '_repa_tap_depth', '_hybrid_teacher_owner'):
            if getattr(model, name, None) is not None:
                raise ValueError(f'Depth conversion requires an inactive {name}')
        if any(p.grad is not None for p in model.parameters()):
            raise ValueError('Depth conversion requires an optimizer boundary without live gradients')
        if any(p.device.type == 'meta' or p.dtype not in (torch.float32, torch.float16, torch.bfloat16)
               for p in model.parameters()):
            raise ValueError('Depth conversion requires materialized floating native weights')
        if self.architecture=='moss_image':
            from core.models.moss_image.depth_conversion import validate_source
            validate_source(model)
        for block in blocks:
            for path in self.zero_outputs:
                if not isinstance(block.get_submodule(path), nn.Linear):
                    raise ValueError('Depth conversion cannot edit quantized or adapted projections')
        return blocks


PORTS = {p.architecture: p for p in (
    DepthPort('moss_image', 'layers', 'num_layers', 'x', ('proj.o', 'proj.ffn_down')),
    DepthPort('anima', 'blocks', 'num_blocks', 'x_B_T_H_W_D',
              ('self_attn.output_proj', 'cross_attn.output_proj', 'mlp.layer2')),
    DepthPort('qwen_image_21', 'transformer_blocks', 'num_layers', 'hidden_states',
              ('attn.to_out.0', 'img_mlp.out')),
    DepthPort('ming_image_01', 'layers', 'n_layers', 'x',
              ('attention.to_out.0', 'feed_forward.w2')),
    DepthPort('zimage', 'layers', 'n_layers', 'x',
              ('attention.to_out.0', 'feed_forward.w2')),
    DepthPort('krea2', 'transformer_blocks', 'num_layers', 'hidden_states',
              ('attn.to_out.0', 'ff.down')),
)}


def port_for(architecture):
    if architecture not in PORTS:
        raise ValueError(f'Native depth conversion is not supported for {architecture}')
    return PORTS[architecture]
