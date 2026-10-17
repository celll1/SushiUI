"""Phase-preserving outer features around a native convolutional U-Net middle."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from core.models.components.parent_grid import ParentGrid, phase_gain


class ParentUNetIO(nn.Module):
    def __init__(self, model, grid):
        super().__init__()
        self.grid = grid
        factor = grid.ratio[0]
        self.fine_input = nn.Conv2d(model.conv_in.in_channels, model.conv_in.out_channels*factor**2, 1)
        nn.init.zeros_(self.fine_input.weight)
        nn.init.zeros_(self.fine_input.bias)
        self.phase = nn.Parameter(torch.zeros(factor**2, model.conv_in.out_channels))


def _fold(value, factor):
    b, c, h, w = value.shape
    if h % factor or w % factor:
        raise ValueError('Convolutional parent features must align with their phases')
    return value.reshape(b, c, h//factor, factor, w//factor, factor).permute(0, 3, 5, 1, 2, 4).reshape(b*factor**2, c, h//factor, w//factor)


def _unfold(value, factor, batch):
    _, c, h, w = value.shape
    return value.reshape(batch, factor, factor, c, h, w).permute(0, 3, 4, 1, 5, 2).reshape(batch, c, h*factor, w*factor)


def install(model, declaration):
    grid = ParentGrid.read(declaration)
    if getattr(model, 'parent_token_io', None) is not None and model.parent_token_io.grid != grid:
        raise ValueError('Changing convolutional parent geometry requires a fresh model')
    previous = model.__dict__.pop('_parent_unet_restore', None)
    if previous is not None:
        for layer, own, forward in previous:
            if own:
                layer.forward = forward
            else:
                layer.__dict__.pop('forward', None)
    for hook in model.__dict__.pop('_parent_unet_hooks', []):
        hook.remove()
    module = getattr(model, 'parent_token_io', None)
    if module is None:
        reference = model.conv_in.weight
        with torch.random.fork_rng(devices=[]):
            module = ParentUNetIO(model, grid).to(device=reference.device, dtype=reference.dtype)
        model.add_module('parent_token_io', module)
    if module.grid != grid:
        raise ValueError('Changing convolutional parent geometry requires a fresh model')
    up, down = grid.ratio
    exact = down == 1
    factor = up if exact else 1
    middle = len(model.down_blocks) > 1
    restore, hooks = [], []
    for name, layer in list(model.named_modules()):
        if not isinstance(layer, nn.Conv2d) or name.startswith('parent_token_io.') or name == 'conv_in':
            continue
        fine = not middle or name.startswith('down_blocks.0.') or name.startswith(f'up_blocks.{len(model.up_blocks)-1}.') or name == 'conv_out'
        if not fine or factor == 1:
            continue
        own, original = 'forward' in layer.__dict__, layer.forward
        restore.append((layer, own, original))
        def forward(current, value, *args, _forward=original, **kwargs):
            return _unfold(_forward(_fold(value, factor), *args, **kwargs), factor, value.shape[0])
        layer.forward = MethodType(forward, layer)

    def stem(layer, args, output):
        h, w = grid.shape(*output.shape[-2:])
        expanded = F.interpolate(output, size=(h, w), mode='nearest' if exact else 'area')
        local = F.pixel_shuffle(module.fine_input(args[0]), up)
        if local.shape[-2:] != (h, w):
            local = F.interpolate(local, size=(h, w), mode='area')
        y, x = torch.arange(h, device=output.device) % up, torch.arange(w, device=output.device) % up
        positions = y[:, None]*up+x[None, :]
        local = local*phase_gain(positions,local.shape[1]).permute(2,0,1)[None].to(local)
        phase = module.phase[positions].permute(2, 0, 1)[None]
        return expanded+(local+phase).to(expanded)

    def down_boundary(layer, args, output):
        hidden, samples = output
        if exact and factor > 1:
            hidden = F.avg_pool2d(hidden, factor)
            samples = (*samples[:-1], F.avg_pool2d(samples[-1], factor))
        return hidden, samples

    def up_boundary(layer, args, kwargs):
        if not exact or factor == 1:
            return
        values = dict(zip(('hidden_states', 'res_hidden_states_tuple', 'temb'), args))
        values.update(kwargs)
        hidden = values['hidden_states']
        target = values['res_hidden_states_tuple'][-1].shape[-2:]
        if hidden.shape[-2:] != target:
            hidden = F.interpolate(hidden, size=target, mode='nearest')
        if args:
            return (hidden, *args[1:]), kwargs
        return args, dict(kwargs, hidden_states=hidden)

    def coarse_size(layer, args, kwargs):
        size = kwargs.get('upsample_size')
        if size is not None and exact and factor > 1:
            return args, dict(kwargs, upsample_size=tuple(value//factor for value in size))

    def readout(layer, args, output):
        if exact:
            return F.avg_pool2d(output, factor) if factor > 1 else output
        return F.interpolate(output, size=(output.shape[-2]*down//up, output.shape[-1]*down//up), mode='nearest')

    hooks.append(model.conv_in.register_forward_hook(stem))
    hooks.append(model.conv_out.register_forward_hook(readout))
    if middle:
        hooks.append(model.down_blocks[0].register_forward_hook(down_boundary))
        hooks.append(model.up_blocks[-1].register_forward_pre_hook(up_boundary, with_kwargs=True))
        if len(model.up_blocks) > 1:
            hooks.append(model.up_blocks[-2].register_forward_pre_hook(coarse_size, with_kwargs=True))
    model._parent_unet_restore, model._parent_unet_hooks = restore, hooks
