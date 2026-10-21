"""Native-codec parent lattices shared by transformer execution ports."""
from contextvars import ContextVar
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

from core.models.components.parent_grid import ParentGrid, ParentTokenLift, phase_gain


NAME = 'parent_token_io'
_calls = ContextVar('native_parent_grid_calls', default=())


class ParentAxis(int):
    def __new__(cls, size, parent_size, copies=1):
        value = super().__new__(cls, size)
        value.parent_size, value.copies = parent_size, copies
        return value


def configure_swap(model, config, architecture, declaration, native_config, *, install=True):
    """Install the hidden contract after native latent IO has been resized."""
    spec = swap_topology(config, architecture, declaration, native_config)
    if spec is None:
        return
    from importlib import import_module
    port = import_module('core.models.zimage_residual_unet' if architecture == 'zimage'
                         else f'core.models.{architecture}.residual_unet')
    if install:
        port.restore_topology(model, spec)
        config['dit_rewiring_spec'] = spec
    return spec


def swap_topology(config, architecture, declaration, native_config):
    """Resolve parent IO without changing the loaded model."""
    if declaration.get('hidden_grid') is None:
        return
    from importlib import import_module
    from .spec import build_spec
    grid = ParentGrid.read(declaration['hidden_grid'])
    port = import_module('core.models.zimage_residual_unet' if architecture == 'zimage'
                         else f'core.models.{architecture}.residual_unet')
    resolved = native_config()
    counts = {
        'anima': ('num_blocks',), 'zimage': ('n_layers',), 'ming_image_01': ('n_layers',),'moss_image':('num_layers',),
        'qwen_image_21': ('num_layers',), 'krea2': ('num_layers',), 'lens': ('num_layers',),
        'ideogram4': ('num_layers',), 'minit2i': ('depth_double',), 'ltx2': ('num_layers',),
        'minimax_h3': ('num_layers',), 'acestep': ('num_hidden_layers',),
    }
    if architecture == 'flux2':
        streams = [dict(name='double', block_count=resolved['num_layers']),
                   dict(name='single', block_count=resolved['num_single_layers'])]
    elif architecture == 'sensenova':
        streams = [dict(name='main', block_count=resolved['llm_config']['num_hidden_layers'])]
    else:
        streams = [dict(name='main', block_count=resolved[counts[architecture][0]])]
    requested = config.get('dit_rewiring_spec')
    if requested is not None and requested.get('method') not in ('residual_delta_unet', 'hybrid_unet_ssdit'):
        raise ValueError('Native parent initialization requires residual or hybrid U-Net transport')
    preset = port.default_topology(resolved) if config.get('dit_rewiring_mode') == 'configure' else None
    regions = (requested or preset or {}).get('regions', [])
    if requested is None and regions and grid.ratio[0] > grid.ratio[1]:
        regions = [dict(region, down='avg_pool', up='nearest') for region in regions if region['parent'] is None]
    if architecture == 'anima':
        from core.models.anima.token_lift import supported_alignment
        if supported_alignment(resolved, declaration) and grid.ratio==(2,1):
            regions = [dict(region, up='nearest', position_policy='parent_average') for region in regions]
            spec = build_spec(architecture, streams, regions, resolved, token_lift='anima_parent_2x2_v1')
        else:
            spec = build_spec(architecture, streams, regions, resolved, parent_grid=grid.declaration())
    else:
        spec = build_spec(architecture, streams, regions, resolved, parent_grid=grid.declaration())
    if requested is not None and requested.get('method') == 'hybrid_unet_ssdit':
        from .hybrid_spec import build_hybrid_spec
        spec = build_hybrid_spec(spec, stream_widths=requested['stream_widths'],
            boundaries=requested['boundaries'], refiners=requested['refiners'], skips=requested['skips'])
    if (requested is not None and requested.get('preserve_output') is not None
            and not (spec.get('token_lift') or spec.get('parent_grid'))):
        from .spec import validate_spec
        spec=validate_spec(dict(spec,preserve_output=requested['preserve_output']))
    source = requested if requested is not None else preset
    if source is not None and 'detail_skip' in source:
        from .spec import validate_spec
        spec = validate_spec(dict(spec, detail_skip=source['detail_skip']))
    return spec


def _state(module):
    for owner, state in reversed(_calls.get()):
        if owner is module:
            return state
    raise ValueError('Parent token IO requires its native model forward context')


def _active(module):
    return any(owner is module for owner, _ in _calls.get())


def resize_tokens(value, height, width, new_height, new_width, *, groups=1):
    b, _, d = value.shape
    value = value.reshape(b, groups, height, width, d).permute(0, 1, 4, 2, 3).flatten(0, 1)
    if new_height >= height and new_width >= width and new_height % height == new_width % width == 0:
        value = value.repeat_interleave(new_height//height, 2).repeat_interleave(new_width//width, 3)
    elif height % new_height == width % new_width == 0:
        value = F.avg_pool2d(value, (height//new_height, width//new_width))
    else:
        value = F.interpolate(value, size=(new_height, new_width), mode='bilinear', align_corners=False)
    return value.reshape(b, groups, d, new_height, new_width).permute(0, 1, 3, 4, 2).flatten(1, 3)


def resize_prefix(value, count, *, token_count=None):
    old = value.shape[1]
    if old == count:
        return value
    if old == 0 or count == 0:
        if old != count:
            raise ValueError('Parent lattice cannot create or discard condition tokens')
        return value
    if count % old == 0:
        return value.repeat_interleave(count//old, 1)
    if old % count == 0:
        return value.reshape(value.shape[0], count, old//count, value.shape[-1]).mean(2)
    if type(token_count) is int and token_count>0 and old%token_count==count%token_count==0:
        before,after=old//token_count,count//token_count
        source=torch.arange(before,device=value.device,dtype=torch.float32)
        edge=torch.arange(after+1,device=value.device,dtype=torch.float32)*before/after
        weights=(torch.minimum(source[None]+1,edge[1:,None])-torch.maximum(source[None],edge[:-1,None])).clamp_min(0)/(before/after)
        # Copy resampling stays within each original condition token.
        result=torch.einsum('oi,bnid->bnod',weights,value.reshape(value.shape[0],token_count,before,-1).float())
        return result.reshape(value.shape[0],count,-1).to(value.dtype)
    raise ValueError('Condition copies must align with the parent lattice')


def transport_context(value, height, width, prefix, new_height, new_width, new_prefix, *, groups=1, image_first=False, sequence_axis=None):
    if sequence_axis is not None and (type(sequence_axis) is not int or sequence_axis<0):
        raise ValueError('Parent context sequence axis must be a nonnegative integer')
    image_count = groups*height*width
    def indices(device, kind):
        if kind == 'prefix':
            return torch.arange(new_prefix, device=device)*prefix//max(new_prefix, 1)
        y = torch.arange(new_height, device=device)*height//new_height
        x = torch.arange(new_width, device=device)*width//new_width
        image = (torch.arange(groups, device=device)[:, None, None]*height*width+y[None, :, None]*width+x[None, None, :]).flatten()
        if kind == 'image':
            return image
        condition = torch.arange(new_prefix, device=device)*prefix//max(new_prefix, 1)
        return torch.cat((image, condition+image_count)) if image_first else torch.cat((condition, image+prefix))

    def visit(item):
        if torch.is_tensor(item):
            shape = item.shape
            # Explicit token axes disambiguate square rotary matrices from score masks.
            score_mask = item.ndim >= 3 and shape[-2:] == (prefix+image_count, prefix+image_count)
            sizes = [(prefix+image_count, 'joint'), (image_count, 'image')]
            if prefix:
                sizes.append((prefix, 'prefix'))
            selected = []
            for count, kind in sizes:
                if count == 0:
                    continue
                axes = [axis for axis, size in enumerate(shape) if size == count]
                if sequence_axis is not None:
                    axes = [sequence_axis] if sequence_axis<len(shape) and shape[sequence_axis]==count else []
                elif score_mask:
                    axes = [axis for axis in axes if axis >= item.ndim-2]
                elif item.ndim == 2 and item.dtype == torch.bool:
                    axes = [1] if shape[1] == count else []
                elif item.ndim == 3 and shape[1] == count:
                    axes = [1]
                elif axes:
                    axes = axes[:1]
                if axes:
                    selected = [(axis, kind) for axis in axes]
                    break
            for axis, kind in selected:
                item = item.index_select(axis, indices(item.device, kind))
            return item
        if isinstance(item, tuple):
            if len(item) == 2 and all(type(part) is int for part in item) and item == (height, width):
                copies = max(1, new_prefix//prefix) if prefix else 1
                return ParentAxis(new_height, height, copies), ParentAxis(new_width, width, copies)
            if len(item) == 3 and all(type(part) is int for part in item[1:]) and item[1:] == (height, width):
                return visit(item[0]), new_height, new_width
            return tuple(visit(part) for part in item)
        if isinstance(item, list):
            return [visit(part) for part in item]
        if isinstance(item, dict):
            return {key: new_height if key == 'height' and part == height else
                         new_width if key == 'width' and part == width else
                         part if key in ('temb', 'scale_shift', 'gate') and torch.is_tensor(part) and part.shape[1] == 1 else visit(part)
                    for key, part in item.items()}
        return item
    return visit(value)


class ParentTokenIO(nn.Module):
    def __init__(self, incoming, outgoing, layout, grid):
        super().__init__()
        self.layout, self.grid = layout, grid
        self.patch = isqrt(layout.pack_elems)
        if self.patch**2 != layout.pack_elems or layout.in_repeat != 1:
            raise ValueError('This parent token port requires spatial patch packing')
        input_width = (incoming.in_channels if isinstance(incoming, nn.Conv2d) else
                       incoming.in_features//layout.pack_elems)-layout.extra_in_channels
        factor = grid.ratio[0]
        self.features = ParentTokenLift(input_width, outgoing.in_features, factor=factor, patch=self.patch)
        self.features.register_parameter('position_mix', None)

    def local_features(self, packets, height, width, new_height, new_width, *, groups=1, batch=1):
        count = groups*height*width
        packet = next((value for value in packets if value.ndim == 3 and value.shape[0] == batch and value.shape[1] >= count), None)
        if packet is None:
            rows = [value for value in packets if value.ndim == 2 and value.shape[0] >= count]
            if len(rows) >= batch:
                packet = torch.stack([value[:count] for value in rows[:batch]])
            elif rows and rows[0].shape[0] % batch == 0:
                packet = rows[0].reshape(batch, -1, rows[0].shape[-1])
        if packet is None:
            raise ValueError(f'Parent feature input must match the native image patch grid: {[tuple(value.shape) for value in packets]}')
        packet = packet[:, :count] if self.image_first else packet[:, -count:]
        b, _, payload = packet.shape
        p = self.patch
        if self.layout.in_channel_order == 'outer':
            image = packet.reshape(b, groups, height, width, -1, p, p).permute(0, 1, 2, 5, 3, 6, 4)
        else:
            image = packet.reshape(b, groups, height, width, p, p, -1).permute(0, 1, 2, 4, 3, 5, 6)
        image = image.reshape(b, groups, height*p, width*p, -1)[..., :self.features.fine_input.in_features]
        local = self.features.fine_input(image)
        correction=_state(self).get('local_correction') if _active(self) else None
        if correction is not None:
            if correction.shape!=local.shape:raise ValueError('Parent local correction differs from the native pixel grid')
            local=local+correction.to(local)
        local=local.reshape(b, groups*height*p*width*p, -1)
        local = resize_tokens(local, height*p, width*p, new_height, new_width, groups=groups)
        factor = self.features.factor
        y = torch.arange(new_height, device=packet.device) % factor
        x = torch.arange(new_width, device=packet.device) % factor
        indices = (y[:, None]*factor+x[None, :]).flatten().repeat(groups)
        local = local*phase_gain(indices, local.shape[-1])[None].to(local)
        return local+self.features.phase[indices][None].to(local)

    def readout(self, value, head):
        height, width, fine_height, fine_width, groups = head['shape']
        b, _, payload = value.shape
        p = self.patch
        if payload % (p*p):
            raise ValueError('Parent readout must retain all native codec patch rows')
        channels = payload//(p*p)
        if self.layout.out_channel_order == 'outer':
            value = value.reshape(b, value.shape[1], channels, p*p).transpose(2, 3).flatten(2)
        if fine_height % height == fine_width % width == 0 and fine_height//height == fine_width//width:
            factor = fine_height//height
            image = self.features.output(value.reshape(b, groups, fine_height, fine_width, payload), channels, factor=factor)
            inner = image.reshape(b, channels, groups, height, p, width, p).permute(0, 2, 3, 5, 4, 6, 1)
            value = inner.reshape(b, groups*height*width, p*p, channels)
        else:
            value = resize_tokens(value, fine_height, fine_width, height, width, groups=groups)
            value = value.reshape(b, groups*height*width, p*p, channels)
        if self.layout.out_channel_order == 'outer':
            value = value.transpose(2, 3)
        return value.flatten(2)


class ParentHiddenIO(nn.Module):
    """Hidden-only port for codecs whose native projections live outside the block owner."""
    def __init__(self, width, grid):
        super().__init__()
        self.grid = grid
        self.fine_input = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.fine_input.weight)
        self.phase = nn.Parameter(torch.zeros(grid.ratio[0]**grid.dimensions, width))

    def local_features(self, hidden, height, width, h, w, *, groups):
        local = resize_tokens(self.fine_input(hidden), height, width, h, w, groups=groups)
        factor = self.grid.ratio[0]
        y = torch.arange(h, device=hidden.device) % factor
        x = torch.arange(w, device=hidden.device) % factor if self.grid.dimensions == 2 else torch.zeros(w, device=hidden.device, dtype=torch.long)
        phase = y[:, None]*factor+x[None, :] if self.grid.dimensions == 2 else y[:, None]+x[None, :]
        indices = phase.flatten().repeat(groups)
        return local*phase_gain(indices,local.shape[-1])[None].to(local)+self.phase[indices][None].to(local)


def install(model, spec, architecture):
    from core.models.component_registry import _WIRING_BY_ARCH
    from core.models.components.latent_io import _resolve
    from .spec import validate_spec
    if spec is not None:
        spec = validate_spec(spec)
    declaration = None if spec is None else spec.get('parent_grid')
    old_handles = model.__dict__.get('_parent_grid_hooks', [])
    if declaration is None:
        for handle in old_handles:
            handle.remove()
        model.__dict__.pop('_parent_grid_hooks', None)
        if hasattr(model, NAME):
            delattr(model, NAME)
        return
    grid = ParentGrid.read(declaration)
    pair = getattr(model, 'vae_latent_bridge', getattr(model, '_video_latent_alignment', None))
    saved = getattr(pair, 'declaration', {}).get('hidden_grid')
    if saved is not None and ParentGrid.read(saved) != grid:
        raise ValueError('Parent topology disagrees with the native codec alignment grid')
    layout = _WIRING_BY_ARCH[architecture].latent_io
    if architecture in ('sensenova', 'ltx2', 'minimax_h3', 'acestep'):
        if not hasattr(model, NAME):
            reference = next(model.parameters())
            if architecture == 'sensenova':
                width = model.config.hidden_size
            elif architecture in ('acestep', 'minimax_h3'):
                width = model.config.hidden_size
            else:
                width = model.config.num_attention_heads*model.config.attention_head_dim
            with torch.random.fork_rng(devices=[]):
                module = ParentHiddenIO(width, grid).to(device=reference.device, dtype=reference.dtype)
            model.add_module(NAME, module)
        elif getattr(model, NAME).grid != grid:
            raise ValueError('Changing parent IO requires a fresh model')
        return
    if architecture == 'minit2i':
        layout = layout.replace(in_module=layout.in_module.removeprefix('model.net.'),
            out_module=layout.out_module.removeprefix('model.net.'), pack_elems=model.cfg.patch_size**2,
            in_channel_order='outer')
    incoming, outgoing = _resolve(model, layout.in_module)[2], _resolve(model, layout.out_module)[2]
    from core.models.components.split_linear import SplitLinear
    if not isinstance(incoming, (nn.Linear, nn.Conv2d, SplitLinear)) or not isinstance(outgoing, (nn.Linear, SplitLinear)):
        raise ValueError(f'{architecture} requires its convolutional parent-IO port')
    if not hasattr(model, NAME):
        reference = outgoing.weight
        with torch.random.fork_rng(devices=[]):
            module = ParentTokenIO(incoming, outgoing, layout, grid).to(device=reference.device, dtype=reference.dtype)
        model.add_module(NAME, module)
    module = getattr(model, NAME)
    module.image_first = architecture in ('zimage', 'ming_image_01','moss_image')
    if module.grid != grid:
        raise ValueError('Changing parent IO requires a fresh model')

    def begin(owner, args, kwargs):
        _calls.set(_calls.get()+((module, dict(packets=[], head=None)),))

    def finish(owner, args, kwargs, output):
        calls = _calls.get()
        if calls and calls[-1][0] is module:
            _calls.set(calls[:-1])

    def capture(layer, args):
        if not _active(module):
            return
        value = args[0]
        if isinstance(layer, nn.Conv2d):
            value = F.unfold(value, layer.kernel_size, dilation=layer.dilation,
                             padding=layer.padding, stride=layer.stride).transpose(1, 2)
        elif value.ndim > 3:
            value = value.reshape(value.shape[0], -1, value.shape[-1])
        state=_state(module)
        if architecture=='moss_image':
            state['packets']=[value]  # MOSS embeds each batch item separately inside one model call.
        else:state['packets'].append(value)

    def prepare_head(layer, args):
        if not _active(module):
            return
        head = _state(module)['head']
        if head is None:
            return
        value = args[0]
        head['original_shape'] = tuple(value.shape)
        if value.ndim != 3:
            value = value.reshape(value.shape[0], -1, value.shape[-1])
        h, w, fh, fw, groups = head['shape']
        count = groups*h*w
        extras = value.shape[1]-count
        if extras < 0:
            raise ValueError('Native prediction head lost image tokens')
        head['extras'] = extras
        if module.image_first:
            image, extra = value[:, :count], value[:, count:]
        else:
            extra, image = value[:, :extras], value[:, extras:]
        fine = head['fine']
        coarse = resize_tokens(fine, fh, fw, h, w, groups=groups)
        expanded = resize_tokens(image, h, w, fh, fw, groups=groups)
        expanded = expanded+(fine-resize_tokens(coarse, h, w, fh, fw, groups=groups)).to(expanded)
        expanded = torch.cat((expanded, extra), 1) if module.image_first else torch.cat((extra, expanded), 1)
        head['linear_features'] = expanded
        return (expanded, *args[1:])

    def finish_head(layer, args, output):
        if not _active(module):
            return output
        state = _state(module)
        if state['head'] is None:
            return output
        head = state['head']
        output = _finish_head(module, output, head)
        state['readout'] = head
        state['head'] = None
        return output

    for handle in old_handles:
        handle.remove()
    model._parent_grid_hooks = [model.register_forward_pre_hook(begin, with_kwargs=True),
        model.register_forward_hook(finish, with_kwargs=True, always_call=True),
        incoming.register_forward_pre_hook(capture), outgoing.register_forward_pre_hook(prepare_head),
        outgoing.register_forward_hook(finish_head)]


def _finish_head(module, output, head):
    extras = head['extras']
    if module.image_first:
        image, extra = output[:, :output.shape[1]-extras], output[:, output.shape[1]-extras:]
    else:
        extra, image = output[:, :extras], output[:, extras:]
    image = module.readout(image, head)
    output = torch.cat((image, extra), 1) if module.image_first else torch.cat((extra, image), 1)
    return output.reshape(*head['original_shape'][:-1], output.shape[-1])


def project_spatial_head(owner, hidden, weight, unpack):
    """Apply every spatial head to the same fine features and phase readout."""
    module = getattr(owner, NAME, None)
    if not isinstance(module, ParentTokenIO):
        return unpack(F.linear(hidden.to(weight), weight))
    head = _state(module).get('readout')
    if head is None:
        raise ValueError('Spatial target readout requires the completed native parent head')
    output = F.linear(head['linear_features'].to(weight), weight)
    return unpack(_finish_head(module, output, head))


def begin_stream(model, hidden, height, width, prefix, *, groups=1):
    module = getattr(model, NAME)
    state = dict(packets=[], head=None) if isinstance(module, ParentHiddenIO) else _state(module)
    h, w = module.grid.shape(height, width)
    if state['head'] is not None and state['head']['shape'] == (height, width, h, w, groups):
        fine = state['head']['fine']
    else:
        fine = resize_tokens(hidden[:, prefix:], height, width, h, w, groups=groups)
        local = (module.local_features(hidden[:, prefix:], height, width, h, w, groups=groups)
            if isinstance(module, ParentHiddenIO) else
            module.local_features(state['packets'], height, width, h, w, groups=groups, batch=hidden.shape[0]))
        fine = fine+local.to(fine)
    state['head'] = None
    copies = h*w//(height*width) if h % height == w % width == 0 else 1
    text = resize_prefix(hidden[:, :prefix], prefix*copies)
    return module, state, torch.cat((text, fine), 1), h, w, prefix*copies


def finish_stream(module, state, value, height, width, prefix, fine_height, fine_width, fine_prefix, *, groups=1):
    fine = value[:, fine_prefix:]
    state['head'] = dict(fine=fine, shape=(height, width, fine_height, fine_width, groups))
    return torch.cat((resize_prefix(value[:, :fine_prefix], prefix),
                      resize_tokens(fine, fine_height, fine_width, height, width, groups=groups)), 1)
