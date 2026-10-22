"""Lossless region state with a pretrained mean and trainable position detail."""
import torch
from torch import nn

from torch.nn import functional as F

def pack(value, height, width, factor, origin=(0, 0)):
    """Keep phases and a validity mask; anchor phase zero to the full canvas."""
    if value.ndim < 3 or value.shape[1] != height*width or min(height, width) < 1:
        raise ValueError('Block operator requires a rectangular image token grid')
    top, left = (int(v) % factor for v in origin)
    bottom, right = (-(height+top)) % factor, (-(width+left)) % factor
    tail = value.shape[2:]
    grid = value.reshape(value.shape[0], height, width, -1).movedim(-1, 1)
    if top or left or bottom or right:
        grid = F.pad(grid, (left, right, top, bottom))
    grid = grid.movedim(1, -1)
    ph, pw = grid.shape[1]//factor, grid.shape[2]//factor
    grouped = grid.reshape(value.shape[0], ph, factor, pw, factor, *tail)
    grouped = grouped.permute(0, 1, 3, 2, 4, *range(5, grouped.ndim)).reshape(value.shape[0], ph*pw, factor*factor, *tail)
    valid = torch.ones(1, 1, height, width, device=value.device, dtype=torch.bool)
    valid = F.pad(valid, (left, right, top, bottom)).reshape(1, ph, factor, pw, factor)
    valid = valid.permute(0, 1, 3, 2, 4).reshape(ph*pw, factor*factor)
    return grouped, valid, (height, width, ph, pw, top, left, factor)


def unpack(value, layout):
    height, width, ph, pw, top, left, factor = layout
    tail = value.shape[3:]
    grid = value.reshape(value.shape[0], ph, pw, factor, factor, *tail)
    grid = grid.permute(0, 1, 3, 2, 4, *range(5, grid.ndim))
    grid = grid.reshape(value.shape[0], ph*factor, pw*factor, *tail)
    return grid[:, top:top+height, left:left+width].reshape(value.shape[0], height*width, *tail)




NAME = 'rewiring_phase_lift'


def mean(value, height, width):
    grouped, _, _ = pack(value, height, width, 2)
    return grouped.float().mean(2).to(value.dtype)


def broadcast(value, height, width):
    layout = (height, width, height//2, width//2, 0, 0, 2)
    return unpack(value[:, :, None].expand(-1, -1, 4, -1), layout)


def detail_coefficients(value, height, width):
    grouped, _, _ = pack(value.float(),height,width,2)
    a,b,c,d = grouped.unbind(2)
    return torch.stack((a-b+c-d,a+b-c-d,a-b-c+d),2)*.25


def detail_image(value, height, width):
    x,y,z = value.unbind(2)
    grouped = torch.stack((x+y+z,-x+y-z,x-y-z,-x-y+z),2)
    return unpack(grouped,(height,width,height//2,width//2,0,0,2))


def execute(entry, index, context, execute_block, extensions, module):
    h, w = entry['grid']
    low_h, low_w = h//2, w//2
    prefix=entry.get('phase_prefix',0)
    text=entry.get('phase_text')
    current = entry['phase_mean']
    if extensions is not None:
        combined=extensions.before(index,torch.cat((text,current),1) if prefix else current,prefix,low_h,low_w)
        text,current=(combined[:,:prefix],combined[:,prefix:]) if prefix else (text,combined)
    detail = entry['phase_detail']
    incoming = (broadcast(current, h, w).float() + module.inputs[str(index)].float().tanh()*detail_image(detail,h,w)).to(current.dtype)
    if prefix:incoming=torch.cat((text,incoming),1)
    output = execute_block(index,incoming,context)
    text=output[:,:prefix] if prefix else text
    if output.shape != incoming.shape:
        raise ValueError('Phase-lift block changed the fine image grid')
    delta = output[:,prefix:].float()-incoming[:,prefix:].float()
    entry['phase_detail'] = detail + detail_coefficients(delta,h,w)
    current = mean(output[:,prefix:], h, w)
    if extensions is not None:
        combined=extensions.after(index,torch.cat((text,current),1) if prefix else current,prefix,low_h,low_w)
        text,current=(combined[:,:prefix],combined[:,prefix:]) if prefix else (text,combined)
    entry['phase_mean'] = current
    entry['phase_text'] = text
    image=(broadcast(current,h,w).float()+detail_image(entry['phase_detail'],h,w)).to(output.dtype)
    return torch.cat((text,image),1) if prefix else image


class PhaseLift(nn.Module):
    def __init__(self, spec, width):
        super().__init__()
        self.inputs = nn.ParameterDict({str(index): nn.Parameter(torch.zeros(width))
            for region in spec['regions'] if region['id'] in spec.get('phase_regions', ())
            for index in range(region['start_block'], region['end_block'])})


def install(model, spec):
    model = getattr(model, 'decoder', getattr(model, 'transformer', model))
    regions = [] if spec is None else spec.get('phase_regions', [])
    if not regions:
        if hasattr(model, NAME):
            delattr(model, NAME)
        return
    width = model.config.dim if spec['architecture']=='moss_image' else model.blocks[0].self_attn.output_proj.in_features
    expected = {str(i) for r in spec['regions'] if r['id'] in regions for i in range(r['start_block'], r['end_block'])}
    existing = getattr(model, NAME, None)
    if existing is not None:
        if set(existing.inputs) != expected:
            raise ValueError('Changing phase-lift blocks requires an explicit conversion')
        return
    reference = next(model.parameters())
    model.add_module(NAME, PhaseLift(spec, width).to(device=reference.device, dtype=reference.dtype))


def validate_loaded(model, missing=(), unexpected=()):
    if any(NAME+'.' in key for key in (*missing, *unexpected)):
        raise ValueError('Phase-lift structural weights are missing or unexpected')
    module = getattr(model, NAME, None)
    if module is not None and any(not p.is_meta and not torch.isfinite(p).all() for p in module.parameters()):
        raise ValueError('Phase-lift input gains must be finite')
