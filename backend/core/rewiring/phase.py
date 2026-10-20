"""Lossless region state with a pretrained mean and trainable position detail."""
import torch
from torch import nn

from core.block_ops.modules import pack, unpack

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


def execute(entry, index, context, execute_block, extensions, module, accepts_grid):
    h, w = entry['grid']
    low_h, low_w = h//2, w//2
    current = entry['phase_mean']
    if extensions is not None:
        current = extensions.before(index, current, 0, low_h, low_w)
    detail = entry['phase_detail']
    incoming = (broadcast(current, h, w).float() + module.inputs[str(index)].float().tanh()*detail_image(detail,h,w)).to(current.dtype)
    output = execute_block(index, incoming, context, **(dict(grid=(h,w,0)) if accepts_grid else {}))
    if output.shape != incoming.shape:
        raise ValueError('Phase-lift block changed the fine image grid')
    delta = output.float()-incoming.float()
    entry['phase_detail'] = detail + detail_coefficients(delta,h,w)
    current = mean(output, h, w)
    if extensions is not None:
        current = extensions.after(index, current, 0, low_h, low_w)
    entry['phase_mean'] = current
    return (broadcast(current,h,w).float()+detail_image(entry['phase_detail'],h,w)).to(output.dtype)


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
    from core.block_ops.ports import PORTS
    body, attention = PORTS[spec['architecture']]
    native = getattr(getattr(model, body)[0], attention)
    width = native.output_proj.in_features if spec['architecture']=='anima' else native.to_out[0].in_features
    expected = {str(i) for r in spec['regions'] if r['id'] in regions for i in range(r['start_block'], r['end_block'])}
    existing = getattr(model, NAME, None)
    if existing is not None:
        if set(existing.inputs) != expected:
            raise ValueError('Changing phase-lift blocks requires an explicit conversion')
        return
    reference = next(model.parameters())
    model.add_module(NAME, PhaseLift(spec, width).to(device=reference.device, dtype=reference.dtype))


def validate_loaded(model, missing, unexpected):
    if any(NAME+'.' in key for key in (*missing, *unexpected)):
        raise ValueError('Phase-lift structural weights are missing or unexpected')
    module = getattr(model, NAME, None)
    if module is not None and any(not p.is_meta and not torch.isfinite(p).all() for p in module.parameters()):
        raise ValueError('Phase-lift input gains must be finite')
