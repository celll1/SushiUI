"""Narrow fine ResNets and bidirectional coupling to inherited coarse DiT blocks."""
import torch
from torch import nn
from torch.nn import functional as F

from .multiscale_spec import coarse_scale

NAME = 'rewiring_multiscale'


class FineResNet(nn.Module):
    def __init__(self, coarse, fine):
        super().__init__()
        self._identity_coarse_scale = coarse_scale({})
        self.coarse_scale = self._identity_coarse_scale
        self.norm1 = nn.LayerNorm(fine)
        self.conv1 = nn.Conv2d(fine, fine, 3, padding=1)
        self.condition = nn.Linear(coarse, fine)
        self.coarse = nn.Conv2d(coarse, fine, 1, bias=False)
        self.norm2 = nn.LayerNorm(fine)
        self.conv2 = nn.Conv2d(fine, fine, 3, padding=1)
        self.feedback = nn.Conv2d(fine, coarse, 1, bias=False)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        nn.init.zeros_(self.feedback.weight)

    @staticmethod
    def normalize(norm, value):
        return norm(value.movedim(1, -1)).movedim(-1, 1)

    def down(self, fine):
        return self.feedback(F.avg_pool2d(fine, 2))

    def forward(self, fine, coarse, condition):
        value = self.conv1(F.silu(self.normalize(self.norm1, fine)))
        semantic = F.interpolate(self.coarse(coarse.to(self.coarse.weight.dtype)), size=fine.shape[-2:], mode='nearest')
        time = self.condition(F.silu(condition.to(self.condition.weight.dtype)))[:, :, None, None]
        if self.coarse_scale != self._identity_coarse_scale:
            semantic = semantic * self.coarse_scale
        value = value + semantic.to(value) + time.to(value)
        update = self.conv2(F.silu(self.normalize(self.norm2, value)))
        return fine + update.to(fine)


class DetailStage(nn.Module):
    def __init__(self, region, width, fine):
        super().__init__()
        if not 1 <= fine <= width:
            raise ValueError('Multiscale fine width must not exceed its native stream width')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            self.initialize(region, width, fine)

    def initialize(self, region, width, fine):
        self.width, self.fine = width, fine
        self.encoder = nn.Conv2d(width, fine, 1, bias=False)
        self.decoder = nn.Conv2d(fine, width, 1, bias=False)
        self.steps = nn.ModuleDict({str(index): FineResNet(width, fine)
            for index in range(region['start_block'], region['end_block'])})
        with torch.no_grad():
            basis = torch.linalg.qr(torch.randn(width, fine), mode='reduced').Q
            self.encoder.weight.copy_(basis.T[:, :, None, None])
            self.decoder.weight.copy_(basis[:, :, None, None])

    def encode(self, saved, low, height, width):
        image = saved.transpose(1, 2).reshape(saved.shape[0], self.width, height, width)
        low = low.transpose(1, 2).reshape(saved.shape[0], self.width, height//2, width//2)
        detail = image - F.interpolate(low.to(image), size=(height, width), mode='nearest')
        return self.encoder(detail.to(self.encoder.weight.dtype))

    @staticmethod
    def call(function, *args, checkpoint=False):
        if checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint as recompute
            return recompute(function, *args, use_reentrant=False)
        return function(*args)

    def down(self, index, hidden, fine, *, checkpoint=False):
        update = self.call(self.steps[str(index)].down, fine, checkpoint=checkpoint)
        return hidden + update.flatten(2).transpose(1, 2).to(hidden)

    def step(self, index, fine, hidden, condition, *, checkpoint=False):
        if (condition is None or condition.ndim != 2
                or condition.shape != (hidden.shape[0], self.width)):
            raise ValueError('Multiscale image execution requires its native timestep condition tensor')
        coarse = hidden.transpose(1, 2).reshape(hidden.shape[0], self.width, fine.shape[-2]//2, fine.shape[-1]//2)
        return self.call(self.steps[str(index)], fine, coarse, condition, checkpoint=checkpoint)

    def decode(self, initial, final):
        difference = (final.float()-initial.float()).to(self.decoder.weight.dtype)
        return self.decoder(difference).flatten(2).transpose(1, 2)


class MultiscaleRegions(nn.Module):
    def __init__(self, spec, width):
        super().__init__()
        declarations = {r['id']: r for r in spec['regions']}
        self.regions = nn.ModuleDict({item['region']: DetailStage(declarations[item['region']], width, item['width'])
            for item in spec['multiscale_regions']})
        self.configure_scales(spec)

    def configure_scales(self, spec):
        for item in spec['multiscale_regions']:
            value = coarse_scale(item)
            for step in self.regions[item['region']].steps.values():
                step.coarse_scale = value


def install(model, spec):
    model = getattr(model, 'decoder', getattr(model, 'transformer', model))
    declarations = [] if spec is None else spec.get('multiscale_regions', [])
    if not declarations:
        if hasattr(model, NAME):
            delattr(model, NAME)
        return
    if spec['architecture'] not in ('anima','moss_image'):
        raise ValueError('Multiscale condition adapter is not implemented for this architecture')
    width = model.config.dim if spec['architecture']=='moss_image' else model.model_channels
    reference = next(model.parameters())
    existing = getattr(model, NAME, None)
    if existing is not None:
        regions = {r['id']: r for r in spec['regions']}
        expected = {item['region']: item['width'] for item in declarations}
        if set(existing.regions)-set(expected):
            raise ValueError('Removing multiscale state requires an explicit conversion')
        for name, fine in expected.items():
            stage = existing.regions[name] if name in existing.regions else None
            if stage is None:
                existing.regions[name] = DetailStage(regions[name], width, fine).to(reference)
            elif stage.fine != fine or set(stage.steps) != {str(i) for i in
                    range(regions[name]['start_block'], regions[name]['end_block'])}:
                raise ValueError('Changing multiscale widths or depth requires an explicit conversion')
        existing.configure_scales(spec)
        return
    model.add_module(NAME, MultiscaleRegions(spec, width).to(reference))


def validate_loaded(model, missing, unexpected):
    if any(NAME+'.' in name for name in (*missing, *unexpected)):
        raise ValueError('Multiscale structural weights are missing or unexpected')
    module = getattr(model, NAME, None)
    if module is not None and any(not p.is_meta and not torch.isfinite(p).all() for p in module.parameters()):
        raise ValueError('Multiscale structural weights must be finite')
