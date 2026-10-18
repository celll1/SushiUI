"""Explicit legacy-swap migration to plain native-channel Anima patch projections."""
import torch

from core.models.components import native_codec_io

CHANGED = ('x_embedder.proj.1.', 'final_layer.linear.', 'vae_latent_bridge.',
           'anima_partition_global_adapter.key.', 'anima_partition_global_adapter.value.',
           'anima_partition_global_adapter.query.')


def changed_parameter(name):
    return any(name.startswith(prefix) for prefix in CHANGED)


@torch.no_grad()
def convert(model):
    from core.models.components.latent_adapter import uses_exposure_noise
    from core.models.components.latent_io import resize_latent_io
    from core.models.components.split_linear import SplitLinear
    from core.models.components.wiring import ANIMA_LATENT_IO
    from .partition_global import AnimaPartitionGlobalAdapter
    pair = getattr(model, 'vae_latent_bridge', None)
    if pair is None or native_codec_io.declaration(model) is not None:
        raise ValueError('Native IO migration requires a legacy spatial-swap model')
    if not hasattr(pair, 'input') or not hasattr(pair, 'output'):
        raise ValueError('Native IO migration requires legacy spatial bridge coefficients')
    if not pair.ready:
        raise ValueError('Native IO migration refuses uncalibrated source bridges')
    if (model.patch_spatial, model.patch_temporal, model.concat_padding_mask) != (2, 1, True):
        raise ValueError('Native IO migration requires Anima image patch2 and padding mask')
    if getattr(model, '_residual_unet_spec', None) or getattr(model, 'latent_detail_refiner', None) is not None:
        raise ValueError('Native IO migration currently requires a flat model without a refiner')
    if pair.declaration.get('grid_transport') or pair.declaration.get('hidden_grid') or uses_exposure_noise(pair.declaration):
        raise ValueError('Native IO migration requires native-codec states and estimated-noise source boundaries')
    declaration = native_codec_io.from_alignment(pair.declaration)
    channels = declaration['channels']
    before = dict(model.named_parameters())
    input_layer = model.x_embedder.proj[1]
    output_layer = model.final_layer.linear
    if isinstance(input_layer, SplitLinear):
        input_layer = input_layer.merged()
    if isinstance(output_layer, SplitLinear):
        output_layer = output_layer.merged()
    # Central spatial composition is a seed; calibration fits the plain patch IO.
    e = input_layer.weight.detach().double()
    a = pair.input.projection.weight.detach().double()
    b = pair.output.projection.weight.detach().double()
    width = a.shape[0]
    if e.shape[1] != (width+1)*4 or output_layer.weight.shape != (width*4, model.model_channels):
        raise ValueError('Source patch IO disagrees with its spatial bridge')
    ein = torch.einsum('dcp,cn->dnp', e[:, :width*4].reshape(model.model_channels, width, 4), a[:, :, 1, 1])
    head = torch.einsum('oc,pcd->pod', b[:, :, 1, 1], output_layer.weight.detach().double().reshape(4, width, model.model_channels))
    adapter = getattr(model, 'anima_partition_global_adapter', None)
    replacement = None
    if adapter is not None:
        replacement = AnimaPartitionGlobalAdapter(channels, adapter.hidden_dim, rank=adapter.rank,
            summary_tokens=adapter.summary_tokens, dtype=adapter.key.weight.dtype).to(adapter.key.weight.device)
        replacement.out.weight.copy_(adapter.out.weight)
        replacement.summary_queries.copy_(adapter.summary_queries)
        for key in ('key', 'value', 'query'):
            old = getattr(adapter, key).weight
            weight = torch.einsum('rcp,cn->rnp', old[:, :-2].double().reshape(adapter.rank, width, 4), a[:, :, 1, 1])
            getattr(replacement, key).weight.copy_(torch.cat((weight.flatten(1), old[:, -2:].double()), 1))
    model.x_embedder.proj[1] = input_layer
    model.final_layer.linear = output_layer
    resize_latent_io(model, ANIMA_LATENT_IO, channels)
    model.x_embedder.proj[1].weight.copy_(torch.cat((ein.flatten(1), e[:, -4:]), 1))
    model.final_layer.linear.weight.copy_(head.flatten(0, 1))
    del model.vae_latent_bridge
    if replacement is not None:
        model.anima_partition_global_adapter = replacement
    native_codec_io.install(model, declaration)
    after = dict(model.named_parameters())
    for name, value in before.items():
        if not changed_parameter(name) and after.get(name) is not value:
            # Global summary/out tensors are copied without a change of meaning.
            if not name.startswith('anima_partition_global_adapter.') or not torch.equal(after[name], value):
                raise RuntimeError(f'Native IO migration changed a shared parameter: {name}')
    return dict(version=1, from_channels=width, to_channels=channels,
        shared_parameters=sorted(name for name in after if not changed_parameter(name)),
        fresh_parameters=sorted(name for name in after if changed_parameter(name)),
        removed_parameters=sorted(set(before)-set(after)))


def migrate_optimizer(payload, *, owner='transformer.'):
    if not isinstance(payload, dict) or not isinstance(payload.get('state'), dict):
        raise ValueError('Native IO migration requires a named optimizer state')
    groups, names = payload.get('param_groups'), payload.get('_sushi_param_names')
    if not isinstance(groups, list) or not isinstance(names, list) or len(groups) != len(names):
        raise ValueError('Native IO migration refuses optimizer states without stable parameter names')
    result = dict(payload, state=dict(payload['state']))
    seen, seen_ids, dropped, kept = set(), set(), [], []
    for group, paths in zip(groups, names):
        if not isinstance(paths, list) or len(paths) != len(group['params']):
            raise ValueError('Malformed optimizer parameter-name metadata')
        for name, key in zip(paths, group['params']):
            if not isinstance(name, str) or name in seen or key in seen_ids:
                raise ValueError('Missing or duplicate optimizer parameter name')
            seen.add(name)
            seen_ids.add(key)
            if not name.startswith(owner):
                raise ValueError('Native Anima migration received a foreign optimizer parameter owner')
            entry = result['state'].get(key, result['state'].get(str(key)))
            if entry is None:
                continue
            if changed_parameter(name[len(owner):]):
                result['state'].pop(key, None)
                result['state'].pop(str(key), None)
                dropped.append(name)
            else:
                kept.append(name)
    if not kept:
        raise ValueError('Native IO migration retained no shared optimizer states')
    parked = result.pop('_sushi_local_refiner_parked', None)
    return result, dict(kept=kept, reset=dropped, removed_parked_refiner=parked is not None)


class RidgeProjection:
    """Accumulate a plain linear readout; ridge is relative to mean feature energy."""
    def __init__(self):
        self.gram = self.rhs = None
        self.samples = 0

    @torch.no_grad()
    def add(self, features, target):
        x, y = features.reshape(-1, features.shape[-1]).double(), target.reshape(-1, target.shape[-1]).double()
        if x.shape[0] != y.shape[0] or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError('Invalid native IO calibration sample')
        gram, rhs = x.T @ x, x.T @ y
        if self.gram is None:
            self.gram, self.rhs = gram, rhs
        else:
            self.gram.add_(gram); self.rhs.add_(rhs)
        self.samples += x.shape[0]

    @torch.no_grad()
    def finish(self, ridge):
        if self.gram is None or not 0 < ridge <= 1:
            raise ValueError('Native IO calibration requires samples and a positive bounded ridge')
        scale = self.gram.diag().mean()
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError('Native IO calibration has no feature energy')
        regularized = self.gram + torch.eye(self.gram.shape[0], device=self.gram.device, dtype=self.gram.dtype)*(scale*ridge)
        result = torch.linalg.solve(regularized, self.rhs).T
        if not torch.isfinite(result).all():
            raise ValueError('Native IO calibration produced nonfinite coefficients')
        return result


def output_features(value, patch=2):
    b, c, t, h, w = value.shape
    if t != 1 or h % patch or w % patch:
        raise ValueError('Native output calibration requires patch-aligned image latents')
    return value[:, :, 0].reshape(b, c, h//patch, patch, w//patch, patch).permute(0, 2, 4, 3, 5, 1).reshape(-1, patch*patch*c)


@torch.no_grad()
def condition_input(weight, minimum_fraction):
    """Raise weak target directions inside the existing input projection only."""
    if not 0 <= minimum_fraction <= 1 or not torch.isfinite(weight).all():
        raise ValueError('Invalid native input conditioning')
    u, s, v = torch.linalg.svd(weight[:, :-4].double(), full_matrices=False)
    floor = s.max()*minimum_fraction
    conditioned = torch.cat(((u*s.clamp_min(floor))@v, weight[:, -4:].double()), 1).to(weight)
    return conditioned, dict(fraction=minimum_fraction, maximum=float(s.max()), minimum_before=float(s.min()),
        minimum_after=float(s.clamp_min(floor).min()), changed_directions=int((s<floor).sum()))
