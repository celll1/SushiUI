"""Explicit central-seed migration from a legacy MOSS codec bridge."""
import torch
from torch import nn
from core.models.components import native_codec_io

CHANGED = ('video_embedder.', 'final_linear_video.', 'vae_latent_bridge.',
           'moss_partition_global_adapter.key.', 'moss_partition_global_adapter.value.',
           'moss_partition_global_adapter.query.')


def changed_parameter(name):
    return name.startswith(CHANGED)


@torch.no_grad()
def convert(model):
    from core.adapters import is_adapter_covered
    from core.models.components.latent_adapter import uses_exposure_noise
    pair = getattr(model, 'vae_latent_bridge', None)
    if pair is None or native_codec_io.declaration(model) is not None:
        raise ValueError('Native MOSS IO migration requires a legacy spatial bridge')
    if not hasattr(pair, 'input') or not hasattr(pair, 'output') or not pair.ready:
        raise ValueError('Native MOSS IO migration requires calibrated legacy coefficients')
    if (model.training or any(p.grad is not None for p in model.parameters())
            or getattr(model, '_layer_offload_conductor', None) is not None
            or hasattr(model, '_orig_mod') or any(is_adapter_covered(m) for m in model.modules())):
        raise ValueError('Native MOSS IO migration requires offline evaluation without live adapters or gradients')
    if (getattr(model, '_residual_unet_spec', None) or getattr(model, 'parent_token_io', None) is not None
            or getattr(model, 'latent_detail_refiner', None) is not None):
        raise ValueError('Native MOSS IO migration currently requires a flat model without a refiner')
    if (pair.declaration.get('grid_transport') or pair.declaration.get('hidden_grid')
            or uses_exposure_noise(pair.declaration)):
        raise ValueError('Native MOSS IO migration requires native grids and estimated-noise boundaries')
    record = native_codec_io.from_alignment(pair.declaration)
    incoming, outgoing = model.video_embedder, model.final_linear_video
    if type(incoming) is not nn.Linear or type(outgoing) is not nn.Linear:
        raise ValueError('Native MOSS IO migration requires materialized floating patch projections')
    a, b = pair.input.projection, pair.output.projection
    width, channels = a.weight.shape[:2]
    hidden = model.config.dim
    if (incoming.weight.shape != (hidden, width*4) or outgoing.weight.shape != (width*4, hidden)
            or incoming.bias is None or outgoing.bias is not None
            or b.weight.shape != (channels, width, 3, 3)
            or channels != record['channels'] or model.config.latent_channels != width*4):
        raise ValueError('Native MOSS IO migration source projections disagree with its codec')
    e, head = incoming.weight.detach().double(), outgoing.weight.detach().double()
    ac = a.weight.detach().to(e)[:, :, 1, 1]
    bc = b.weight.detach().to(head)[:, :, 1, 1]
    # MOSS packs channel before phase on both sides; Anima's output order differs.
    ein = torch.einsum('dcp,cn->dnp', e.reshape(hidden, width, 4), ac).flatten(1)
    bias = incoming.bias.double() + torch.einsum('dcp,c->d', e.reshape(hidden, width, 4), a.bias.to(e))
    readout = torch.einsum('oc,cpd->opd', bc, head.reshape(width, 4, hidden)).flatten(0, 1)
    summary = getattr(model, 'moss_partition_global_adapter', None)
    projections = {}
    if summary is not None:
        if summary.channel_io is not None or summary.channels != width*4:
            raise ValueError('Native MOSS IO migration requires legacy global-summary projections')
        for name in ('key', 'value', 'query'):
            old = getattr(summary, name)
            if type(old) is not nn.Linear or old.bias is not None or old.in_features != width*4+2:
                raise ValueError('Native MOSS IO migration found incompatible global-summary IO')
            values = old.weight.detach().double()
            folded = torch.einsum('rcp,cn->rnp', values[:, :-2].reshape(summary.rank, width, 4), ac.to(values))
            projections[name] = (old, torch.cat((folded.flatten(1), values[:, -2:]), 1))
    tensors = [ein, bias, readout, *(value for _, value in projections.values())]
    if any(not torch.isfinite(value).all() for value in tensors):
        raise ValueError('Native MOSS IO migration produced nonfinite coefficients')
    def linear(old, weight, bias=None):
        # Allocate all replacements before mutating the source; preserve RNG and ownership.
        with torch.device('meta'):
            result = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
        result.weight = nn.Parameter(weight.to(old.weight).clone(), requires_grad=old.weight.requires_grad)
        if bias is not None:
            result.bias = nn.Parameter(bias.to(old.bias).clone(), requires_grad=old.bias.requires_grad)
        if not torch.isfinite(result.weight).all() or bias is not None and not torch.isfinite(result.bias).all():
            raise ValueError('Native MOSS IO migration overflowed the destination precision')
        return result.train(old.training)
    new_input, new_output = linear(incoming, ein, bias), linear(outgoing, readout)
    replacements = {name: linear(old, value) for name, (old, value) in projections.items()}
    before = dict(model.named_parameters())
    model.video_embedder, model.final_linear_video = new_input, new_output
    model.register_to_config(latent_channels=channels*4)
    if summary is not None:
        for name, layer in replacements.items():
            setattr(summary, name, layer)
        summary.channels = channels*4
    del model.vae_latent_bridge
    model.__dict__.pop('_moss_codec_artifact_identity', None)
    native_codec_io.install(model, record)
    after = dict(model.named_parameters())
    if any(after.get(name) is not value for name, value in before.items() if not changed_parameter(name)):
        raise RuntimeError('Native MOSS IO migration changed a shared parameter')
    return dict(version=1, initialization='central-seed-approximate', from_channels=width,
        to_channels=channels, output_bias='discarded', spatial_halos='discarded', noise_R='discarded',
        shared_parameters=sorted(name for name in after if not changed_parameter(name)),
        fresh_parameters=sorted(name for name in after if changed_parameter(name)),
        removed_parameters=sorted(set(before)-set(after)))


@torch.no_grad()
def export_checkpoint(source, output_dir):
    """Write a separate converted model; old optimizer states require a fresh run."""
    import json
    from pathlib import Path
    from safetensors import safe_open
    from core.models.common.single_file_format import read_metadata
    from core.models.common.quantized_export import ShardWriter, DEFAULT_EXPORT_SHARD_BYTES
    from core.training.moss_full_export import inventory
    from .loader import load_components
    from .residual_unet import native_config
    from .partition_global import metadata_for
    source, destination = Path(source).resolve(), Path(output_dir).resolve()
    if not source.is_file() or destination.exists() or not destination.parent.is_dir():
        raise ValueError('Native MOSS migration requires a checkpoint and a new output directory with an existing parent')
    metadata = read_metadata(str(source))
    if metadata.get('model_type') != 'moss_image':
        raise ValueError('Native MOSS migration requires a MOSS checkpoint')
    if any(key in metadata for key in ('moss_fp8_full', 'moss_schedule_free_artifact')):
        raise ValueError('Native MOSS migration currently requires ordinary floating or ConvRot checkpoint weights')
    _, locations, _ = inventory(source)
    parts = load_components(source, torch_dtype=torch.float32)
    model = parts['transformer']
    report = convert(model)
    metadata.pop('component.vae.alignment', None)
    metadata.update(native_codec_io.metadata(model))
    metadata.update(metadata_for(model))
    metadata['moss_image_config'] = json.dumps(native_config(model), sort_keys=True)
    metadata['moss_native_io_migration'] = json.dumps(dict(report, source=str(source), optimizer='fresh-run-required'), sort_keys=True)
    # Source component locators may be relative to a different directory.
    paths = parts['component_paths']
    locators = dict(format='moss-components-v2', **{key:paths[key] for key in ('text_encoder', 'vae', 'tokenizer')})
    destination.mkdir()
    writer = ShardWriter(str(destination/'moss_image_native_io.safetensors'), metadata, DEFAULT_EXPORT_SHARD_BYTES)
    try:
        for name, value in model.state_dict().items():
            writer.add(name, value.detach().cpu().contiguous())
        for file in sorted(set(locations.values())):
            with safe_open(str(file), framework='pt', device='cpu') as handle:
                for name in handle.keys():
                    if name.startswith(('text_encoder.', 'vae.')):
                        writer.add(name, handle.get_tensor(name))
        written = Path(writer.close())
        written.with_name(written.name+'.components.json').write_text(json.dumps(locators, indent=2)+'\n', encoding='utf-8')
    except BaseException:
        writer.abort()
        raise
    return written, report
