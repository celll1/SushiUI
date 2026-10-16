"""Width migration with stable RMS divisors and timestep frequencies."""
from dataclasses import asdict, replace
import math

import torch

from .local_refiner import canonical_digest, create_refiner, RefinerSpec


@torch.no_grad()
def resize_refiner(module, width, *, seed, profile=None, allow_shrink=False):
    if type(width) is not int or width < 1:
        raise ValueError("Local refiner width must be a positive integer")
    old = module.spec.width
    if width < old and not allow_shrink:
        raise ValueError("Local refiner width reduction requires resize policy 'truncate'")
    spec = replace(module.spec, width=width, profile=profile or module.spec.profile,
                   normalization_channels=module.spec.normalization_channels or old,
                   step_embedding_width=module.spec.step_embedding_width or old)
    result = create_refiner(spec, seed=seed).to(device=next(module.parameters()).device)
    keep = min(old, width)

    def copy_prefix(target, source):
        slices = tuple(slice(0, min(a, b)) for a, b in zip(target.shape, source.shape))
        target[slices].copy_(source[slices])

    def copy_layer(target, source, *, zero_added_outputs=True):
        copy_prefix(target.weight, source.weight)
        if target.bias is not None:
            copy_prefix(target.bias, source.bias)
        if zero_added_outputs and target.weight.shape[0] > source.weight.shape[0]:
            target.weight[source.weight.shape[0]:].zero_()
            if target.bias is not None:
                target.bias[source.bias.shape[0]:].zero_()

    result.context_norm.weight.copy_(module.context_norm.weight)
    copy_layer(result.context_proj, module.context_proj, zero_added_outputs=False)
    copy_layer(result.stem, module.stem)
    if width > old:
        result.stem.weight[:old, 2*spec.grid.channels+old:].zero_()
    copy_layer(result.time_mlp[0], module.time_mlp[0])
    copy_layer(result.time_mlp[2], module.time_mlp[2])
    for target, source in zip(result.blocks, module.blocks):
        copy_prefix(target.norm1.weight, source.norm1.weight)
        copy_prefix(target.norm2.weight, source.norm2.weight)
        for offset, old_offset in ((0, 0), (width, old)):
            target.film.weight[offset:offset+keep, :keep].copy_(source.film.weight[old_offset:old_offset+keep, :keep])
            target.film.bias[offset:offset+keep].copy_(source.film.bias[old_offset:old_offset+keep])
            target.film.weight[offset+keep:offset+width].zero_()
            target.film.bias[offset+keep:offset+width].zero_()
        copy_layer(target.conv1, source.conv1)
        copy_layer(target.conv2, source.conv2)
    copy_layer(result.out, module.out)
    if width > old:
        # Nonzero readout lets initially zero new channels learn on the first update.
        generator = torch.Generator().manual_seed(seed)
        added = torch.rand(result.out.weight[:, old:].shape, generator=generator)*2-1
        result.out.weight[:, old:].copy_(added.to(result.out.weight.device)/math.sqrt(width))
    result.train(module.training)
    source_parameters = dict(module.named_parameters())
    for name, parameter in result.named_parameters():
        parameter.requires_grad_(source_parameters[name].requires_grad)
    return result


def validate_resize_history(manifest):
    history = manifest["resizes"]
    if not isinstance(history, list):
        raise ValueError("Malformed local refiner resize history")
    previous = {}
    entries = {entry["stream"]: entry for entry in manifest["entries"]}
    keys = {"stream", "from_width", "to_width", "policy", "seed", "step", "parent", "source_spec", "target_spec"}
    for record in history:
        if not isinstance(record, dict) or set(record) != keys:
            raise ValueError("Malformed local refiner resize record")
        if (record["stream"] not in entries or record["policy"] not in ("preserve", "truncate")
                or any(type(record[key]) is not int or record[key] < 1 for key in ("from_width", "to_width"))
                or type(record["step"]) is not int or record["step"] < 0
                or type(record["seed"]) is not int or not 0 <= record["seed"] < 2**63
                or not isinstance(record["parent"], str)
                or any(not isinstance(record[key], str) or len(record[key]) != 64
                       for key in ("source_spec", "target_spec"))):
            raise ValueError("Invalid local refiner resize record")
        if record["to_width"] < record["from_width"] and record["policy"] != "truncate":
            raise ValueError("Lossy local refiner resize is not declared")
        last = previous.get(record["stream"])
        if last and (last["to_width"] != record["from_width"] or last["target_spec"] != record["source_spec"]):
            raise ValueError("Broken local refiner resize lineage")
        previous[record["stream"]] = record
    for stream, record in previous.items():
        spec = RefinerSpec.from_dict(entries[stream]["spec"])
        if record["to_width"] != spec.width or record["target_spec"] != canonical_digest(asdict(spec)):
            raise ValueError("Local refiner resize history conflicts with its structure")
