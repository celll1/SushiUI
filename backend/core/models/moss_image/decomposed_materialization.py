"""Session-owned FP32 directions for decomposed adapters on original ConvRot bases."""
import torch
from torch import nn
from .relora_materialization import DECOMPOSED_FORMAT, read_record


class FloatingDirection(nn.Linear):
    def __init__(self, packed, enabled):
        from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight
        super().__init__(packed.in_features, packed.out_features, bias=packed.bias is not None, device='meta')
        weight = dequantize_int8_convrot_weight(packed.weight, packed.weight_scale.reshape(-1, 1), packed.convrot_groupsize)
        self.weight = nn.Parameter(weight.float().contiguous(), requires_grad=False)
        if packed.bias is not None:
            self.bias = nn.Parameter(packed.bias.detach().float().clone(), requires_grad=False)
        self.packed = packed
        self.compute_dtype = packed.compute_dtype
        self.enabled = enabled
        from .full_text import align_cpu_storage
        align_cpu_storage(nn.ParameterList([p for p in (self.weight, self.bias) if p is not None]))

    def _apply(self, fn, recurse=True):
        fixed = (self.weight, self.bias)
        def preserve(value):
            moved = fn(value)
            if any(value is item for item in fixed) and moved.dtype != torch.float32:
                return value.to(device=moved.device)
            return moved
        return super()._apply(preserve, recurse=recurse)

    def forward(self, value):
        if not self.enabled(): return self.packed(value)
        return torch.nn.functional.linear(value.float(), self.weight, self.bias).to(value.dtype)


@torch.no_grad()
def compact_released_cpu_storage(module, released):
    """Remove released dense directions from surviving frozen CPU master planes."""
    groups = {}
    for tensor in (*module.parameters(), *module.buffers()):
        if tensor.device.type == 'cpu' and tensor.dtype == torch.float32:
            storage = tensor.untyped_storage()
            if storage._cdata in released:
                groups.setdefault(storage._cdata, {})[id(tensor)] = tensor
    for tensors in groups.values():
        tensors = list(tensors.values())
        storage = tensors[0].untyped_storage()
        spans = []
        for tensor in tensors:
            if tensor.numel():
                start = tensor.storage_offset()
                end = start + 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
                spans.append((start, end))
        merged = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        count = max(1, sum(end - start for start, end in merged) + 15 * len(merged))
        if count * 4 >= storage.nbytes():
            continue
        source = torch.empty(0, dtype=torch.float32).set_(storage, 0, (storage.nbytes() // 4,), (1,))
        compact = torch.empty(count, dtype=torch.float32)
        mapping, cursor = [], 0
        for start, end in merged:
            # Preserve CPU reduction alignment as well as overlapping tensor aliases.
            cursor += ((source.data_ptr() + start * 4 - compact.data_ptr() - cursor * 4) % 64) // 4
            compact[cursor:cursor + end - start].copy_(source[start:end])
            mapping.append((start, end, cursor))
            cursor += end - start
        for tensor in tensors:
            offset = next((new + tensor.storage_offset() - start for start, end, new in mapping
                           if start <= tensor.storage_offset() < end), 0)
            tensor.data = compact.as_strided(tensor.shape, tensor.stride(), offset)


class GenerationBases:
    def __init__(self, session, files, model, components):
        from core.adapters import AdapterIncompatible
        self.entries = []
        try: records = [read_record(file.metadata) for file in files]
        except ValueError as error: raise AdapterIncompatible(str(error)) from error
        active = [record for record in records if record is not None and record['format'] == DECOMPOSED_FORMAT]
        if not active: return
        if any(record != active[0] for record in records):
            raise AdapterIncompatible('MOSS decomposed materialization stacks require matching v3 base declarations')
        from types import SimpleNamespace
        from .text_adapters import frozen_identity
        context = getattr(model, '_moss_source_context', None)
        if context is None: raise AdapterIncompatible('MOSS decomposed materialization requires a loaded source identity')
        identity = getattr(model, '_moss_materialization_source_sha256', None)
        if identity is None:
            identity = frozen_identity(SimpleNamespace(**context))
            model._moss_materialization_source_sha256 = identity
        if identity != active[0]['source_sha256']:
            raise AdapterIncompatible('MOSS decomposed materialization source identity differs')
        self.session, self.files, self.components = session, files, components
        self.record = active[0]

    def install(self):
        if not hasattr(self, 'record'): return
        from core.adapters import AdapterIncompatible
        from core.adapters.composite import get_module_slot, set_module_slot
        from core.models.common.convrot_int8_linear import ConvRotInt8Linear
        try:
            for path in self.record['targets']:
                text = path.startswith('text_encoder.')
                owner = next((item for item in self.components if item.name == ('text_encoder' if text else 'transformer') and item.enabled), None)
                selected = [file for file in self.files if file.apply_to_text_encoder] if text else [file for file in self.files if file.apply_to_unet]
                if owner is None or not selected: continue
                relative = path.removeprefix('text_encoder.') if text else path
                parent_path, slot = relative.rsplit('.', 1)
                parent = owner.module.get_submodule(parent_path)
                packed = get_module_slot(parent, slot)
                if not isinstance(packed, ConvRotInt8Linear):
                    raise AdapterIncompatible('MOSS decomposed materialization requires original packed owned targets')
                floating = FloatingDirection(packed, lambda selected=selected: any(self.session.file_active(file) for file in selected))
                set_module_slot(parent, slot, floating)
                self.entries.append((owner.name, parent, slot, packed, floating))
        except BaseException:
            self.restore()
            raise

    def restore(self, component=None):
        from core.adapters.composite import get_module_slot, set_module_slot
        retained, released = [], {}
        for name, parent, slot, packed, floating in reversed(self.entries):
            if component is not None and component != name:
                retained.append((name, parent, slot, packed, floating))
                continue
            if get_module_slot(parent, slot) is not floating:
                raise RuntimeError('MOSS floating direction must be detached before restoring its packed base')
            if floating.weight.device.type == 'cpu':
                released.setdefault(name, set()).add(floating.weight.untyped_storage()._cdata)
            set_module_slot(parent, slot, packed)
        for owner in getattr(self, 'components', ()):
            if owner.name in released:
                compact_released_cpu_storage(owner.module, released[owner.name])
        self.entries = list(reversed(retained))
