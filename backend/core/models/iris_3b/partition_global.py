"""Native RGB full-canvas summaries injected before Iris joint attention."""
import json
import torch
from torch import nn
import torch.nn.functional as F
from core.training.partition import PartitionBox

NAME = "iris_partition_global_adapter"
METADATA_KEY = "sushi.iris.partition_global"
DELTA_NAME = "_iris_partition_global_delta"
BASE_KEY = "sushi.iris.partition_global_base"


def inspect_saved(weights, cfg, *, prefixed):
    """Inspect summary geometry and storage without reading tensor payloads."""
    from math import prod
    from pathlib import Path
    from types import SimpleNamespace
    from safetensors import safe_open
    from core.models.common.single_file_format import read_metadata, is_index_path
    path = Path(weights)
    if not path.exists() and not is_index_path(str(path)):
        path = Path(str(path) + '.index.json')
    raw = read_metadata(str(path)).get(METADATA_KEY)
    prefix = ('transformer.' if prefixed else '') + NAME + '.'
    if is_index_path(str(path)):
        mapping = json.loads(path.read_text(encoding='utf-8')).get('weight_map')
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError('Iris checkpoint requires a nonempty weight map')
        files = {}
        for key, filename in mapping.items():
            if not isinstance(key, str) or not isinstance(filename, str):
                raise ValueError('Invalid Iris checkpoint weight map')
            shard = (path.parent / filename).resolve()
            if shard.parent != path.parent.resolve() or not filename.endswith('.safetensors'):
                raise ValueError('Iris checkpoint shard must be in its index directory')
            files.setdefault(shard, set()).add(key)
    else:
        files = {path: None}
    headers = {}
    sizes = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'I8': 1,
             'U8': 1, 'F8_E4M3': 1, 'F8_E5M2': 1}
    for shard, declared in files.items():
        with safe_open(str(shard), framework='pt', device='cpu') as handle:
            if (handle.metadata() or {}).get(METADATA_KEY) != raw:
                raise ValueError('Iris index and shard summary declarations disagree')
            keys = set(handle.keys())
            if declared is not None and not declared.issubset(keys):
                raise ValueError('Iris checkpoint shard is missing declared tensors')
            selected = {key for key in keys if key.startswith(prefix)}
            if declared is not None and not selected.issubset(declared):
                raise ValueError('Iris summary tensors are absent from the shard index')
            for key in selected:
                name = key.removeprefix(prefix)
                if name in headers:
                    raise ValueError('Duplicate Iris summary tensor')
                tensor = handle.get_slice(key)
                headers[name] = (tuple(tensor.get_shape()), tensor.get_dtype())
    if raw is None:
        if headers:
            raise ValueError('Iris summary tensors require a declaration')
        return None
    with torch.device('meta'):
        module = create(SimpleNamespace(cfg=cfg.model), json.loads(raw), dtype=torch.float32)
    if module is None:
        raise ValueError('Iris summary declaration requires an object')
    expected = {key: tuple(value.shape) for key, value in module.state_dict().items()}
    allowed = set(expected)
    floating = {'F64', 'F32', 'F16', 'BF16'}
    packed = {'I8', 'F8_E4M3', 'F8_E5M2'}
    for key, shape in expected.items():
        header = headers.get(key)
        if header is None or header[0] != shape:
            raise ValueError(f'Iris summary tensor geometry mismatch: {key}')
        dtype = header[1]
        if dtype in packed and key.endswith('.weight'):
            stem = key.removesuffix('.weight')
            marker = headers.get(stem + '.comfy_quant')
            scale = headers.get(stem + '.weight_scale')
            scale_shapes = {(shape[0],)}
            if marker is not None:
                if dtype != 'I8' or marker[1] != 'U8' or len(marker[0]) != 1 or not 0 < marker[0][0] <= 4096:
                    raise ValueError('Invalid Iris summary quantization marker header')
                scale_shapes.add((shape[0], 1))
                allowed.add(stem + '.comfy_quant')
            if scale is None or scale[0] not in scale_shapes or scale[1] != 'F32':
                raise ValueError('Iris packed summary requires per-row FP32 scales')
            allowed.add(stem + '.weight_scale')
        elif dtype not in floating:
            raise ValueError(f'Invalid Iris summary tensor dtype: {key}')
    if set(headers) != allowed:
        raise ValueError('Iris summary contains unexpected tensors')
    return dict(metadata=module.metadata(), parameters=sum(p.numel() for p in module.parameters()),
                storage_bytes=sum(prod(shape) * sizes[dtype] for shape, dtype in headers.values()),
                loaded_in_model=False, packed_output=headers['out.weight'][1] in packed)


class IrisPartitionGlobalAdapter(nn.Module):
    def __init__(self, patch_size, hidden_dim, *, rank, summary_tokens, dtype=torch.float32):
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (patch_size, hidden_dim, rank, summary_tokens)):
            raise ValueError("Iris global summary dimensions require positive integers")
        if rank > 512 or summary_tokens > 256:
            raise ValueError("Iris global summary rank/token bounds exceeded")
        self.patch_size, self.hidden_dim = patch_size, hidden_dim
        self.rank, self.summary_tokens = rank, summary_tokens
        features = 3 * patch_size**2 + 2
        self.key = nn.Linear(features, rank, bias=False, dtype=dtype)
        self.value = nn.Linear(features, rank, bias=False, dtype=dtype)
        self.query = nn.Linear(features, rank, bias=False, dtype=dtype)
        self.summary_queries = nn.Parameter(torch.randn(summary_tokens, rank, dtype=dtype) / rank**.5)
        self.out = nn.Linear(rank, hidden_dim, bias=False, dtype=dtype)
        nn.init.zeros_(self.out.weight)

    def forward(self, pixels, box=None):
        p = self.patch_size
        if (pixels.ndim != 4 or pixels.shape[1] != 3 or min(pixels.shape) < 1
                or any(n % p for n in pixels.shape[-2:]) or not pixels.is_floating_point()):
            raise ValueError("Iris global summaries require patch-aligned BCHW RGB pixels")
        batch, _, height, width = pixels.shape
        h, w = height // p, width // p
        box = PartitionBox(0, 0, h, w) if box is None else box
        if (not isinstance(box, PartitionBox) or any(type(v) is not int for v in
                (box.top, box.left, box.bottom, box.right)) or not
                (0 <= box.top < box.bottom <= h and 0 <= box.left < box.right <= w)):
            raise ValueError("Iris global summary region lies outside the full patch canvas")
        patches = F.unfold(pixels, kernel_size=p, stride=p).transpose(1, 2)
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=pixels.device, dtype=pixels.dtype),
                             torch.linspace(-1, 1, w, device=pixels.device, dtype=pixels.dtype), indexing="ij")
        coordinates = torch.stack((y, x), dim=-1).flatten(0, 1).expand(batch, -1, -1)
        full = torch.cat((patches, coordinates), dim=-1)
        local = full.reshape(batch, h, w, -1)[:, box.top:box.bottom, box.left:box.right].flatten(1, 2)
        if not torch.is_autocast_enabled(full.device.type):
            full, local = full.to(self.key.weight.dtype), local.to(self.key.weight.dtype)
        keys, values = self.key(full), self.value(full)
        weights = torch.softmax(torch.einsum("sr,bnr->bsn", self.summary_queries, keys) * self.rank**-.5,
                                dim=-1, dtype=torch.float32).to(values.dtype)
        summaries = torch.einsum("bsn,bnr->bsr", weights, values)
        queries = self.query(local)
        weights = torch.softmax(torch.einsum("bnr,bsr->bns", queries, summaries) * self.rank**-.5,
                                dim=-1, dtype=torch.float32).to(summaries.dtype)
        return self.out(torch.einsum("bns,bsr->bnr", weights, summaries))

    def metadata(self):
        return dict(schema_version=1, algorithm="iris_rgb_partition_global", channels=3,
                    patch_size=self.patch_size, hidden_dim=self.hidden_dim, rank=self.rank,
                    summary_tokens=self.summary_tokens, injection="main_patch_embedding",
                    coordinate_axes=["height", "width"])


def declaration(model, *, rank, summary_tokens):
    return dict(schema_version=1, algorithm="iris_rgb_partition_global", channels=3,
                patch_size=model.cfg.patch_size, hidden_dim=model.cfg.hidden_size, rank=rank,
                summary_tokens=summary_tokens, injection="main_patch_embedding",
                coordinate_axes=["height", "width"])


def create(model, specification, *, dtype=None):
    if specification is None:
        return None
    if not isinstance(specification, dict):
        raise ValueError("Iris global summary declaration requires an object")
    if any(type(specification.get(key)) is not int for key in
           ("schema_version", "channels", "patch_size", "hidden_dim", "rank", "summary_tokens")):
        raise ValueError("Iris global summary declaration dimensions require integers")
    adapter = IrisPartitionGlobalAdapter(model.cfg.patch_size, model.cfg.hidden_size,
        rank=specification.get("rank"), summary_tokens=specification.get("summary_tokens"),
        dtype=dtype or next(model.parameters()).dtype)
    if specification != adapter.metadata():
        raise ValueError("Iris global summary declaration conflicts with native geometry")
    return adapter


def install(model, specification, *, dtype=None):
    adapter = create(model, specification, dtype=dtype)
    if adapter is None:
        return None
    if hasattr(model, NAME):
        raise ValueError("Iris global summary adapter is already installed")
    model.add_module(NAME, adapter)
    return adapter


def state_identity(values):
    from hashlib import sha256
    digest=sha256()
    for name,value in sorted(values.items()):
        value=value.detach().to(device='cpu',dtype=torch.float32).contiguous()
        digest.update(json.dumps([name,list(value.shape)]).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def record_base_identity(model, values):
    module=getattr(model,NAME)
    module._iris_source_identity=(state_identity(values),state_identity(module.state_dict()))


def base_identity(model):
    module=getattr(model,NAME,None)
    if module is None:return None
    current=state_identity(module.state_dict())
    # Preserve source identity across inference casts while detecting weight changes.
    saved=getattr(module,'_iris_source_identity',None)
    return saved[0] if saved is not None and saved[1]==current else current


def validate_base(model, recorded, *, additive):
    expected=base_identity(model) if additive else None
    if recorded!=expected:
        raise ValueError('Iris global summary additive base identity does not match')


def metadata(model):
    adapter = getattr(model, NAME, None)
    if adapter is None:return {}
    result={METADATA_KEY:json.dumps(adapter.metadata(),sort_keys=True)}
    if getattr(model,DELTA_NAME,None) is not None:result[BASE_KEY]=base_identity(model)
    return result


def inject(model, pixels, tokens, partition_input=None):
    adapter = getattr(model, NAME, None)
    entries = getattr(model, "_iris_global_generation", ())
    delta=getattr(model,DELTA_NAME,None)
    if adapter is None and delta is None and not entries:
        return tokens
    if partition_input is None:
        full, box = pixels, None
    else:
        from .partition import validate_input
        value = validate_input(partition_input)
        full, box = value.full_pixels, value.box
        expected = (pixels.shape[0], 3, value.full_height * model.cfg.patch_size,
                    value.full_width * model.cfg.patch_size)
        if (not isinstance(full, torch.Tensor) or tuple(full.shape) != expected
                or full.device != pixels.device or full.dtype != pixels.dtype):
            raise ValueError("Iris global region forward requires matching full-canvas noisy RGB pixels")
    modules = ([] if adapter is None else [(adapter, 1.)]) + ([] if delta is None else [(delta,1.)]) + [
        (entry["module"], entry["file"].strength) for entry in entries if entry["active"] and entry["file"].strength]
    for module, strength in modules:
        delta = module.to(full.device)(full, box)
        if delta.shape != tokens.shape:
            raise ValueError("Iris global summary output disagrees with patch embeddings")
        tokens = tokens + delta.to(tokens.dtype) * strength
    return tokens


def configure_training(trainer, model, *, resuming=False):
    from .partition_training import config_value
    from core.training.ops.training_method import resolve_training_method
    existing = getattr(model, NAME, None)
    enabled = config_value(trainer.config, "global_adapter_enabled")
    if not enabled:
        if existing is not None:
            raise ValueError("Iris saved global summaries require explicit training enablement")
        return None
    method = resolve_training_method(trainer)
    if method == "controlnet":
        if existing is None:
            raise ValueError("Iris control cannot introduce missing global summary weights")
        expected = tuple(config_value(trainer.config, key) for key in ("global_rank", "global_tokens"))
        if (existing.rank, existing.summary_tokens) != expected:
            raise ValueError("Iris restored global summary dimensions cannot change")
        existing.requires_grad_(False).eval()
        return existing
    if not trainer.train_unet:
        raise ValueError("Iris global summaries require train_unet")
    method = resolve_training_method(trainer)
    if method not in ("full", "lora"):
        raise ValueError("Iris global summaries require Full or LoRA training")
    rank, tokens = (config_value(trainer.config, name) for name in ("global_rank", "global_tokens"))
    if existing is not None:
        if (existing.rank, existing.summary_tokens) != (rank, tokens):
            raise ValueError("Iris restored global summary dimensions cannot change")
        if method == "lora":
            existing.requires_grad_(False).eval()
            delta=create(model,existing.metadata(),dtype=trainer.weight_dtype)
            model.add_module(DELTA_NAME,delta)
            return delta
        return existing
    if method == "full" and (resuming or getattr(trainer, "_loaded_checkpoint_path", None)):
        raise ValueError("Iris Full resume cannot introduce missing global summary weights")
    return install(model, declaration(model, rank=rank, summary_tokens=tokens), dtype=trainer.weight_dtype)


def register_training_payload(adapter, layers):
    from core.adapters.full_module import FullModulePayload
    from core.training.adapters.base_adapter import LORA_COMPONENT_UNET
    module = getattr(adapter.trainer.transformer, DELTA_NAME, None)
    if module is None:module=getattr(adapter.trainer.transformer, NAME, None)
    if module is None:
        return
    module.requires_grad_(True).train()
    adapter.register_lora_layer(layers, NAME, FullModulePayload(module), LORA_COMPONENT_UNET)


def validate_resume(model, declaration_text, recorded_base=None):
    validate_base(model,recorded_base,additive=getattr(model,DELTA_NAME,None) is not None)
    module = getattr(model, NAME, None)
    if (module is None) != (declaration_text is None):
        raise ValueError("Iris global summary resume ownership does not match this run")
    if module is not None:
        expected = module.metadata()
        actual = json.loads(declaration_text)
        if (not isinstance(actual, dict) or actual != expected or set(actual) != set(expected)
                or any(type(value) is not type(expected[key]) for key, value in actual.items())):
            raise ValueError("Iris global summary resume declaration does not match this run")


def generation_entries(model, files):
    from core.adapters.full_module import FullModulePayload
    result = []
    for file in files:
        if not file.apply_to_unet:
            continue
        state = {key.removeprefix(NAME + "."): value for key, value in file.tensors.items()
                 if key.startswith(NAME + ".")}
        raw = file.metadata.get(METADATA_KEY)
        if raw is None:
            if file.metadata.get(BASE_KEY) is not None:
                raise ValueError('Iris global summary base identity lacks a declaration')
            if state:
                raise ValueError("Iris global summary adapter weights lack a declaration")
            continue
        validate_base(model,file.metadata.get(BASE_KEY),additive=getattr(model,NAME,None) is not None)
        with torch.device("meta"):
            module = create(model, json.loads(raw))
        if module is None:
            raise ValueError("Iris global summary adapter declaration requires an object")
        module.to_empty(device="cpu")
        FullModulePayload(module).load_tensors(state)
        module.eval().requires_grad_(False)
        result.append(dict(module=module, file=file, active=True))
    return result


def preflight_configuration(path, options, *, method, resuming=False):
    from types import SimpleNamespace
    from .loader import inspect_package
    from .partition_training import config_value
    from core.models.common.single_file_format import read_metadata, is_index_path
    from safetensors import safe_open
    cfg, weights, prefixed = inspect_package(path)
    raw = read_metadata(str(weights)).get(METADATA_KEY) if prefixed else None
    enabled = config_value(options, "global_adapter_enabled")
    if is_index_path(str(weights)):
        from pathlib import Path
        names = json.loads(Path(weights).read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(names, dict):
            raise ValueError("Iris sharded global summary preflight requires a weight map")
    else:
        with safe_open(str(weights), framework="pt", device="cpu") as handle:
            names = handle.keys()
    owns = any(key.startswith(("transformer." if prefixed else "") + NAME + ".") for key in names)
    if (raw is None) != (not owns):
        raise ValueError("Iris global summary base declaration and weight ownership disagree")
    if raw is None:
        if enabled and method == "controlnet":
            raise ValueError("Iris control cannot introduce missing global summary weights")
        if enabled and resuming and method in ("full", "full_finetune"):
            raise ValueError("Iris Full resume cannot introduce missing global summary weights")
        return
    with torch.device("meta"):
        module = create(SimpleNamespace(cfg=cfg.model), json.loads(raw), dtype=torch.float32)
    if module is None:
        raise ValueError("Iris global summary base declaration requires an object")
    if not enabled:
        raise ValueError("Iris saved global summaries require explicit training enablement")
    if method not in ("full", "full_finetune", "lora", "controlnet"):
        raise ValueError("Iris saved global summaries require Full, LoRA or Control training")
    if (module.rank, module.summary_tokens) != tuple(config_value(options, key) for key in ("global_rank", "global_tokens")):
        raise ValueError("Iris restored global summary dimensions cannot change")
