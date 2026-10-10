"""Native RGB full-canvas summaries injected before Iris joint attention."""
import json
import torch
from torch import nn
import torch.nn.functional as F
from core.training.partition import PartitionBox

NAME = "iris_partition_global_adapter"
METADATA_KEY = "sushi.iris.partition_global"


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


def install(model, specification, *, dtype=None):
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
    if hasattr(model, NAME):
        raise ValueError("Iris global summary adapter is already installed")
    model.add_module(NAME, adapter)
    return adapter


def metadata(model):
    adapter = getattr(model, NAME, None)
    return {} if adapter is None else {METADATA_KEY: json.dumps(adapter.metadata(), sort_keys=True)}


def inject(model, pixels, tokens, partition_input=None):
    adapter = getattr(model, NAME, None)
    if adapter is None:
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
    delta = adapter(full, box)
    if delta.shape != tokens.shape:
        raise ValueError("Iris global summary output disagrees with patch embeddings")
    return tokens + delta.to(tokens.dtype)
