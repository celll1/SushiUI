"""Target-grid prediction residuals; see LOCAL_LATENT_REFINER_DESIGN.md."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from itertools import product
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


METADATA_KEY = "sushi.latent_refiner"
VERSION = 2
MODULE_NAME = "latent_detail_refiner"


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class CodecGridSpec:
    channels: int
    axes: tuple[str, ...]
    source_identity: str
    target_identity: str
    alignment_digest: str
    normalization: str
    grid_policy: str

    def __post_init__(self):
        if type(self.channels) is not int or self.channels < 1:
            raise ValueError("Local refiner requires positive target channels")
        if not 1 <= len(self.axes) <= 3 or len(set(self.axes)) != len(self.axes):
            raise ValueError("Local refiner requires one to three distinct axes")
        if any(not isinstance(v, str) or not v for v in (*self.axes, self.source_identity,
               self.target_identity, self.alignment_digest, self.normalization, self.grid_policy)):
            raise ValueError("Local refiner codec/grid identities must be explicit")


@dataclass(frozen=True)
class StepSpec:
    fields: tuple[str, ...]
    convention: str
    embedding: str = "cos_sin_10000_v1"

    def __post_init__(self):
        if (not self.fields or len(set(self.fields)) != len(self.fields)
                or any(not isinstance(v, str) or not v for v in self.fields)
                or not isinstance(self.convention, str) or not self.convention
                or self.embedding != "cos_sin_10000_v1"):
            raise ValueError("Local refiner requires a declared clock and embedding")


@dataclass(frozen=True)
class PredictionPort:
    kind: str
    clock: StepSpec
    assembly: str = "identity"

    def __post_init__(self):
        if self.kind not in ("epsilon", "vp_v", "eps_minus_x0", "x0_minus_eps", "x0", "affine_residual"):
            raise ValueError("Undeclared local-refiner prediction kind")
        if self.assembly not in ("identity", "affine"):
            raise ValueError("Undeclared local-refiner prediction assembly")

    def assemble(self, x_t, q, *, skip=None, gain=None):
        if x_t.shape != q.shape:
            raise ValueError("Prediction port requires matching external state/prediction")
        if self.assembly == "identity":
            if skip is not None or gain is not None:
                raise ValueError("Identity prediction port has no preconditioning")
            return q
        if skip is None or gain is None:
            raise ValueError("Affine prediction port requires skip and gain")
        coefficients = []
        for value in (skip, gain):
            value = torch.as_tensor(value, device=x_t.device, dtype=torch.float32)
            if value.shape != (x_t.shape[0],):
                raise ValueError("Affine coefficients must have one value per batch item")
            if not torch.isfinite(value).all():
                raise ValueError("Affine coefficients must be finite")
            coefficients.append(value.reshape(-1, *([1] * (x_t.ndim - 1))))
        return (coefficients[0] * x_t.float() + coefficients[1] * q.float()).to(q.dtype)


@dataclass(frozen=True)
class RefinerSpec:
    grid: CodecGridSpec
    prediction: PredictionPort
    profile: str
    feature_tap: str
    feature_width: int
    patch: tuple[int, ...]
    width: int
    depth: int
    kernel: tuple[int, ...]
    causal_axis: int | None = None
    layout: str = "channel_phase_row_major_v1"
    norm: str = "channel_rms_v1"
    parameter_dtype: str = "float32"
    normalization_channels: int | None = None
    step_embedding_width: int | None = None

    def __post_init__(self):
        d = len(self.grid.axes)
        if (len(self.patch) != d or len(self.kernel) != d
                or any(type(p) is not int or p < 1 for p in self.patch)
                or any(type(k) is not int or k < 1 or k % 2 != 1 for k in self.kernel)):
            raise ValueError("Local refiner patch/kernel must match its declared axes")
        if (type(self.width) is not int or self.width < 1
                or type(self.depth) is not int or not 1 <= self.depth <= 8
                or type(self.feature_width) is not int or self.feature_width < 1):
            raise ValueError("Local refiner requires positive width and depth in [1,8]")
        if any(value is not None and (type(value) is not int or value < 1)
               for value in (self.normalization_channels, self.step_embedding_width)):
            raise ValueError("Local refiner normalization/clock dimensions must be positive")
        if self.causal_axis is not None:
            if type(self.causal_axis) is not int or not 0 <= self.causal_axis < d:
                raise ValueError("Local refiner causal axis is invalid")
            if self.patch[self.causal_axis] != 1:
                raise ValueError("Causal local refiner cannot unpack future phases")
        if (not self.profile or not self.feature_tap or self.layout != "channel_phase_row_major_v1"
                or self.norm != "channel_rms_v1" or self.parameter_dtype != "float32"):
            raise ValueError("Unsupported local refiner profile/layout/precision")

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        grid = dict(value.pop("grid"))
        grid["axes"] = tuple(grid["axes"])
        pred = dict(value.pop("prediction"))
        clock = dict(pred.pop("clock"))
        clock["fields"] = tuple(clock["fields"])
        for key in ("patch", "kernel"):
            value[key] = tuple(value[key])
        return cls(grid=CodecGridSpec(**grid), prediction=PredictionPort(clock=StepSpec(**clock), **pred), **value)


class ChannelRMSNorm(nn.Module):
    def __init__(self, channels, *, reference_channels=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels, dtype=torch.float32))
        self.reference_channels = reference_channels or channels

    def forward(self, value):
        value = value.float()
        scale = self.weight.reshape(1, -1, *([1] * (value.ndim - 2)))
        power = value.square()
        power = (power.mean(1, keepdim=True) if self.reference_channels == value.shape[1]
                 else power.sum(1, keepdim=True) / self.reference_channels)
        return value * torch.rsqrt(power + 1e-6) * scale


class LocalBlock(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d, k = len(spec.kernel), spec.width
        conv = (nn.Conv1d, nn.Conv2d, nn.Conv3d)[d - 1]
        self.norm1 = ChannelRMSNorm(k, reference_channels=spec.normalization_channels)
        self.norm2 = ChannelRMSNorm(k, reference_channels=spec.normalization_channels)
        self.film = nn.Linear(k, 2*k, dtype=torch.float32)
        self.conv1 = conv(k, k, spec.kernel, dtype=torch.float32)
        self.conv2 = conv(k, k, spec.kernel, dtype=torch.float32)
        padding = []
        for axis in reversed(range(d)):
            size = spec.kernel[axis] - 1
            padding.extend((size, 0) if axis == spec.causal_axis else (size//2, size//2))
        self.padding = tuple(padding)

    def forward(self, value, embedding, mask):
        scale, shift = self.film(embedding).chunk(2, 1)
        shape = (value.shape[0], -1, *([1] * (value.ndim - 2)))
        hidden = self.norm1(value) * (1 + scale.reshape(shape)) + shift.reshape(shape)
        hidden = self.conv1(F.pad(F.silu(hidden) * mask, self.padding)) * mask
        hidden = self.conv2(F.pad(F.silu(self.norm2(hidden)) * mask, self.padding)) * mask
        return (value + hidden) * mask


class LocalLatentRefiner(nn.Module):
    def __init__(self, spec: RefinerSpec):
        super().__init__()
        self.spec = spec
        c, k, d = spec.grid.channels, spec.width, len(spec.grid.axes)
        conv = (nn.Conv1d, nn.Conv2d, nn.Conv3d)[d - 1]
        self.context_norm = ChannelRMSNorm(spec.feature_width)
        self.context_proj = nn.Linear(spec.feature_width, math.prod(spec.patch)*k, dtype=torch.float32)
        self.stem = conv(2*c+k, k, 1, dtype=torch.float32)
        clock_width = spec.step_embedding_width or k
        self.time_mlp = nn.Sequential(nn.Linear(clock_width*len(spec.prediction.clock.fields), 4*k, dtype=torch.float32),
                                      nn.SiLU(), nn.Linear(4*k, k, dtype=torch.float32))
        self.blocks = nn.ModuleList(LocalBlock(spec) for _ in range(spec.depth))
        self.out = conv(k, c, 1, dtype=torch.float32)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _apply(self, fn, recurse=True):
        # Module-wide dtype conversion must not round this branch's master weights.
        def preserve(value):
            mapped = fn(value)
            return value.to(device=mapped.device, dtype=torch.float32) if value.is_floating_point() else mapped
        return super()._apply(preserve, recurse=recurse)

    def project_context(self, hidden, grid):
        s, d = self.spec, len(self.spec.patch)
        expected = (hidden.shape[0], *(g//p for g, p in zip(grid, s.patch)), s.feature_width)
        if any(g % p for g, p in zip(grid, s.patch)) or tuple(hidden.shape) != expected:
            raise ValueError("Local refiner feature shape/phase layout does not match target grid")
        normalized = self.context_norm(hidden.movedim(-1, 1)).movedim(1, -1)
        value = self.context_proj(normalized)
        value = value.reshape(hidden.shape[0], *expected[1:-1], s.width, *s.patch)
        order = [0, d+1]
        for axis in range(d):
            order.extend((axis+1, d+2+axis))
        return value.permute(order).reshape(hidden.shape[0], s.width, *grid)

    def forward(self, x_t, q_base, hidden, step_context, valid_mask=None, *, checkpoint_blocks=False):
        s, b = self.spec, x_t.shape[0]
        if x_t.shape != q_base.shape or x_t.ndim != len(s.grid.axes)+2 or x_t.shape[1] != s.grid.channels:
            raise ValueError("Local refiner requires matching target state/prediction shapes")
        if x_t.device != q_base.device or hidden.device != x_t.device:
            raise ValueError("Local refiner inputs must share a device")
        if hidden.ndim != x_t.ndim or hidden.shape[0] != b:
            raise ValueError("Local refiner feature batch/axes must match target state")
        if step_context.shape != (b, len(s.prediction.clock.fields)):
            raise ValueError("Local refiner clock fields must match the batch exactly")
        if valid_mask is None:
            mask = torch.ones((b, 1, *x_t.shape[2:]), device=x_t.device, dtype=torch.float32)
        else:
            if (valid_mask.shape != (b, 1, *x_t.shape[2:]) or valid_mask.dtype != torch.bool
                    or valid_mask.device != x_t.device):
                raise ValueError("Local refiner valid mask must be boolean [B,1,*grid]")
            mask = valid_mask.float()
        with torch.autocast(device_type=x_t.device.type, enabled=False):
            context = self.project_context(hidden.float(), x_t.shape[2:]) * mask
            value = self.stem(torch.cat((x_t.float()*mask, q_base.float()*mask, context), 1)) * mask
            clock_width = s.step_embedding_width or s.width
            half = (clock_width+1)//2
            frequencies = torch.exp(-math.log(10000.) * torch.arange(half, device=x_t.device).float()/half)
            args = step_context.to(device=x_t.device, dtype=torch.float32)[..., None] * frequencies
            clock = torch.cat((args.cos(), args.sin()), -1)[..., :clock_width]
            embedding = self.time_mlp(clock.reshape(b, -1))
            for block in self.blocks:
                value = (checkpoint(block, value, embedding, mask, use_reentrant=False)
                         if checkpoint_blocks and torch.is_grad_enabled() else block(value, embedding, mask))
            delta = self.out(value) * mask
            return (q_base.float() + delta).to(q_base.dtype)

    def forward_tiled(self, x_t, q_base, hidden, step_context, *, tile_shape, valid_mask=None,
                      cancelled=None):
        """Refine fixed full-canvas inputs with patch-aligned receptive-field halos."""
        s, grid = self.spec, x_t.shape[2:]
        if (len(tile_shape) != len(s.patch) or len(grid) != len(s.patch)
                or any(type(n) is not int or n < 1 or n % p for n, p in zip(tile_shape, s.patch))):
            raise ValueError("Local refiner tile shape must use positive patch-aligned cells")
        if (x_t.shape != q_base.shape or x_t.shape[1] != s.grid.channels
                or hidden.shape != (x_t.shape[0], *(n//p for n, p in zip(grid, s.patch)), s.feature_width)
                or any(n < 1 or n % p for n, p in zip(grid, s.patch))):
            raise ValueError("Local refiner tiled inputs must match the full target canvas")
        if valid_mask is not None and (valid_mask.shape != (x_t.shape[0], 1, *grid)
                or valid_mask.dtype != torch.bool or valid_mask.device != x_t.device):
            raise ValueError("Local refiner valid mask must be boolean [B,1,*grid]")
        output = torch.empty_like(q_base)
        for start in product(*(range(0, n, size) for n, size in zip(grid, tile_shape))):
            if cancelled is not None:
                cancelled()
            end = tuple(min(n, a+size) for n, a, size in zip(grid, start, tile_shape))
            lo, hi = [], []
            for axis, (a, b, n, p, kernel) in enumerate(zip(start, end, grid, s.patch, s.kernel)):
                radius = s.depth * (kernel-1)
                left, right = (2*radius, 0) if axis == s.causal_axis else (radius, radius)
                lo.append(max(0, a-left)//p*p)
                hi.append(min(n, (b+right+p-1)//p*p))
            box = (slice(None), slice(None), *(slice(a, b) for a, b in zip(lo, hi)))
            features = (slice(None), *(slice(a//p, b//p) for a, b, p in zip(lo, hi, s.patch)), slice(None))
            value = self(x_t[box], q_base[box], hidden[features], step_context,
                         None if valid_mask is None else valid_mask[box])
            core = (slice(None), slice(None), *(slice(a, b) for a, b in zip(start, end)))
            crop = (slice(None), slice(None), *(slice(a-l, b-l) for a, b, l in zip(start, end, lo)))
            output[core] = value[crop]
        return output

    def predict(self, x_t, q_base, hidden, step_context, valid_mask=None, *, tile_shape=None,
                skip=None, gain=None, cancelled=None, checkpoint_blocks=False):
        if tile_shape is None:
            q = self(x_t, q_base, hidden, step_context, valid_mask, checkpoint_blocks=checkpoint_blocks)
        else:
            q = self.forward_tiled(x_t, q_base, hidden, step_context, tile_shape=tile_shape,
                                   valid_mask=valid_mask, cancelled=cancelled)
        return self.spec.prediction.assemble(x_t, q, skip=skip, gain=gain)


def create_refiner(spec, *, seed):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Local refiner initialization seed is invalid")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return LocalLatentRefiner(spec)


def expected_shapes(spec):
    with torch.device("meta"):
        module = LocalLatentRefiner(spec)
    return {key: tuple(value.shape) for key, value in module.state_dict().items()}


def manifest_entry(spec, *, prefix, seed, stream="image", owner="unet"):
    declaration = {key: value for key, value in asdict(spec).items()
                   if key not in ("normalization_channels", "step_embedding_width") or value is not None}
    return dict(spec=declaration, prefix=prefix, seed=seed, stream=stream, owner=owner)


def make_manifest(entries, *, resizes=None):
    v2 = resizes is not None or any(
        entry["spec"].get(key) is not None for entry in entries
        for key in ("normalization_channels", "step_embedding_width"))
    version = VERSION if v2 else 1
    result = dict(version=version, minimum_reader=f"sushi_local_refiner_v{version}", entries=entries)
    if resizes is not None:
        result["resizes"] = resizes
    return result


def read_manifest(metadata, state_dict: Mapping | None = None):
    raw = metadata.get(METADATA_KEY)
    if raw is None:
        if state_dict is not None and any(MODULE_NAME+"." in key for key in state_dict):
            raise ValueError("Local refiner tensors have no manifest")
        return None
    try:
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("Malformed local refiner manifest")
        version = value.get("version")
        required = {"version", "minimum_reader", "entries"}
        allowed = required | ({"resizes"} if version == 2 else set())
        if (not required <= set(value) <= allowed
                or type(version) is not int or version not in (1, VERSION)):
            raise ValueError("Unsupported local refiner manifest version")
        if value["minimum_reader"] != f"sushi_local_refiner_v{version}" or not value["entries"]:
            raise ValueError("Unsupported local refiner reader/entries")
        streams, prefixes = set(), set()
        for entry in value["entries"]:
            if set(entry) != {"spec", "prefix", "seed", "stream", "owner"}:
                raise ValueError("Malformed local refiner entry")
            spec = RefinerSpec.from_dict(entry["spec"])
            if version == 1 and (spec.normalization_channels is not None or spec.step_embedding_width is not None
                                 or spec.width % 2 or spec.width < spec.grid.channels):
                raise ValueError("Resized/custom local refiner requires reader v2")
            prefix = entry["prefix"]
            if (not isinstance(prefix, str) or not prefix.endswith(MODULE_NAME+".")
                    or prefix in prefixes or entry["stream"] in streams or not entry["owner"]
                    or type(entry["seed"]) is not int or not 0 <= entry["seed"] < 2**63):
                raise ValueError("Invalid local refiner namespace/stream/seed")
            prefixes.add(prefix)
            streams.add(entry["stream"])
            if state_dict is not None:
                shapes = expected_shapes(spec)
                actual = {key[len(prefix):]: tensor for key, tensor in state_dict.items() if key.startswith(prefix)}
                if actual.keys() != shapes.keys():
                    raise ValueError("Local refiner tensors are missing or unexpected")
                for key, tensor in actual.items():
                    if tuple(tensor.shape) != shapes[key] or tensor.dtype != torch.float32:
                        raise ValueError(f"Local refiner tensor shape/dtype mismatch: {prefix+key}")
                    if not torch.isfinite(tensor).all():
                        raise ValueError(f"Local refiner tensor must be finite: {prefix+key}")
        if "resizes" in value:
            from .local_refiner_resize import validate_resize_history
            validate_resize_history(value)
        if state_dict is not None and any(MODULE_NAME+"." in key and not any(key.startswith(p) for p in prefixes)
                                          for key in state_dict):
            raise ValueError("Undeclared local refiner tensor namespace")
        return value
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed local refiner manifest") from exc


def metadata_for(model):
    manifest = getattr(model, "local_refiner_manifest", None)
    module = getattr(model, MODULE_NAME, None)
    if (manifest is None) != (module is None):
        raise ValueError("Local refiner module/manifest mismatch")
    if manifest is None:
        return {}
    metadata = {METADATA_KEY: json.dumps(manifest, sort_keys=True, allow_nan=False)}
    mode = getattr(model, "local_refiner_training_mode", getattr(model, "local_refiner_saved_mode", None))
    if mode is not None:
        metadata["sushi.latent_refiner.training_mode"] = mode
    return metadata
