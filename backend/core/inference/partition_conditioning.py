"""Canvas-aligned conditioning and one post-step update for partition samplers."""
from dataclasses import dataclass
import math

from PIL import Image
import torch
import torch.nn.functional as F


def bounded_reference_shape(shape, tokens, *, multiple=1, patch=1, frames=1):
    """Keep the entire reference field within its share of the bank budget."""
    height, width = shape
    if min(height, width, tokens, multiple, patch, frames) < 1:
        raise ValueError("Partition reference budget and geometry must be positive")
    limit = tokens*patch*patch//frames
    if height*width <= limit and height % multiple == width % multiple == 0:
        return height, width
    if limit < multiple*multiple:
        raise ValueError("Partition reference budget cannot fit the model's minimum aligned canvas")
    scale = min(1., math.sqrt(limit/(height*width)))
    h = max(multiple, int(height*scale)//multiple*multiple)
    w = max(multiple, int(width*scale)//multiple*multiple)
    while h*w > limit:
        if h/multiple >= w/multiple and h > multiple:
            h -= multiple
        elif w > multiple:
            w -= multiple
        else:
            raise ValueError("Partition reference budget is too small")
    return h, w


def resize_reference(value, shape):
    if tuple(value.shape[-2:]) == tuple(shape):
        return value
    # Subsampling preserves the fixed Gaussian reference noise's marginal law.
    original = value.shape
    flat = value.reshape(-1, 1, *original[-2:])
    return F.interpolate(flat, size=shape, mode="nearest-exact").reshape(*original[:-2], *shape)

from api.param_defaults import REFERENCE_GUIDE_DEFAULTS


def report_partition(callback, actual):
    setter = getattr(callback, "set_partition", None)
    if setter is not None:
        setter(actual)


def partition_capabilities(architecture):
    supported = architecture in {"sd15", "sdxl", "anima", "qwen_image_21", "ming_image_01"}
    return dict(supported=supported, controlnet=architecture in {"sd15", "sdxl", "anima"},
        reference_guide=supported, style_transfer=supported, lllite=architecture=="anima")


@dataclass(frozen=True)
class CanvasGeometry:
    height: int
    width: int

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in (self.height, self.width)):
            raise ValueError("Conditioning canvas requires positive integer dimensions")

    def slices(self, box, shape):
        top, left, bottom, right = (box.top, box.left, box.bottom, box.right)
        if (any(type(v) is not int for v in (top, left, bottom, right))
                or not 0 <= top < bottom <= self.height or not 0 <= left < right <= self.width):
            raise ValueError("Conditioning region lies outside its canvas")
        height, width = shape[-2:]
        values = (top*height, left*width, bottom*height, right*width)
        divisors = (self.height, self.width, self.height, self.width)
        if any(value % divisor for value, divisor in zip(values, divisors)):
            raise ValueError("Conditioning region does not align with its feature grid")
        y0, x0, y1, x1 = (value//divisor for value, divisor in zip(values, divisors))
        return (..., slice(y0, y1), slice(x0, x1))


@dataclass
class SpatialCondition:
    tensor: torch.Tensor
    geometry: CanvasGeometry

    def crop(self, box):
        if self.tensor.ndim < 2:
            raise ValueError("Spatial conditioning requires two spatial axes")
        return self.tensor[self.geometry.slices(box, self.tensor.shape)]


@dataclass(frozen=True)
class ReferenceGuideConfig:
    image: Image.Image
    strength: float
    start: int
    end: int


def normalize_reference_guides(entries, *, require_flag=True):
    if entries is None:
        return []
    if not isinstance(entries, (list, tuple)):
        raise ValueError("Reference Guides require an ordered entry list")
    result = []
    for entry in entries:
        if not isinstance(entry, dict) or require_flag and not entry.get("is_reference_guide"):
            raise ValueError("Reference Guide requires a guide entry")
        image = entry.get("image")
        if not isinstance(image, Image.Image):
            raise ValueError("Reference Guide requires a decoded reference image")
        strength = entry.get("strength", REFERENCE_GUIDE_DEFAULTS["strength"])
        start = entry.get("start_step", REFERENCE_GUIDE_DEFAULTS["start_step"])
        end = entry.get("end_step", REFERENCE_GUIDE_DEFAULTS["end_step"])
        if (type(strength) not in (int, float) or not math.isfinite(strength) or not 0 <= strength <= 2
                or any(type(v) is not int for v in (start, end)) or not 0 <= start <= end <= 1000):
            raise ValueError("Reference Guide requires strength in [0,2] and ordered integer steps in [0,1000]")
        result.append(ReferenceGuideConfig(image, float(strength), start, end))
    return result


@dataclass
class FlowGuide:
    clean: torch.Tensor
    noise: torch.Tensor
    strength: float
    start: float
    end: float


def flow_trajectory_noise(state, velocity, sigma_next, *, previous=None, sigma=None):
    """Noise of a post-step flow state x = (1-sigma)x0 + sigma*n with v = n - x0.

    With the pre-step state the clean estimate comes from before the step, which also holds for
    schedulers that re-inject fresh noise; without it the step must be deterministic Euler.
    """
    if previous is None:
        return state.float() + (1-float(sigma_next))*velocity.float()
    if float(sigma_next) == 0:
        return torch.zeros_like(state, dtype=torch.float32)
    clean = previous.float() - float(sigma)*velocity.float()
    return (state.float() - (1-float(sigma_next))*clean) / float(sigma_next)


def _keep_std(mixed, source):
    dims = tuple(range(1, mixed.ndim))
    return mixed * (source.std(dim=dims, keepdim=True)
                    / mixed.std(dim=dims, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny))


@torch.no_grad()
def apply_flow_guides(state, guides, *, progress, sigma, predicted_x0=None, alignment_noise=None, cancelled=None,
                      trajectory_noise=None):
    """With ``trajectory_noise`` (the state's own noise), the blended noise is rescaled to the trajectory's std:
    mixing it with the independent guide noise would otherwise leave less noise than sigma at high noise."""
    if not guides:
        return state, predicted_x0, alignment_noise
    if not math.isfinite(progress) or not 0 <= progress <= 1:
        raise ValueError("Reference Guide progress must be in [0,1]")
    sigma = torch.as_tensor(sigma, device=state.device, dtype=torch.float32)
    if sigma.numel() != 1 or not torch.isfinite(sigma).all() or not 0 <= sigma.item() <= 1:
        raise ValueError("Reference Guide requires the next accepted sigma in [0,1]")
    dtype = state.dtype
    for guide in guides:
        if cancelled is not None:
            cancelled()
        if guide.strength == 0 or not guide.start <= progress <= guide.end:
            continue
        if (guide.clean.shape != state.shape or guide.noise.shape != state.shape
                or guide.clean.device != state.device or guide.noise.device != state.device):
            raise ValueError("Reference Guide latent ownership/shape mismatch")
        if trajectory_noise is not None and trajectory_noise.shape != state.shape:
            raise ValueError("Reference Guide trajectory noise shape mismatch")
        if trajectory_noise is None:
            reference = (1-sigma)*guide.clean + sigma*guide.noise
            state = (1-guide.strength)*state + guide.strength*reference
        else:
            mixed = _keep_std((1-guide.strength)*trajectory_noise + guide.strength*guide.noise, trajectory_noise)
            signal = state.float() - sigma*trajectory_noise
            state = (1-guide.strength)*signal + guide.strength*(1-sigma)*guide.clean + sigma*mixed
            trajectory_noise = mixed
        if predicted_x0 is not None:
            predicted_x0 = (1-guide.strength)*predicted_x0 + guide.strength*guide.clean
        if alignment_noise is not None:
            if alignment_noise.shape != state.shape:
                raise ValueError("Reference Guide tracked noise shape mismatch")
            blended = (1-guide.strength)*alignment_noise + guide.strength*guide.noise
            alignment_noise = blended if trajectory_noise is None else _keep_std(blended, alignment_noise)
    state = state.to(dtype=dtype)
    if not torch.isfinite(state).all():
        raise ValueError("Reference Guide produced nonfinite state")
    return state, predicted_x0, alignment_noise
