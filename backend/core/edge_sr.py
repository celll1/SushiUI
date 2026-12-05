"""Checkpoint I/O and tiled inference for both Edge SR model families."""
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file


SUFFIX = ".edgesr.safetensors"
FORMAT = "sushi-edge-sr-v1"
TOPOLOGIES = {(48, 8), (64, 12)}
RELEASE_NAMES = {
    f"EdgeSR-v{version}{SUFFIX}": f"EdgeSR-{label}-v{version}{SUFFIX}"
    for version, label in enumerate(("Balanced", "Context", "Texture", "Broad"), start=1)
}


def release_filenames(name):
    """Prefer the requested filename, then its equivalent published or legacy name."""
    for published, legacy in RELEASE_NAMES.items():
        if name == published:
            return name, legacy
        if name == legacy:
            return name, published
    return (name,)


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.Conv2d(width, width, 3, padding=1)
        self.second = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, features):
        return features + 0.2 * self.second(F.leaky_relu(self.first(features), 0.1))


class EdgeSR(nn.Module):
    def __init__(self, width=64, blocks=12):
        super().__init__()
        if (width, blocks) not in TOPOLOGIES:
            raise ValueError("Unsupported Edge SR topology")
        self.width = width
        self.halo = 2 * blocks + 3
        self.input = nn.Conv2d(3, width, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(blocks)))
        self.head = nn.Conv2d(width, 12, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, rgb):
        base = F.interpolate(rgb, scale_factor=2, mode="bicubic", align_corners=False)
        local_max = F.max_pool2d(rgb, 3, 1, 1)
        local_min = -F.max_pool2d(-rgb, 3, 1, 1)
        low = F.interpolate(local_min, scale_factor=2, mode="nearest")
        high = F.interpolate(local_max, scale_factor=2, mode="nearest")
        features = self.blocks(self.input(rgb - 0.5))
        detail = F.pixel_shuffle(self.head(features), 2)
        return (base + detail * (high - low)).clamp(min=low, max=high)


def load_model(path):
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        meta = weights.metadata() or {}
        from core.edge_sr_context import FORMAT as CONTEXT_FORMAT, build_context_model
        from core.edge_sr_texture import FORMAT as TEXTURE_FORMAT, DirectionalTexture, verified_base
        if meta.get("format") == TEXTURE_FORMAT:
            model = load_model(verified_base(Path(path).parent)).requires_grad_(False)
            model.texture = DirectionalTexture()
            model.texture.output_gain = float(meta.get("texture_gain", 1))
            if not 0 < model.texture.output_gain <= 1:
                raise ValueError("Invalid Texture SR output gain")
            model.texture.load_state_dict({key: weights.get_tensor(key) for key in weights.keys()})
            return model.eval()
        if meta.get("format") not in (FORMAT, CONTEXT_FORMAT):
            raise ValueError("Unsupported Edge SR checkpoint")
        model = EdgeSR(int(meta.get("width", 48)), int(meta.get("blocks", 8)))
        state = {key: weights.get_tensor(key) for key in weights.keys()}
        if meta["format"] == CONTEXT_FORMAT:
            model = build_context_model(model, {k.removeprefix("prior."): v for k, v in state.items() if k.startswith("prior.")})
            model.center_phases = meta.get("center_phases", "0") == "1"
        model.load_state_dict(state)
    return model.eval()


def save_model(model, path, *, training_record=None):
    from core.edge_sr_context import FORMAT as CONTEXT_FORMAT, ContextSR
    from core.edge_sr_texture import FORMAT as TEXTURE_FORMAT, BASE_NAME, BASE_SHA256
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    saved = getattr(model, "texture", model)
    state = {key: value.detach().cpu().contiguous() for key, value in saved.state_dict().items()}
    contextual = isinstance(model, ContextSR)
    base = model.faithful if contextual else model
    meta = {"format": CONTEXT_FORMAT if contextual else FORMAT,
            "width": str(base.width), "blocks": str(len(base.blocks))}
    if contextual:
        meta["center_phases"] = str(int(model.center_phases))
    if saved is not model:
        meta.update(format=TEXTURE_FORMAT, base_model=BASE_NAME, base_sha256=BASE_SHA256,
                    texture_gain=str(saved.output_gain))
    if training_record:
        meta["training"] = json.dumps(training_record, separators=(",", ":"))
    save_file(state, str(temp), metadata=meta)
    temp.replace(path)


@torch.inference_mode()
def upscale(image, target, model, tile_size, progress=None):
    """Assemble uint8 on the host; GPU allocations are bounded by tile plus receptive field."""
    device = next(model.parameters()).device
    stages = max(0, math.ceil(math.log2(max(target[0] / image.width, target[1] / image.height))))
    tile = max(1, tile_size) if tile_size else max(image.size) * 2 ** stages
    from core.edge_sr_context import ContextSR
    contextual = isinstance(model, ContextSR)
    context = model.encode_image(image, device) if contextual and stages else None
    source = image
    texture = getattr(model, "texture", None) if stages > 2 else None
    if texture is not None and context[0, 0].sigmoid() >= 0.9:
        texture = None
    detail_tile = min(tile, 128)
    factors = ([4] + [2] * (stages-2)) if contextual and stages >= 2 else [2] * stages
    w, h = image.size
    total = math.ceil(w/detail_tile)*math.ceil(h/detail_tile) if texture is not None else 0
    for factor in factors:
        total += math.ceil(w / tile) * math.ceil(h / tile)
        w, h = w * factor, h * factor
    done = 0
    for factor in factors:
        w, h = image.size
        out = Image.new("RGB", (w * factor, h * factor))
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                if progress:
                    progress(done, total)
                right, bottom = min(x + tile, w), min(y + tile, h)
                left, top = max(0, x - model.halo), max(0, y - model.halo)
                crop = image.crop((left, top, min(w, right + model.halo), min(h, bottom + model.halo)))
                rgb = torch.from_numpy(np.array(crop.convert("RGB"))).to(device)
                rgb = rgb.permute(2, 0, 1).unsqueeze(0).float() / 255
                pred = model(rgb, context, factor) if contextual else model(rgb)
                core = pred[0, :, factor*(y-top):factor*(bottom-top), factor*(x-left):factor*(right-left)]
                pixels = core.mul(255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
                out.paste(Image.fromarray(pixels), (factor*x, factor*y))
                done += 1
        image = out
    if texture is not None:
        def advance():
            nonlocal done
            if progress:
                progress(done, total)
            done += 1
        ratio = max(target[0]/source.width, target[1]/source.height)
        texture.apply_to_canvas(image, source, context, detail_tile, min(1.0, (ratio-4)/4), advance)
    if progress:
        progress(total, total)
    return image if image.size == target else image.resize(target, Image.Resampling.LANCZOS)
