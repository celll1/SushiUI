"""Lossless codec-grid views; diffusion and the backbone share the source grid."""
from dataclasses import dataclass
from math import gcd

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class SpatialGridTransport:
    channels: int
    native_scale: int
    model_scale: int

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.channels, self.native_scale, self.model_scale)):
            raise ValueError("Grid transport requires positive integer channels and scales")

    @property
    def packing(self):
        common = gcd(self.native_scale, self.model_scale)
        return self.model_scale // common, self.native_scale // common

    @property
    def model_channels(self):
        incoming, outgoing = self.packing
        return (self.channels*incoming**2+outgoing**2-1)//outgoing**2

    def _frames(self, value):
        if value.ndim not in (4, 5):
            raise ValueError("Spatial grid transport requires BCHW or BCFHW")
        if value.ndim == 4:
            return value, None
        b, c, t, h, w = value.shape
        return value.permute(0, 2, 1, 3, 4).reshape(b*t, c, h, w), (b, t)

    @staticmethod
    def _restore(value, frames):
        if frames is None:
            return value
        b, t = frames
        return value.reshape(b, t, *value.shape[1:]).permute(0, 2, 1, 3, 4)

    def encode(self, value):
        value, frames = self._frames(value)
        incoming, outgoing = self.packing
        if value.shape[1] != self.channels or any(n % incoming for n in value.shape[-2:]):
            raise ValueError("Native latent does not align with the source-grid view")
        packed = F.pixel_unshuffle(value, incoming)
        missing = self.model_channels*outgoing**2-packed.shape[1]
        if missing:
            packed = F.pad(packed, (0, 0, 0, 0, 0, missing))
        return self._restore(F.pixel_shuffle(packed, outgoing), frames)

    def decode(self, value):
        value, frames = self._frames(value)
        incoming, outgoing = self.packing
        if value.shape[1] != self.model_channels or any(n % outgoing for n in value.shape[-2:]):
            raise ValueError("Model latent does not align with the native-codec view")
        packed = F.pixel_unshuffle(value, outgoing)[:, :self.channels*incoming**2]
        return self._restore(F.pixel_shuffle(packed, incoming), frames)

    def declaration(self):
        return dict(version=1, channels=self.channels, native_scale=self.native_scale, model_scale=self.model_scale)

    @classmethod
    def from_declaration(cls, value):
        if not isinstance(value, dict) or set(value) != {"version", "channels", "native_scale", "model_scale"} or type(value["version"]) is not int or value["version"] != 1:
            raise ValueError("Unsupported spatial grid transport")
        return cls(value["channels"], value["native_scale"], value["model_scale"])


def native_declaration(declaration):
    """Codec identity remains native; the alignment records its exposed grid."""
    value = dict(declaration)
    value.pop("video_transport", None)
    grid = value.pop("grid_transport", None)
    if grid is not None:
        transport = SpatialGridTransport.from_declaration(grid)
        value.update(version=1, token_policy='target_native', new_channels=transport.channels, new_scale=transport.native_scale)
    return value


def align_declaration(declaration, config, *, source_patch=1, target_patch=1):
    from api.param_defaults import TRAINING_DEFAULTS
    policy = config.get("vae_swap_token_policy", TRAINING_DEFAULTS["vae_swap_token_policy"])
    if policy == "target_native":
        return declaration
    if policy != "preserve_nd":
        raise ValueError("Unknown VAE swap token policy")
    stride = declaration["old_scale"]*source_patch
    if stride % target_patch:
        raise ValueError("Selected latent patch stride must divide the source token stride")
    transport = SpatialGridTransport(declaration["new_channels"], declaration["new_scale"], stride//target_patch)
    value = dict(declaration, grid_transport=transport.declaration(),
                 new_channels=transport.model_channels, new_scale=transport.model_scale)
    # Noise is sampled directly on this grid, after the reversible codec view.
    for key in ("noise_policy", "noise_estimate", "noise_output", "passthrough"):
        value.pop(key, None)
    value.update(version=3, token_policy='source_grid_v1', passthrough='full')
    return value


@dataclass(frozen=True)
class TemporalGridTransport(SpatialGridTransport):
    """The one-dimensional polyphase equivalent, with native/model hop sizes."""
    @property
    def model_channels(self):
        incoming, outgoing = self.packing
        return (self.channels*incoming+outgoing-1)//outgoing

    def encode(self, value):
        incoming, outgoing = self.packing
        if value.ndim != 3 or value.shape[1] != self.channels or value.shape[-1] % incoming:
            raise ValueError("Audio latent does not align with the source-hop view")
        b, c, length = value.shape
        value = value.reshape(b, c, length//incoming, incoming).permute(0, 1, 3, 2).flatten(1, 2)
        value = F.pad(value, (0, 0, 0, self.model_channels*outgoing-value.shape[1]))
        return value.reshape(b, self.model_channels, outgoing, -1).transpose(-1, -2).flatten(2)

    def decode(self, value):
        incoming, outgoing = self.packing
        if value.ndim != 3 or value.shape[1] != self.model_channels or value.shape[-1] % outgoing:
            raise ValueError("Audio model latent does not align with its native-hop view")
        b, c, length = value.shape
        value = value.reshape(b, c, length//outgoing, outgoing).transpose(-1, -2).flatten(1, 2)
        value = value[:, :self.channels*incoming]
        return value.reshape(b, self.channels, incoming, -1).transpose(-1, -2).flatten(2)


class GridPosterior:
    def __init__(self, posterior, transport):
        self.posterior, self.transport = posterior, transport

    def mode(self):
        return self.transport.encode(self.posterior.mode())

    @property
    def mean(self):
        return self.mode()

    def sample(self, generator=None):
        return self.transport.encode(self.posterior.sample(generator=generator))


def bind_audio_grid(codec, transport):
    """Keep the raw Oobleck class/config/weights portable, like image facades."""
    from types import SimpleNamespace
    existing = getattr(codec, "_sushi_audio_grid_transport", None)
    if existing is not None:
        if existing != transport:
            raise ValueError("Audio codec already has a different source-grid view")
        return
    encode, decode = codec.encode, codec.decode
    def encode_grid(*args, **kwargs):
        return_dict = kwargs.get("return_dict", True)
        result = encode(*args, **kwargs)
        posterior = result.latent_dist if return_dict else result[0]
        posterior = GridPosterior(posterior, transport)
        return SimpleNamespace(latent_dist=posterior) if return_dict else (posterior,)
    def decode_grid(value, *args, **kwargs):
        return decode(transport.decode(value), *args, **kwargs)
    codec.encode, codec.decode = encode_grid, decode_grid
    codec._sushi_audio_grid_transport = transport


def _video_contract(value):
    from .latent_adapter import ImageCodecContract
    from .video_latent_adapter import VideoCodecContract
    return VideoCodecContract(ImageCodecContract(**value["image"]), value["temporal_scale"], value["temporal_policy"])


class VideoGridTransport:
    def __init__(self, spatial, source, native, multiplier):
        self.spatial, self.source, self.native, self.multiplier = spatial, source, native, multiplier
        if type(multiplier) is not int or multiplier < 1:
            raise ValueError("Invalid video source-grid channel multiplier")

    @property
    def model_channels(self):
        return self.spatial.model_channels*self.multiplier

    def slots(self, pixels):
        from bisect import bisect_right
        source = self.source.frame_spans(self.source.latent_frames(pixels))
        native = self.native.frame_spans(self.native.latent_frames(pixels))
        starts = [start for start, _ in source]
        occupied, slots = {}, []
        for start, _ in native:
            frame = bisect_right(starts, start)-1
            slot = occupied.get(frame, 0)
            occupied[frame] = slot+1
            slots.append((frame, slot))
        return slots

    def _indices(self, pixels, device):
        c = self.spatial.model_channels
        slots = self.slots(pixels)
        if any(slot >= self.multiplier for _, slot in slots):
            raise ValueError("Video source-grid channel capacity is insufficient for this clock")
        starts = torch.tensor([frame*self.model_channels+slot*c for frame,slot in slots], device=device)
        return (starts[:, None]+torch.arange(c, device=device)[None]).flatten()

    def encode(self, value):
        pixels = self.native.pixel_frames(value.shape[2])
        frames = self.source.latent_frames(pixels)
        value = self.spatial.encode(value)
        b, c, t, h, w = value.shape
        result = value.new_zeros(b, h, w, self.model_channels*frames)
        result.index_copy_(-1, self._indices(pixels, value.device), value.permute(0,3,4,2,1).flatten(3))
        return result.reshape(b,h,w,frames,self.model_channels).permute(0,4,3,1,2)

    def decode(self, value):
        if value.ndim != 5 or value.shape[1] != self.model_channels:
            raise ValueError("Video model latent disagrees with the source-grid view")
        pixels = self.source.pixel_frames(value.shape[2])
        frames = self.native.latent_frames(pixels)
        b, _, _, h, w = value.shape
        c = self.spatial.model_channels
        native = value.permute(0,3,4,2,1).flatten(3).index_select(-1,self._indices(pixels,value.device))
        native = native.reshape(b,h,w,frames,c).permute(0,4,3,1,2)
        return self.spatial.decode(native)

    @classmethod
    def from_declaration(cls, declaration):
        record = declaration["video_transport"]
        if not isinstance(record, dict) or set(record) != {"version", "source", "native", "multiplier"} or type(record['version']) is not int or record["version"] != 1:
            raise ValueError("Unsupported video source-grid transport")
        value = cls(SpatialGridTransport.from_declaration(declaration["grid_transport"]),
                    _video_contract(record["source"]), _video_contract(record["native"]), record["multiplier"])
        if (value.source.image.latent_channels, value.source.image.spatial_scale) != (
                declaration['old_channels'], declaration['old_scale']) or (
                value.native.image.latent_channels, value.native.image.spatial_scale) != (
                value.spatial.channels, value.spatial.native_scale) or value.spatial.model_scale != value.source.image.spatial_scale:
            raise ValueError('Video source-grid transport disagrees with its codec geometry')
        return value

    def contract(self):
        from dataclasses import replace
        from .video_latent_adapter import VideoCodecContract
        image = replace(self.native.image, latent_channels=self.model_channels, spatial_scale=self.spatial.model_scale,
                        latent_rank=5, normalization="per_channel" if self.source.temporal_policy == "minimax_h3_chunks_v1" else "identity",
                        normalization_pack=1)
        contract = VideoCodecContract(image, self.source.temporal_scale, self.source.temporal_policy)
        object.__setattr__(contract, "_native_grid_contract", self.native)
        return contract


def align_video_declaration(declaration, config, *, source, native, patch):
    from dataclasses import asdict
    from math import lcm
    value = align_declaration(declaration, config, source_patch=patch, target_patch=patch)
    if value.get("grid_transport") is None:
        return value, native
    periods = [17 if c.temporal_policy == "minimax_h3_chunks_v1" else c.temporal_scale for c in (source, native)]
    period = lcm(*periods)
    ratios = [1]
    probe = VideoGridTransport(SpatialGridTransport.from_declaration(value['grid_transport']),source,native,1)
    for pixels in range(2, 2*period+24):
        try:
            old, new = source.latent_frames(pixels), native.latent_frames(pixels)
        except ValueError:
            continue
        slots = probe.slots(pixels)
        ratios.append(1+max(slot for _,slot in slots))
    multiplier = max(ratios)
    value["video_transport"] = dict(version=1, source=asdict(source), native=asdict(native), multiplier=multiplier)
    grid = VideoGridTransport.from_declaration(value)
    value["new_channels"] = grid.model_channels
    return value, grid.contract()
