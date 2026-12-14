# Adapted from ACE-Music/ACE-Music-V1-Flash commit 6a0c54cd3d9c, Apache-2.0:
# acemusic/backend/pytorch/audio_decoder.py and audio_decoder_model.py. The latter derives from
# Eps-Acoustic-Revolution-Lab/EAR_VAE2 revision a0a2f6537037e86391c63e72915913c3d1c4d2ce, Apache-2.0
# (licenses/EAR_VAE2-Apache-2.0.txt).
# Modifications: plain convolutions and folded SnakeBeta built directly for the release bundle
# (no weight-norm parametrization); inference only.
"""ACE Music V1 Flash spectral audio decoder: 25 Hz x 128 latent to 48 kHz stereo."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

SAMPLE_RATE = 48000
SAMPLES_PER_FRAME = 1920
N_FFT = 4096
HOP = 480


def istft_center_true(spectrum, n_fft, hop_length, win_length, window, original_length):
    wav = torch.istft(spectrum, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=window,
                      center=True, length=original_length + hop_length // 2, onesided=True)
    return wav[:, :original_length]


class FoldedSnake(nn.Module):
    """SnakeBeta with ``exp(alpha)`` and ``1 / (exp(beta) + eps)`` stored by the bundle."""

    def __init__(self, size: int, two_d: bool):
        super().__init__()
        self.register_buffer("alpha", torch.zeros(size))
        self.register_buffer("inverse_beta", torch.zeros(size))
        self.shape = (1, 1, 1, -1) if two_d else (1, -1, 1)

    def forward(self, x):
        y = x * self.alpha.view(self.shape)
        torch.sin(y, out=y)
        return y.mul_(y).mul_(self.inverse_beta.view(self.shape)).add_(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride, num_freq_bins: int):
        super().__init__()
        self.act = FoldedSnake(num_freq_bins, two_d=True)
        time_stride, freq_stride = stride
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        def kernel_and_padding(step):
            kernel = max(3, 2 * step)
            return kernel, (kernel - step) // 2

        kernel_t, padding_t = kernel_and_padding(time_stride)
        kernel_f, padding_f = kernel_and_padding(freq_stride)
        self.transposed_conv = nn.ConvTranspose2d(out_channels, out_channels, kernel_size=(kernel_t, kernel_f),
                                                  padding=(padding_t, padding_f), stride=stride)
        self.stride = (time_stride, freq_stride)
        self.has_shortcut = in_channels != out_channels or self.stride != (1, 1)
        if self.has_shortcut:
            self.projection = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        shortcut = self.projection(x) if self.has_shortcut else x
        if self.stride != (1, 1):
            shortcut = F.interpolate(shortcut, scale_factor=self.stride, mode="nearest")
        x = self.conv1(self.act(x))
        x = self.transposed_conv(self.act(x))
        if x.shape[2] != shortcut.shape[2] or x.shape[3] != shortcut.shape[3]:
            start_t = (x.shape[2] - shortcut.shape[2]) // 2
            start_f = (x.shape[3] - shortcut.shape[3]) // 2
            x = x[:, :, start_t:start_t + shortcut.shape[2], start_f:start_f + shortcut.shape[3]]
        return x + shortcut


class Bottleneck1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        middle = max(in_channels, out_channels)
        self.act = FoldedSnake(in_channels, two_d=False)
        self.conv1 = nn.Conv1d(in_channels, middle, kernel_size=1)
        self.act2 = FoldedSnake(middle, two_d=False)
        self.conv2 = nn.Conv1d(middle, out_channels, kernel_size=1)
        self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels \
            else nn.Identity()

    def forward(self, x):
        return self.conv2(self.act2(self.conv1(self.act(x)))) + self.shortcut(x)


DECODER_STAGES = ((8, 8, (2, 2), 256), (8, 4, (2, 2), 128), (4, 4, (1, 2), 64), (4, 4, (1, 2), 32),
                  (4, 2, (1, 4), 16), (2, 2, (1, 2), 4), (2, 1, (1, 2), 2))


class SpecDecoder(nn.Module):
    def __init__(self, C0: int = 128, D: int = 128, n_fft: int = N_FFT):
        super().__init__()
        self.C0 = C0
        bins = n_fft // 2
        self.bottleneck_block = Bottleneck1D(D, 64 * C0)
        self.pre_split_block = DecoderBlock(8 * C0, 16 * C0, stride=(1, 1), num_freq_bins=bins // 256)
        self.decoder_stream = nn.ModuleList(
            DecoderBlock(i * C0, o * C0, stride=s, num_freq_bins=bins // f) for i, o, s, f in DECODER_STAGES)
        self.output_conv = nn.Conv2d(C0, 2, kernel_size=(7, 7), padding=3)

    def forward(self, embedding):
        z = self.bottleneck_block(embedding)
        batch, _, frames = z.shape
        z = z.reshape(batch, 8 * self.C0, 8, frames).permute(0, 1, 3, 2)
        z = self.pre_split_block(z)
        left, right = torch.chunk(z, 2, dim=1)
        return self._branch(left), self._branch(right)

    def _branch(self, z):
        for block in self.decoder_stream:
            z = block(z)
        return self.output_conv(z)


def unfold_bundle(model: SpecDecoder, state: dict) -> dict:
    """Undo the bundle's convolution axis permutation for ``load_state_dict``."""
    state = dict(state)
    for name, module in model.named_modules():
        if not isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            continue
        key = name + ".weight"
        value = state[key]
        if value.ndim == 2:
            value = value.reshape(module.weight.shape)
        elif isinstance(module, nn.ConvTranspose2d):
            value = value.permute(3, 0, 1, 2)
        else:
            value = value.permute(0, 3, 1, 2)
        state[key] = value.contiguous()
    return state


class AudioDecoder:
    """Chunked decode with the release's fixed chunk ownership (128 frames, 32-frame overlap)."""

    def __init__(self, model: SpecDecoder, *, chunk: int = 128, overlap: int = 32, half: bool = False):
        self.model = model
        self.chunk = chunk
        self.overlap = overlap
        self.half = half
        self.window = None

    def _decode_chunk(self, latent):
        device = next(self.model.parameters()).device
        if self.window is None or self.window.device != device:
            self.window = torch.hann_window(N_FFT, device=device)
        features = latent.T.unsqueeze(0).to(device)
        left, right = self.model(features.half() if self.half else features)
        stereo = torch.cat((left, right), dim=0).float()
        spectrum = torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2)
        spectrum = F.pad(spectrum, (0, 0, 0, 1))
        waveforms = istft_center_true(spectrum, N_FFT, HOP, N_FFT, self.window, len(latent) * SAMPLES_PER_FRAME)
        return waveforms.transpose(0, 1).contiguous()

    def iter_pcm(self, latent, *, start_sample: int = 0):
        """Yield consecutive ``[samples, 2]`` float32 pieces from ``start_sample`` on."""
        latent = torch.as_tensor(latent, dtype=torch.float32)
        total = len(latent)
        if not 0 <= start_sample <= total * SAMPLES_PER_FRAME:
            raise ValueError("start_sample outside the latent window")
        if start_sample == total * SAMPLES_PER_FRAME:
            return
        last = max(0, total - self.chunk)
        starts = list(range(0, last, self.chunk - self.overlap)) + [last]
        position = start_sample
        for start in starts:
            end = min(total, start + self.chunk)
            stable_end = end if start == last else end - self.overlap // 2
            if stable_end * SAMPLES_PER_FRAME <= position:
                continue
            audio = self._decode_chunk(latent[start:end])
            yield audio[position - start * SAMPLES_PER_FRAME:(stable_end - start) * SAMPLES_PER_FRAME]
            position = stable_end * SAMPLES_PER_FRAME

    def decode(self, latent, *, start_sample: int = 0, on_chunk=None):
        pieces = []
        for piece in self.iter_pcm(latent, start_sample=start_sample):
            pieces.append(piece)
            if on_chunk is not None:
                on_chunk()
        return torch.cat(pieces) if pieces else torch.empty((0, 2))
