"""CPU-only weight measurements behind ANIMA_VAE_SWAP_DETAIL_THEORY_20261018.md.

Reads tensors lazily from a base Anima file and two checkpoints of the same
VAE-swap run (64ch target, 16 source channels, full passthrough, patch 2).
No model is built; nothing is written.

usage: anima_swap_weight_dynamics_probe.py BASE CKPT_EARLY CKPT_LATE
"""
import re
import sys
from collections import defaultdict

import torch
from safetensors import safe_open

SRC, WIDTH, PHASES, HIDDEN = 16, 80, 4, 2048


def _strip(key):
    return key[4:] if key.startswith("net.") else key


def _keys(handle):
    return {_strip(k): k for k in handle.keys()}


def _group(key):
    m = re.match(r"blocks\.(\d+)\.(\w+)", key)
    if m is None:
        return key.split(".")[0]
    first = int(m.group(1)) // 7 * 7
    return f"blk{first:02d}-{first + 6:02d}:{m.group(2)}"


def body_dynamics(files):
    """Displacement from base at the early checkpoint, and its alignment with the later increment."""
    keys = [_keys(f) for f in files]
    agg = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for key in sorted(set(keys[0]) & set(keys[1]) & set(keys[2])):
        w0 = files[0].get_tensor(keys[0][key]).double()
        if w0.ndim < 2:
            continue
        w1, w2 = (f.get_tensor(k[key]).double() for f, k in zip(files[1:], keys[1:]))
        if w1.shape != w0.shape:
            continue
        d1, inc = w1 - w0, w2 - w1
        g = agg[_group(key)]
        g[0] += w0.square().sum().item()
        g[1] += d1.square().sum().item()
        g[2] += inc.square().sum().item()
        g[3] += (d1 * inc).sum().item()
    print("group | |base->early|/|base| | |base->late|/|base| | cos(displacement, increment) | |increment|/|displacement|")
    for name, (n0, dd, ii, di) in sorted(agg.items()):
        late = dd + ii + 2 * di
        print(f"{name:30s} {(dd / n0) ** .5:.5f} {(late / n0) ** .5:.5f} {di / (dd * ii) ** .5: .4f} {(ii / dd) ** .5:.3f}")


def io_report(handle, label):
    wi = handle.get_tensor("net.x_embedder.proj.1.weight").double().reshape(HIDDEN, WIDTH + 1, PHASES)
    wo = handle.get_tensor("net.final_layer.linear.weight").double().reshape(PHASES, WIDTH, HIDDEN)
    bridge = handle.get_tensor("net.vae_latent_bridge.input.projection.weight").double()
    cols, rows = wi.square().sum((0, 2)).sqrt(), wo.square().sum((0, 2)).sqrt()
    print(f"[{label}] input column norm per channel: source {cols[:SRC].mean():.4f}, passthrough {cols[SRC:WIDTH].mean():.4f}")
    print(f"[{label}] output row norm per channel:   source {rows[:SRC].mean():.4f}, passthrough {rows[SRC:].mean():.4f}")
    # DC response of the 3x3 input bridge, composed with the patch embedding of each phase.
    effective = torch.einsum("hcp,ct->hpt", wi[:, :WIDTH], bridge.sum((2, 3))).reshape(HIDDEN, -1)
    s = torch.linalg.svdvals(effective)
    print(f"[{label}] effective target embedding ({s.numel()} dims): top {s[0]:.3f} median {s.median():.3f} "
          f"min {s[-1]:.4f}; share <10% of top {(s < .1 * s[0]).double().mean():.3f}, <5% {(s < .05 * s[0]).double().mean():.3f}")
    return wi[:, SRC:WIDTH], wo[:, SRC:]


def prior_spectrum(handle, side=64):
    """Radial spectrum of the calibrated target noise prior, on a 1024px (64x64 latent) grid."""
    power = handle.get_tensor("net.vae_latent_bridge.noise_prior.power").double()
    bins = power.shape[1]
    radius = (torch.fft.fftfreq(side)[:, None] ** 2 + torch.fft.fftfreq(side)[None] ** 2).sqrt()
    index = torch.clamp((radius / (0.5 * 2 ** .5) * (bins - 1)).round().long(), 0, bins - 1).flatten()
    count = torch.bincount(index, minlength=bins).double()
    high = torch.arange(bins).double() / (bins - 1) * 0.5 * 2 ** .5 > 0.25
    share = (power[:, high] * count[high]).sum() / (power * count).sum()
    amplitude = power.sqrt()
    critical = (amplitude / (1 + amplitude)).flatten()   # sigma where (1-sigma)^2 P = sigma^2
    order = critical.argsort()
    cumulative = count.expand_as(power).flatten()[order].cumsum(0) / count.sum() / power.shape[0]
    quantiles = {q: float(critical[order][(cumulative >= q).nonzero()[0]]) for q in (.1, .5, .9)}
    print(f"[prior] variance share above 0.25 cycles/cell {share:.3f}; critical sigma quantiles {quantiles}")


def main(base, early, late):
    files = [safe_open(p, "pt", device="cpu") for p in (base, early, late)]
    key = next(k for k in files[0].keys() if "x_embedder.proj.1.weight" in k)
    w = files[0].get_tensor(key).double().reshape(HIDDEN, SRC + 1, PHASES)[:, :SRC].reshape(HIDDEN, -1)
    s = torch.linalg.svdvals(w)
    print(f"[base] x_embedder ({s.numel()} dims): top {s[0]:.3f} median {s.median():.3f} min {s[-1]:.4f}")
    first = io_report(files[1], "early")
    second = io_report(files[2], "late")
    prior_spectrum(files[1])
    for name, a, b in (("input passthrough", first[0], second[0]), ("output passthrough", first[1], second[1])):
        inc = b - a
        print(f"{name}: cos(weight@early, increment) {(a * inc).sum() / (a.norm() * inc.norm()):.4f}")
    body_dynamics(files)


if __name__ == "__main__":
    main(*sys.argv[1:4])
