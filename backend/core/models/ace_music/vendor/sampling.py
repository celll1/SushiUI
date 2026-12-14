# Adapted from ACE-Music/ACE-Music-V1-Flash commit 6a0c54cd3d9c, Apache-2.0:
# acemusic/backend/pytorch/dit_sampling.py, acemusic/backend/pytorch/dit_noise.py, acemusic/solver.py.
"""Flow-ODE samplers on the ``(x0, eps)`` state pair and the MLX-matching seeded noise."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor

SAMPLERS = ("midpoint", "ab3", "euler16", "euler50", "euler")
DEFAULT_SAMPLER = "midpoint"


def default_steps(sampler: str) -> int:
    return {"ab3": 15, "euler50": 50}.get(sampler, 16)


def evaluations(sampler: str, steps: int) -> int:
    """Network forwards for ``steps`` solver intervals."""
    return 2 * steps if sampler == "midpoint" else steps + int(sampler == "ab3")


def euler_times(steps: int, shift: float) -> Tensor:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    u = torch.linspace(1.0, 0.0, steps + 1)
    return (shift * u / (1 + (shift - 1) * u)).to(torch.float32)


def adams_bashforth_weights(nodes: list[float], start: float, end: float) -> list[float]:
    middle, half = (start + end) / 2, (start - end) / 2
    points = (middle - half / math.sqrt(3), middle + half / math.sqrt(3))

    def basis(index: int, x: float) -> float:
        value = 1.0
        for other, node in enumerate(nodes):
            if other != index:
                value *= (x - node) / (nodes[index] - node)
        return value

    return [sum(basis(index, x) for x in points) / 2 for index in range(len(nodes))]


Predict = Callable[[Tensor, Tensor, float], Tensor]


def euler_sample(predict: Predict, noise: Tensor, times: Tensor) -> Tensor:
    x0, eps = torch.zeros_like(noise), noise
    for index in range(len(times) - 1):
        time = float(times[index])
        velocity = predict(x0, eps, time)
        state = (1 - time) * x0 + time * eps
        x0, eps = state - time * velocity, state + (1 - time) * velocity
    return x0


def ab3_sample(predict: Predict, noise: Tensor, times: Tensor) -> Tensor:
    if len(times) < 2:
        raise ValueError("the ab3 sampler needs at least two grid nodes")
    x0, eps = torch.zeros_like(noise), noise
    history: list[tuple[float, Tensor]] = []
    for index in range(len(times) - 1):
        time = float(times[index])
        step = time - float(times[index + 1])
        state = (1 - time) * x0 + time * eps
        velocity = predict(x0, eps, time).to(torch.float32)
        history = [(time, velocity), *history[:2]]
        if index == 0:
            half = (state - time * velocity, state + (1 - time) * velocity)
            increment = predict(*half, time - step / 2).to(torch.float32)
        else:
            weights = adams_bashforth_weights([node for node, _ in history], time, time - step)
            increment = sum(weight * value for weight, (_, value) in zip(weights, history, strict=True))
        x0, eps = state - time * increment, state + (1 - time) * increment
    return x0


def flow_sample(sampler: str, predict: Predict, noise: Tensor, forwards: int, shift: float) -> Tensor:
    """Integrate from t = 1 to t = 0 with exactly ``forwards`` network calls."""
    if sampler == "midpoint":
        if forwards % 2:
            raise ValueError("midpoint requires an even number of forward passes")
        times = euler_times(forwards // 2, shift).tolist()
        x0, eps = torch.zeros_like(noise), noise
        for start, end in zip(times, times[1:]):
            state = (1 - start) * x0 + start * eps
            first = predict(x0, eps, start).float()
            middle = predict(state - start * first, state + (1 - start) * first, (start + end) / 2).float()
            x0, eps = state - start * middle, state + (1 - start) * middle
        return x0
    if sampler == "euler":
        return euler_sample(predict, noise, euler_times(forwards, shift))
    if sampler == "ab3":
        if forwards < 2:
            raise ValueError("the ab3 sampler needs at least two forwards")
        return ab3_sample(predict, noise, euler_times(forwards - 1, shift))
    raise ValueError(f"unknown flow sampler {sampler!r}")


def native_sampler(sampler: str) -> str:
    if sampler not in SAMPLERS:
        raise ValueError(f"unknown ACE Music sampler {sampler!r}")
    return "euler" if sampler in ("euler16", "euler50") else sampler


def seeded_noise(frames: int, seed: int) -> Tensor:
    """Float32 ``[frames, 128]`` normal noise bit-equal to MLX's Threefry2x32-20 normal."""
    half = frames * 128 // 2
    key_hi = (seed >> 32) & 0xFFFFFFFF
    key_lo = seed & 0xFFFFFFFF
    keys = (key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDA)
    left = np.arange(half, dtype=np.uint32) + np.uint32(key_hi)
    right = np.arange(half, 2 * half, dtype=np.uint32) + np.uint32(key_lo)
    rotations = ((13, 15, 26, 6), (17, 29, 16, 24))
    for block in range(5):
        for shift in rotations[block % 2]:
            left += right
            right = left ^ ((right << shift) | (right >> (32 - shift)))
        left += np.uint32(keys[(block + 1) % 3])
        right += np.uint32((keys[(block + 2) % 3] + block + 1) & 0xFFFFFFFF)
    uniform = np.concatenate((left, right)).astype(np.float32) * np.float32(2.0 ** -32)
    upper = np.nextafter(np.float32(1.0), np.float32(0.0))
    np.minimum(uniform, upper, out=uniform)
    uniform *= 2
    uniform -= upper
    normal = torch.from_numpy(uniform).erfinv_().mul_(2 ** 0.5)
    return normal.reshape(frames, 128)
