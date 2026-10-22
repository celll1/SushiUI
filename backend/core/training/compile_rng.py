"""Torch RNG snapshots for a failed Iris compiled-forward retry."""
import torch

MODES = ("off", "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")


def capture(device):
    device = torch.device(device)
    return (torch.random.get_rng_state(),
            torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore(saved, device):
    torch.random.set_rng_state(saved[0])
    if saved[1] is not None:
        torch.cuda.set_rng_state(saved[1], torch.device(device))
